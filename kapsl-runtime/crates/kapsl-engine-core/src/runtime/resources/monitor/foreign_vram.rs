//! GPU memory held by processes outside Kapsl: the probe behind the
//! co-tenancy guard and how its rows are attributed and summed.

use crate::runtime::config::optional_env_var;
use crate::runtime::env::COTENANCY_GUARD_ENV;
use crate::runtime::resources::gpu_sampler::{run_blocking_with_timeout, run_command_with_timeout};
use kapsl_hal::device::{Device, DeviceBackend};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use sysinfo::{Pid, System};

/// Bytes of device VRAM held by compute processes that are NOT this engine,
/// keyed by physical device index. Powers the co-tenancy ceiling: when another
/// process (e.g. a training job) shares the GPU, its footprint is subtracted
/// from the KV pool's effective ceiling so kapsl throttles concurrency instead
/// of OOMing the neighbor.
///
/// Shells out to `nvidia-smi` once, to enumerate running compute apps. That
/// query reports a GPU's UUID, not its index, so `uuid_to_index` (see
/// [`gpu_uuid_index`]) bridges the two. Kapsl's own processes are excluded (see
/// [`is_kapsl_process`]); `own_containers` are the full IDs of the containers
/// it runs backends in. Returns an empty map on any failure so callers treat
/// "no signal" as "no co-tenant" and default, single-tenant behavior is
/// unchanged.
///
/// Caveat: under CUDA MPS every client's memory is attributed to the MPS server
/// PID, so per-process filtering collapses. In that mode callers should fall
/// back to device-wide `memory.used` minus kapsl's own known block bytes.
///
/// Blocking: the `nvidia-smi` call is bounded by `smi_timeout`, and callers
/// run it via [`sample_foreign_vram_async`].
pub(super) fn sample_foreign_vram(
    uuid_to_index: &HashMap<String, usize>,
    own_containers: &[String],
    smi_timeout: Duration,
) -> HashMap<usize, usize> {
    if uuid_to_index.is_empty() {
        return HashMap::new();
    }
    let Some(stdout) = run_command_with_timeout(
        "nvidia-smi",
        &[
            "--query-compute-apps=pid,process_name,used_memory,gpu_uuid",
            "--format=csv,noheader,nounits",
        ],
        smi_timeout,
    ) else {
        return HashMap::new();
    };
    // Under CUDA MPS every client's memory is attributed to the MPS server
    // process, so the per-PID split below cannot separate our own bytes from a
    // neighbor's — the guard is effectively blind. Warn once so an operator does
    // not mistake the over-subtracted ceiling (or an un-throttled neighbor) for
    // a bug; MPS isolation needs MPS resource limits or MIG instead.
    if compute_apps_show_mps(&stdout) {
        static MPS_WARNED: std::sync::Once = std::sync::Once::new();
        MPS_WARNED.call_once(|| {
            log::warn!(
                "co-tenancy guard: CUDA MPS server detected in nvidia-smi compute-apps; \
                 per-process VRAM attribution collapses to the MPS server PID, so the \
                 foreign-VRAM ceiling is unreliable under MPS (use MPS resource limits or \
                 MIG for isolation in this mode)"
            );
        });
    }
    let own_pid = std::process::id();
    let mut parent_of = sysinfo_parent_lookup();
    aggregate_foreign_vram(&stdout, uuid_to_index, |pid| {
        is_kapsl_process(
            pid,
            own_pid,
            own_containers,
            &mut parent_of,
            process_cgroups,
        )
    })
}

/// Whether `KAPSL_COTENANCY_GUARD` turns on the probe for GPU memory held by
/// processes outside Kapsl. Without it nothing outside Kapsl is seen.
pub(crate) fn cotenancy_guard_enabled() -> bool {
    optional_env_var(COTENANCY_GUARD_ENV)
        .is_some_and(|value| matches!(value.to_ascii_lowercase().as_str(), "1" | "true" | "on"))
}

/// Whether `pid` is one of Kapsl's processes: the engine, a process below it,
/// or one in a container that Kapsl runs a backend in.
pub(super) fn is_kapsl_process(
    pid: u32,
    own_pid: u32,
    own_containers: &[String],
    parent_of: &mut impl FnMut(u32) -> Option<u32>,
    cgroups_of: impl FnOnce(u32) -> Option<String>,
) -> bool {
    is_own_process(pid, own_pid, parent_of)
        || (!own_containers.is_empty()
            && cgroups_of(pid).is_some_and(|cgroups| in_a_container(&cgroups, own_containers)))
}

/// Whether a process with these cgroups runs in one of `containers`.
///
/// Docker starts a container's processes, so no parent of theirs is the
/// engine. But it puts them in a cgroup named after the container's full ID:
/// `/docker/<id>`, or `docker-<id>.scope` where systemd manages the cgroups.
fn in_a_container(cgroups: &str, containers: &[String]) -> bool {
    containers.iter().any(|id| cgroups.contains(id.as_str()))
}

/// The cgroups of a process, as Linux lists them. `None` for a process that
/// is gone, and on other systems, where no backend runs in a container.
fn process_cgroups(pid: u32) -> Option<String> {
    std::fs::read_to_string(format!("/proc/{pid}/cgroup")).ok()
}

/// Deepest process tree [`is_own_process`] walks: a managed backend is a
/// child or grandchild of the engine, and the bound stops a loop on a
/// recycled PID.
pub(super) const MAX_PROCESS_TREE_DEPTH: usize = 32;

/// Whether `pid` is `own_pid` or one of its descendants. Kapsl's managed
/// backends (vLLM servers and their engine-core workers) run as child
/// processes; their GPU memory is Kapsl's own, already in the ledger, and
/// counting it as a co-tenant's would shrink the ceiling by it a second time.
/// A PID whose parent cannot be read (exited, or from another PID namespace)
/// counts as foreign, as before.
pub(super) fn is_own_process(
    pid: u32,
    own_pid: u32,
    parent_of: &mut impl FnMut(u32) -> Option<u32>,
) -> bool {
    let mut current = pid;
    for _ in 0..MAX_PROCESS_TREE_DEPTH {
        if current == own_pid {
            return true;
        }
        match parent_of(current) {
            Some(parent) if parent != current && parent != 0 => current = parent,
            _ => return false,
        }
    }
    false
}

/// Parent lookups for one sample. Only the processes `nvidia-smi` lists and
/// their ancestors are read, not the whole process table.
fn sysinfo_parent_lookup() -> impl FnMut(u32) -> Option<u32> {
    let mut system = System::new();
    move |pid| {
        let pid = Pid::from_u32(pid);
        if !system.refresh_process(pid) {
            return None;
        }
        system
            .process(pid)
            .and_then(|process| process.parent())
            .map(|parent| parent.as_u32())
    }
}

/// Whether any `nvidia-smi --query-compute-apps` row is the CUDA MPS server,
/// which signals that per-process VRAM attribution has collapsed. Split from the
/// command invocation so it is unit-testable without a GPU. Expects the
/// `pid,process_name,used_memory,gpu_uuid` column layout.
pub(super) fn compute_apps_show_mps(stdout: &str) -> bool {
    stdout.lines().any(|line| {
        line.split(',')
            .nth(1)
            .is_some_and(|name| name.trim().contains("nvidia-cuda-mps-server"))
    })
}

/// Map each CUDA device's UUID to its device index, from the inventory
/// `kapsl-hal` probed at startup. The compute-apps query reports a UUID rather
/// than the index the rest of the runtime keys on, so this bridges the two. A
/// device whose UUID the driver did not report is left out, so its rows are
/// skipped; with no UUID at all the probe reports nothing.
pub(crate) fn gpu_uuid_index(devices: &[Device]) -> HashMap<String, usize> {
    devices
        .iter()
        .filter(|device| device.backend == DeviceBackend::Cuda)
        .filter_map(|device| {
            let uuid = device.partition_id.as_deref()?.trim();
            (!uuid.is_empty()).then(|| (uuid.to_string(), device.id))
        })
        .collect()
}

/// [`sample_foreign_vram`] on the blocking pool. A timeout yields an empty map,
/// the same "no co-tenant signal" a failed probe already produced.
pub(crate) async fn sample_foreign_vram_async(
    uuid_to_index: Arc<HashMap<String, usize>>,
    own_containers: Vec<String>,
    smi_timeout: Duration,
) -> HashMap<usize, usize> {
    // The call is bounded by `smi_timeout`; the margin lets it report its own
    // timeout first.
    run_blocking_with_timeout(smi_timeout * 2, move || {
        sample_foreign_vram(&uuid_to_index, &own_containers, smi_timeout)
    })
    .await
    .unwrap_or_default()
}

/// Sum per-process VRAM by device index, excluding Kapsl's own processes
/// (`is_own`). Split out from the `nvidia-smi` invocation so it is
/// unit-testable without a GPU. Rows whose UUID is not in `uuid_to_index` are
/// skipped rather than misattributed to device 0. Expects the
/// `pid,process_name,used_memory,gpu_uuid` column layout; the process name is
/// used only for MPS detection (see `compute_apps_show_mps`).
pub(super) fn aggregate_foreign_vram(
    stdout: &str,
    uuid_to_index: &HashMap<String, usize>,
    mut is_own: impl FnMut(u32) -> bool,
) -> HashMap<usize, usize> {
    let mut foreign: HashMap<usize, usize> = HashMap::new();
    for line in stdout.lines() {
        let mut parts = line.split(',');
        let (Some(pid_str), Some(_name), Some(used_str), Some(uuid_str)) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        let (Ok(pid), Ok(used_mb)) = (
            pid_str.trim().parse::<u32>(),
            used_str.trim().parse::<f64>(),
        ) else {
            continue;
        };
        let Some(&device) = uuid_to_index.get(uuid_str.trim()) else {
            continue;
        };
        if is_own(pid) {
            continue;
        }
        let used_bytes = (used_mb * 1024.0 * 1024.0) as usize;
        let entry = foreign.entry(device).or_insert(0);
        *entry = entry.saturating_add(used_bytes);
    }
    foreign
}
