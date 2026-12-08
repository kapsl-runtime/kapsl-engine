//! Managed SGLang, launched through the Kapsl adapter in one of two tiers.
//!
//! Opaque (the default): SGLang keeps its own KV pool and allocates all of it
//! at startup. The runtime bounds the pool with `--max-total-tokens`, admits
//! the server's whole static footprint (weights, workspace, and that pool) at
//! model load, and lets the adapter take a capacity lease per request. The
//! server becomes routable once it answers its health endpoint and its
//! participant has registered a pool no larger than the one admitted.
//!
//! Elastic shared pool (`metadata.serving.sglang.live_resize`): the runtime
//! owns the KV memory. Before each start it reserves a provisioning grant for
//! the minimum pool, one full context, and provisions a striped CUDA VMM pool
//! (one stripe per K or V buffer) when the adapter registers. The supervisor
//! then grows the pool when a reservation is turned away or utilization is
//! high, and shrinks it when the server has been idle.

use super::server::{
    ManagedKvStatus, ManagedServerDriver, ManagedServerEngine, ManagedServerProcess,
    ManagedServerSpec,
};
use crate::runtime::kv::ExternalKvCoordinator;
use crate::runtime::managed::server::{managed_kv_participant_config, ManagedServerDeployment};
use crate::runtime::managed::{
    child_cuda_visibility, model_fingerprint, reserve_loopback_port, sanitize_identifier,
};
use crate::runtime::resources::ManagedReplicaRequest;
use kapsl_core::loader::Manifest;
use kapsl_engine_api::{Engine, EngineError};
use parking_lot::Mutex;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

mod environment;
mod memory_report;
mod settings;
mod shared_pool;
pub use environment::*;
use memory_report::*;
pub use settings::*;
use shared_pool::*;

pub(crate) const MANAGED_SGLANG_ADAPTER_ID: &str = "kapsl-sglang-adapter";
pub(crate) const MANAGED_SGLANG_ADAPTER_VERSION: &str = "0.3.0";
pub(crate) const MANAGED_SGLANG_BACKEND_VERSION: &str = "0.5.23";
/// Profile of the signed pack that carries the certified SGLang environment.
pub const MANAGED_SGLANG_PACK_PROFILE: &str = "cu130";
/// Profile the adapter claims for the elastic shared-pool tier.
pub(crate) const MANAGED_SGLANG_SHARED_POOL_PROFILE_ID: &str =
    "sglang-v1-striped-cuda-vmm/mha-nhd-token";
/// KV ABI the shared-pool tier registers at: the first with striped pools.
const MANAGED_SGLANG_SHARED_POOL_ABI: (u64, u64) = (1, 6);
const SGLANG_CAPACITY_POOL_ID: &str = "sglang.pool.0";
const SGLANG_CAPACITY_GROUP_ID: &str = "sglang.kv.0";

/// Python executable of an operator-provided SGLang environment. When set it
/// overrides the signed managed-SGLang backend pack: Kapsl validates and runs
/// that environment and never installs or substitutes the pack.
const MANAGED_SGLANG_PYTHON_ENV: &str = "KAPSL_SGLANG_PYTHON";
/// Package-layout override naming an unpacked SGLang backend root that
/// contains `bin/python`.
const MANAGED_SGLANG_BUNDLE_ENV: &str = "KAPSL_SGLANG_BUNDLE";
/// Module behind the adapter's `kapsl-sglang-serve` launcher, which refuses to
/// start SGLang unless the adapter will govern it.
const MANAGED_SGLANG_LAUNCH_MODULE: &str = "kapsl_sglang_adapter.launch";
const DEFAULT_TOKENS_PER_REQUEST: u64 = 4096;
/// SGLang stores K and V in the model's 16-bit float type unless told
/// otherwise, and this launcher never tells it otherwise.
const KV_ELEMENT_BYTES: u64 = 2;
/// SGLang allocates one padding page beyond the schedulable pool; its default
/// page is one token.
const KV_PADDING_TOKENS: u64 = 1;

/// Allowlist entry for the shared-pool profile of the certified adapter.
pub(crate) fn certified_sglang_shared_pool_profile() -> String {
    format!(
        "{MANAGED_SGLANG_ADAPTER_ID},{MANAGED_SGLANG_ADAPTER_VERSION},{MANAGED_SGLANG_BACKEND_VERSION},{MANAGED_SGLANG_SHARED_POOL_PROFILE_ID}"
    )
}

struct SglangDriver {
    python: PathBuf,
    model_root: PathBuf,
    served_model_name: String,
    port: u16,
    pool_tokens: u64,
    context_length: Option<u64>,
    cuda_visible_devices: String,
    participant_config: String,
    /// Bytes admitted for the KV pool at model load.
    admitted_kv_bytes: u64,
    /// The elastic shared-pool tier; `None` runs the opaque tier with the
    /// fields above.
    shared: Option<SglangSharedPool>,
}

impl SglangDriver {
    /// `PATH` for the child, with the environment's `bin` directory first.
    fn child_path(&self) -> Result<Option<OsString>, EngineError> {
        let Some(bin_dir) = self
            .python
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
        else {
            return Ok(None);
        };
        let mut paths = vec![bin_dir.to_path_buf()];
        if let Some(existing) = std::env::var_os("PATH") {
            paths.extend(std::env::split_paths(&existing));
        }
        std::env::join_paths(paths)
            .map(Some)
            .map_err(|error| EngineError::backend(format!("build managed SGLang PATH: {error}")))
    }
}

impl ManagedServerDriver for SglangDriver {
    fn name(&self) -> &'static str {
        "SGLang"
    }

    fn log_label(&self) -> &'static str {
        "sglang"
    }

    fn command(&self) -> Result<Command, EngineError> {
        let path = self.child_path()?;
        // Reserved last, so nothing after it can fail and strand the grant
        // until the process is retired.
        let launch = self
            .shared
            .as_ref()
            .map(|shared| {
                shared.launch().map_err(|error| {
                    EngineError::backend(format!("plan the managed SGLang KV pool: {error}"))
                })
            })
            .transpose()?;
        let (participant_config, max_total_tokens, context_length) = match (&launch, &self.shared) {
            (Some(launch), Some(shared)) => (
                launch.participant_config.as_str(),
                launch.max_total_tokens,
                Some(shared.context_length),
            ),
            _ => (
                self.participant_config.as_str(),
                self.pool_tokens,
                self.context_length,
            ),
        };
        let mut command = Command::new(&self.python);
        command
            .arg("-m")
            .arg(MANAGED_SGLANG_LAUNCH_MODULE)
            .arg("--model-path")
            .arg(&self.model_root)
            .args(["--served-model-name", &self.served_model_name])
            .args(["--host", "127.0.0.1"])
            .args(["--port", &self.port.to_string()])
            .args(["--max-total-tokens", &max_total_tokens.to_string()])
            .env(kapsl_kv_abi::KV_PARTICIPANT_CONFIG_ENV, participant_config)
            .env("CUDA_VISIBLE_DEVICES", &self.cuda_visible_devices)
            // SGLang's default /health runs a one-token generation. That
            // request needs a KV lease like any other, so a device with no
            // lease capacity left would read as a dead server and be
            // restarted. Liveness is /health; governance is the participant.
            .env("SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION", "false");
        if let Some(context_length) = context_length {
            command.args(["--context-length", &context_length.to_string()]);
        }
        if let Some(shared) = &self.shared {
            // SGLang otherwise caps its request table from the pool it starts
            // with, which here is the minimum.
            command.args([
                "--max-running-requests",
                &shared.target_concurrency.to_string(),
            ]);
        }
        if let Some(path) = path {
            command.env("PATH", path);
        }
        Ok(command)
    }

    fn supervises_kv(&self) -> bool {
        self.shared.is_some()
    }

    fn supervise_kv(
        &self,
        coordinator: &ExternalKvCoordinator,
        participant_base: &str,
    ) -> Result<Option<u64>, String> {
        match &self.shared {
            Some(shared) => shared.supervise(coordinator, participant_base),
            None => Ok(None),
        }
    }

    fn kv_status(
        &self,
        coordinator: &ExternalKvCoordinator,
        participant_base: &str,
    ) -> Result<Option<ManagedKvStatus>, String> {
        if let Some(shared) = &self.shared {
            return shared.kv_status(coordinator, participant_base);
        }
        let Some(snapshot) = coordinator.managed_opaque_kv_snapshot(participant_base)? else {
            return Ok(None);
        };
        let capacity_bytes = snapshot.capacity_bytes.ok_or_else(|| {
            format!("participant under '{participant_base}' registered a KV pool with no ceiling")
        })?;
        if capacity_bytes > self.admitted_kv_bytes {
            return Err(format!(
                "participant under '{participant_base}' registered a {capacity_bytes}-byte KV pool, but {} bytes were admitted for it; set metadata.serving.sglang.kv_pool_bytes to the pool's real size",
                self.admitted_kv_bytes
            ));
        }
        Ok(Some(ManagedKvStatus {
            revision: snapshot.participant_epoch,
            capacity_bytes,
            leased_bytes: snapshot.leased_bytes,
            active_leases: snapshot.active_leases,
        }))
    }
}

/// The engine factory of the managed SGLang deployment: SGLang runs one
/// scheduler rank, on the replica's first device.
fn sglang_engine_for(
    deployment: Arc<ManagedServerDeployment>,
    replica: &ManagedReplicaRequest<'_>,
) -> Result<Box<dyn Engine>, String> {
    let device_id = *replica
        .device_ids
        .first()
        .ok_or("managed SGLang requires one CUDA device")?;
    create_managed_sglang_engine(
        deployment,
        replica.manifest,
        replica.model_path,
        replica.model_id,
        replica.replica_id,
        device_id,
        replica.target_concurrency,
    )
}

/// Build the engine for one SGLang replica on one CUDA device. Nothing is
/// launched until the engine is loaded.
fn create_managed_sglang_engine(
    deployment: Arc<ManagedServerDeployment>,
    manifest: &Manifest,
    model_path: &Path,
    model_id: u32,
    replica_id: u32,
    device_id: usize,
    target_concurrency: usize,
) -> Result<Box<dyn Engine>, String> {
    let model_root = if model_path.is_dir() {
        model_path.to_path_buf()
    } else {
        model_path.parent().unwrap_or(model_path).to_path_buf()
    };
    if !model_root.join("config.json").is_file() {
        return Err(format!(
            "managed SGLang requires a Hugging Face model directory containing config.json; package cache {} does not contain it",
            model_root.display()
        ));
    }

    let settings = ManagedSglangSettings::from_manifest(manifest)?;
    let pool_tokens = settings.pool_tokens(target_concurrency)?;
    let participant_base = format!(
        "kapsl-{}-{}-{}",
        sanitize_identifier(&manifest.project_name),
        model_id,
        replica_id
    );
    let fingerprint = model_fingerprint(manifest, &model_root)?;
    let shared = settings
        .live_resize
        .clone()
        .map(|policy| {
            let geometry = sglang_kv_geometry(&model_root)?;
            let context_length = settings
                .context_length
                .or(geometry.max_position_embeddings)
                .ok_or_else(|| {
                    "managed SGLang live_resize needs a context length, and config.json has no max_position_embeddings; set metadata.serving.sglang.context_length".to_string()
                })?;
            Ok::<_, String>(SglangSharedPool {
                deployment: deployment.clone(),
                participant_base: participant_base.clone(),
                model_fingerprint: fingerprint.clone(),
                device_id: u32::try_from(device_id)
                    .map_err(|_| format!("CUDA device {device_id} does not fit the KV contract"))?,
                geometry,
                context_length,
                pool_tokens,
                target_concurrency: u64::try_from(target_concurrency.max(1)).unwrap_or(u64::MAX),
                grant_ttl: (settings.startup_timeout + Duration::from_secs(60))
                    .min(Duration::from_secs(3600)),
                policy,
                low_since: Mutex::new(None),
            })
        })
        .transpose()?;
    let admitted_kv_bytes = match (&shared, settings.kv_pool_bytes) {
        (Some(_), _) => 0,
        (None, Some(bytes)) => bytes,
        (None, None) => kv_pool_claim_bytes(pool_tokens, kv_bytes_per_token(&model_root)?)?,
    };
    let memory_report = managed_sglang_memory_report(
        &model_root,
        device_id,
        model_id,
        replica_id,
        shared.is_none().then_some(admitted_kv_bytes),
    )?;

    let port = reserve_loopback_port()?;
    let replica_dir = deployment
        .runtime_root
        .join(format!("model-{model_id}-replica-{replica_id}"));
    std::fs::create_dir_all(&replica_dir).map_err(|error| {
        format!(
            "create managed SGLang model directory {}: {error}",
            replica_dir.display()
        )
    })?;
    // The shared tier builds its configuration per start, with that start's
    // provisioning grant.
    let participant_config = if shared.is_some() {
        String::new()
    } else {
        let participant_config = managed_kv_participant_config(
            &deployment.control_endpoint,
            &participant_base,
            &fingerprint,
            kapsl_kv_abi::KvParticipantMode::Opaque,
            &[device_id],
            deployment.lease_ttl_ms,
        )?;
        participant_config
            .validate()
            .map_err(|error| format!("managed SGLang participant config: {error}"))?;
        serde_json::to_string(&participant_config)
            .map_err(|error| format!("serialize managed SGLang participant config: {error}"))?
    };

    log::info!(
        "[sglang-memory] model={} replica={} device={} tier={} pool_tokens={} admitted_kv_pool_bytes={} admitted_static_bytes={}",
        manifest.project_name,
        replica_id,
        device_id,
        if shared.is_some() { "shared_pool" } else { "opaque" },
        pool_tokens,
        admitted_kv_bytes,
        memory_report
            .allocations
            .iter()
            .fold(0usize, |total, allocation| total
                .saturating_add(allocation.bytes)),
    );

    let driver = SglangDriver {
        python: deployment.python.clone(),
        model_root,
        served_model_name: manifest.project_name.clone(),
        port,
        pool_tokens,
        context_length: settings.context_length,
        cuda_visible_devices: child_cuda_visibility(&[device_id])?,
        participant_config,
        admitted_kv_bytes,
        shared,
    };
    let process = ManagedServerProcess::new(
        Box::new(driver),
        ManagedServerSpec {
            served_model_name: manifest.project_name.clone(),
            participant_base,
            replica_id,
            endpoint: format!("http://127.0.0.1:{port}"),
            log_path: replica_dir.join("sglang.log"),
            startup_timeout: settings.startup_timeout,
            target_concurrency: target_concurrency.max(1),
        },
    )?;
    ManagedServerEngine::create(deployment, process, model_id, memory_report)
}

#[cfg(test)]
mod tests;
