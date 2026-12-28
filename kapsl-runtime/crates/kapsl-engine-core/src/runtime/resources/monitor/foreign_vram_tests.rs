use super::{
    aggregate_foreign_vram, compute_apps_show_mps, gpu_uuid_index, is_kapsl_process,
    is_own_process, MAX_PROCESS_TREE_DEPTH,
};
use kapsl_hal::device::{Device, DeviceBackend};
use std::collections::HashMap;

const MIB: usize = 1024 * 1024;

/// The engine's own PID in these tests.
fn ours(pid: u32) -> bool {
    pid == 4242
}

/// A process table as `child -> parent`.
fn parents(pairs: &[(u32, u32)]) -> impl FnMut(u32) -> Option<u32> {
    let table = pairs.iter().copied().collect::<HashMap<u32, u32>>();
    move |pid| table.get(&pid).copied()
}

fn uuid_index(pairs: &[(&str, usize)]) -> HashMap<String, usize> {
    pairs.iter().map(|(u, i)| ((*u).to_string(), *i)).collect()
}

/// One inventory row, as `kapsl-hal` reports a device.
fn device(id: usize, backend: DeviceBackend, uuid: Option<&str>) -> Device {
    Device {
        id,
        name: format!("test-device-{id}"),
        backend,
        memory_mb: 24 * 1024,
        compute_units: 1,
        pci_bus_id: None,
        partition_id: uuid.map(str::to_string),
        driver_version: None,
        cuda_version: None,
        compute_capability: None,
        utilization_gpu_pct: None,
        temperature_c: None,
        supports_fp16: true,
        supports_int8: true,
    }
}

#[test]
fn uuid_index_comes_from_the_cuda_rows_of_the_inventory() {
    let map = gpu_uuid_index(&[
        device(0, DeviceBackend::Cpu, None),
        device(0, DeviceBackend::Cuda, Some("GPU-aaa")),
        device(1, DeviceBackend::Cuda, Some(" GPU-bbb ")),
    ]);
    assert_eq!(map.get("GPU-aaa").copied(), Some(0));
    assert_eq!(map.get("GPU-bbb").copied(), Some(1));
    assert_eq!(map.len(), 2);
}

#[test]
fn a_gpu_without_a_uuid_is_left_out_of_the_index() {
    // Its compute-apps rows are then skipped, not counted against device 0.
    let map = gpu_uuid_index(&[
        device(0, DeviceBackend::Cuda, None),
        device(1, DeviceBackend::Cuda, Some("")),
        device(2, DeviceBackend::Cuda, Some("GPU-ccc")),
    ]);
    assert_eq!(map, uuid_index(&[("GPU-ccc", 2)]));
}

#[test]
fn sums_foreign_and_excludes_own_pid() {
    // Our PID is 4242. A trainer (pid 99) holds 6 GiB; our own 2 GiB row is
    // ignored so the ceiling only backs off for the neighbor's footprint.
    // Column layout is pid,process_name,used_memory,gpu_uuid.
    let csv = "99, python, 6144, GPU-aaa\n4242, kapsl, 2048, GPU-aaa";
    let foreign = aggregate_foreign_vram(csv, &uuid_index(&[("GPU-aaa", 0)]), ours);
    assert_eq!(foreign.get(&0).copied(), Some(6144 * MIB));
}

#[test]
fn attributes_by_device_and_sums_multiple_foreign_procs() {
    let csv = "10, a, 1024, GPU-aaa\n11, b, 2048, GPU-aaa\n12, c, 4096, GPU-bbb";
    let foreign = aggregate_foreign_vram(csv, &uuid_index(&[("GPU-aaa", 0), ("GPU-bbb", 1)]), ours);
    assert_eq!(foreign.get(&0).copied(), Some(3072 * MIB));
    assert_eq!(foreign.get(&1).copied(), Some(4096 * MIB));
}

#[test]
fn skips_rows_with_unknown_uuid_rather_than_misattributing() {
    // A GPU not in the index map (e.g. a MIG child or a device kapsl doesn't
    // manage) must not be folded into device 0.
    let csv = "10, trainer, 4096, GPU-unknown";
    let foreign = aggregate_foreign_vram(csv, &uuid_index(&[("GPU-aaa", 0)]), ours);
    assert!(foreign.is_empty());
}

#[test]
fn empty_when_only_our_pid_present() {
    let csv = "4242, kapsl, 8192, GPU-aaa";
    let foreign = aggregate_foreign_vram(csv, &uuid_index(&[("GPU-aaa", 0)]), ours);
    assert!(foreign.is_empty());
}

#[test]
fn detects_mps_server_row_and_ignores_plain_processes() {
    let plain = "99, python, 6144, GPU-aaa\n4242, kapsl, 2048, GPU-aaa";
    assert!(!compute_apps_show_mps(plain));

    let with_mps = "99, python, 6144, GPU-aaa\n77, nvidia-cuda-mps-server, 10240, GPU-aaa";
    assert!(compute_apps_show_mps(with_mps));
}

#[test]
fn kapsl_child_processes_are_not_foreign() {
    // GPU check 2026-12-04: the engine (4242) runs two managed vLLM servers
    // (500, 600), one with an engine-core worker (501). Only the trainer
    // (99, under init) is a co-tenant.
    let csv = "500, python, 2500, GPU-aaa\n501, python, 2100, GPU-aaa\n\
                   600, python, 2400, GPU-aaa\n99, python, 13936, GPU-aaa";
    let mut parent_of = parents(&[(500, 4242), (501, 500), (600, 4242), (99, 1), (4242, 1)]);
    let foreign = aggregate_foreign_vram(csv, &uuid_index(&[("GPU-aaa", 0)]), |pid| {
        is_own_process(pid, 4242, &mut parent_of)
    });
    assert_eq!(foreign.get(&0).copied(), Some(13936 * MIB));
}

#[test]
fn process_tree_walk_stops_at_unknown_parents_and_loops() {
    let mut parent_of = parents(&[(7, 4242), (8, 7), (20, 21), (21, 20), (30, 30)]);
    assert!(is_own_process(4242, 4242, &mut parent_of));
    assert!(is_own_process(8, 4242, &mut parent_of));
    // A process that exited, or one this PID namespace cannot see.
    assert!(!is_own_process(99, 4242, &mut parent_of));
    // A cycle from recycled PIDs, and a process that is its own parent.
    assert!(!is_own_process(20, 4242, &mut parent_of));
    assert!(!is_own_process(30, 4242, &mut parent_of));
    // Parent 0 (the kernel) ends the walk.
    assert!(!is_own_process(40, 4242, &mut parents(&[(40, 0)])));
    // A chain deeper than the bound is not followed to its end.
    let deep = (1..=MAX_PROCESS_TREE_DEPTH as u32 + 1)
        .map(|pid| (pid, pid + 1))
        .collect::<Vec<_>>();
    let top = MAX_PROCESS_TREE_DEPTH as u32 + 2;
    assert!(!is_own_process(1, top, &mut parents(&deep)));
    assert!(is_own_process(3, top, &mut parents(&deep)));
}

#[test]
fn a_kapsl_container_backend_is_not_foreign() {
    // What Docker makes of two container packs. The engine's children are only
    // the attached `docker start` clients (500, 600). A container's processes
    // hang under containerd's shim (700, 800), which init (1) adopted: the
    // container's PID 1, the adapter and the server it started.
    let table = [
        (4242, 1),
        (500, 4242),
        (700, 1),
        (701, 700),
        (702, 701),
        (703, 702),
        (600, 4242),
        (800, 1),
        (801, 800),
        (802, 801),
        (900, 1),
        (901, 900),
        (99, 1),
    ];
    let own = ["1a".repeat(32), "2b".repeat(32)];
    let cgroups = |pid: u32| match pid {
        // The systemd cgroup driver on cgroup v2, and the cgroupfs driver on
        // cgroup v1.
        701..=703 => Some(format!("0::/system.slice/docker-{}.scope\n", own[0])),
        801..=802 => Some(format!(
            "12:memory:/docker/{0}\n1:cpu:/docker/{0}\n",
            own[1]
        )),
        // Somebody else's container.
        901 => Some(format!(
            "0::/system.slice/docker-{}.scope\n",
            "3c".repeat(32)
        )),
        99 => Some("0::/user.slice/user-1000.slice/session-2.scope\n".to_string()),
        _ => None,
    };
    let csv = "702, python, 512, GPU-aaa\n703, python, 11776, GPU-aaa\n\
                   802, python, 4096, GPU-bbb\n901, python, 1024, GPU-bbb\n\
                   99, python, 2048, GPU-aaa";
    let gpus = uuid_index(&[("GPU-aaa", 0), ("GPU-bbb", 1)]);
    let foreign = |own_containers: &[String]| {
        let mut parent_of = parents(&table);
        aggregate_foreign_vram(csv, &gpus, |pid| {
            is_kapsl_process(pid, 4242, own_containers, &mut parent_of, cgroups)
        })
    };
    // Only the trainer and the other container are co-tenants.
    assert_eq!(
        foreign(&own),
        HashMap::from([(0, 2048 * MIB), (1, 1024 * MIB)])
    );
    // A container that is not Kapsl's counts, whoever runs in it.
    assert_eq!(
        foreign(&own[..1]),
        HashMap::from([(0, 2048 * MIB), (1, (4096 + 1024) * MIB)])
    );
}

#[test]
fn cgroups_are_read_only_when_kapsl_runs_containers() {
    let own = ["1a".repeat(32)];
    let mut parent_of = parents(&[(4242, 1), (500, 4242), (99, 1)]);
    let mut asked = Vec::new();
    for (pid, containers) in [(500, &own[..]), (99, &[]), (99, &own[..])] {
        is_kapsl_process(pid, 4242, containers, &mut parent_of, |pid| {
            asked.push((pid, containers.len()));
            None
        });
    }
    // Not for a child of the engine, nor without containers.
    assert_eq!(asked, [(99, 1)]);
}
