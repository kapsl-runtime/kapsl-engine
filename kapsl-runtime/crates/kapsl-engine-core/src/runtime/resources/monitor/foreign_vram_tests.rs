use super::{
    aggregate_foreign_vram, compute_apps_show_mps, is_own_process, parse_uuid_index,
    MAX_PROCESS_TREE_DEPTH,
};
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

#[test]
fn parses_uuid_index_csv() {
    let csv = "GPU-aaa, 0\nGPU-bbb, 1";
    let map = parse_uuid_index(csv);
    assert_eq!(map.get("GPU-aaa").copied(), Some(0));
    assert_eq!(map.get("GPU-bbb").copied(), Some(1));
    assert_eq!(map.len(), 2);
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
