//! The child process: its process group, health revisions and the KV
//! readiness fence.

use crate::runtime::managed::tests::test_managed_process;
use crate::runtime::managed::ManagedVllmReplicaState;
#[cfg(target_os = "linux")]
use crate::runtime::managed::{linux_proc_stat_is_live_group_member, parse_linux_proc_stat};
use std::sync::atomic::Ordering;

#[cfg(target_os = "linux")]
#[test]
fn linux_proc_stat_parser_distinguishes_live_and_zombie_group_members() {
    let live = "101 (worker name (rank 0)) S 10 77 77 0 -1";
    let zombie = "102 (worker name) Z 10 77 77 0 -1";
    let other_group = "103 (worker name) S 10 88 88 0 -1";

    assert_eq!(parse_linux_proc_stat(live).unwrap(), (77, b'S'));
    assert_eq!(parse_linux_proc_stat(zombie).unwrap(), (77, b'Z'));
    assert_ne!(parse_linux_proc_stat(other_group).unwrap().0, 77);
    assert!(linux_proc_stat_is_live_group_member(live, 77).unwrap());
    assert!(!linux_proc_stat_is_live_group_member(zombie, 77).unwrap());
    assert!(!linux_proc_stat_is_live_group_member(other_group, 77).unwrap());
    assert!(parse_linux_proc_stat("malformed").is_err());
}

#[test]
fn stale_health_revision_cannot_restore_routability_or_revive_stopped_process() {
    let process = test_managed_process();
    assert!(!process.mark_routable(0, 0, 0), "Planned is not routable");

    process.generation.store(1, Ordering::Release);
    process
        .readiness
        .store(ManagedVllmReplicaState::Starting as u8, Ordering::Release);
    process.readiness_epoch.fetch_add(1, Ordering::AcqRel);
    let stale_probe = process.readiness_snapshot();

    process.mark_suspect();
    assert!(!process.mark_routable(stale_probe.0, stale_probe.1, stale_probe.2));
    let fresh_probe = process.readiness_snapshot();
    assert!(process.mark_routable(fresh_probe.0, fresh_probe.1, fresh_probe.2));
    assert_eq!(process.state(), ManagedVllmReplicaState::Routable);

    let pre_shutdown_probe = process.readiness_snapshot();
    assert!(process.terminate());
    process.mark_suspect();
    assert_eq!(process.state(), ManagedVllmReplicaState::Stopped);
    assert!(!process.mark_routable(
        pre_shutdown_probe.0,
        pre_shutdown_probe.1,
        pre_shutdown_probe.2
    ));
}

#[test]
fn kv_detach_fence_invalidates_routable_and_stale_health_but_not_stopped() {
    let process = test_managed_process();
    process.generation.store(1, Ordering::Release);
    process
        .readiness
        .store(ManagedVllmReplicaState::Starting as u8, Ordering::Release);
    process.readiness_epoch.fetch_add(1, Ordering::AcqRel);

    let initial_probe = process.readiness_snapshot();
    assert!(process.mark_routable(initial_probe.0, initial_probe.1, initial_probe.2));
    let stale_health = process.readiness_snapshot();
    process.kv_readiness_fence.advance();

    assert!(process.ensure_routable().is_err());
    assert_eq!(process.state(), ManagedVllmReplicaState::Suspect);
    assert!(!process.mark_routable(stale_health.0, stale_health.1, stale_health.2));

    let reactivated_probe = process.readiness_snapshot();
    assert!(process.mark_routable(
        reactivated_probe.0,
        reactivated_probe.1,
        reactivated_probe.2
    ));
    assert_eq!(process.state(), ManagedVllmReplicaState::Routable);
    assert_eq!(
        process.published_kv_readiness_epoch.load(Ordering::Acquire),
        process.kv_readiness_fence.snapshot()
    );

    let stopped_probe = process.readiness_snapshot();
    assert!(process.terminate());
    process.kv_readiness_fence.advance();
    assert_eq!(process.state(), ManagedVllmReplicaState::Stopped);
    assert!(!process.mark_routable(stopped_probe.0, stopped_probe.1, stopped_probe.2));
    assert_eq!(process.state(), ManagedVllmReplicaState::Stopped);
}
