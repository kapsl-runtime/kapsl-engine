//! The memory of an isolated worker: its report, the planned GGUF report
//! and the reservation the parent holds for it.

use crate::runtime::memory::{MemoryAdmissionFailure, MemoryDomain, MemoryOwner};
use crate::runtime::model::backend::tests::{device_info, roomy_host_info, MIB};
use crate::runtime::model::backend::{
    estimated_model_memory, isolated_reservation_line, isolated_worker_memory_report,
    isolated_worker_report_from_plan, reserve_isolated_worker_memory,
};
use crate::runtime::model::NoBackendPacks;
use crate::runtime::resources::RuntimeResources;
use kapsl_core::EngineKind;
use kapsl_engine_api::{
    MemoryAllocationClass as EngineMemoryClass, MemoryAllocationSource, MemoryReport,
};
use std::sync::Arc;

#[test]
fn isolated_worker_report_charges_weights_and_workspace_per_cuda_device() {
    let file = tempfile::NamedTempFile::new().unwrap();
    file.as_file().set_len(400 * MIB as u64).unwrap();
    let domains = [
        MemoryDomain::Cuda { device_id: 0 },
        MemoryDomain::Cuda { device_id: 1 },
    ];
    let report = isolated_worker_memory_report(file.path(), &domains, 9, 0).unwrap();
    assert_eq!(report.allocations.len(), 4);
    let estimate = estimated_model_memory(file.path()).unwrap();
    let weights: Vec<_> = report
        .allocations
        .iter()
        .filter(|a| a.class == EngineMemoryClass::PersistentWeights)
        .collect();
    assert_eq!(weights.len(), 2);
    assert!(weights.iter().all(|a| a.bytes == estimate.session_bytes));
    assert!(weights
        .iter()
        .all(|a| a.source == MemoryAllocationSource::BackendManaged));
    let ids: std::collections::HashSet<_> = report
        .allocations
        .iter()
        .map(|a| &a.allocation_id)
        .collect();
    assert_eq!(
        ids.len(),
        4,
        "allocation ids are unique per device and kind"
    );
}

// Run 9, check m: a 491,400,032 B Qwen GGUF. The file-size estimate held
// 882,685,496 B for its worker while an in-process load of the same model
// planned 2,030,401,376 B (weights, compute buffers and llama.cpp's native KV,
// which the backend plans when no runtime pool owns the KV).
const QWEN_FILE: usize = 491_400_032;
const QWEN_SCRATCH: usize = 703_727_104;
const QWEN_NATIVE_KV: usize = 835_274_240;

fn gguf_plan(device_ids: &[usize], with_host: bool) -> MemoryReport {
    use kapsl_engine_api::{
        MemoryAllocation, MemoryAllocationClass as C, MemoryAllocationSource as Source,
        MemoryDomain as D,
    };
    let row = |domain: D, class: C, source: Source, bytes: usize, id: &str| MemoryAllocation {
        allocation_id: id.to_string(),
        domain,
        class,
        source,
        bytes,
    };
    let mut allocations = Vec::new();
    for &device_id in device_ids {
        let cuda = || D::Cuda { device_id };
        allocations.push(row(
            cuda(),
            C::PersistentWeights,
            Source::BackendManaged,
            QWEN_FILE,
            "w",
        ));
        allocations.push(row(
            cuda(),
            C::TransientWorkspace,
            Source::BackendManaged,
            QWEN_SCRATCH,
            "s",
        ));
        allocations.push(row(
            cuda(),
            C::KvCache,
            Source::BackendManaged,
            QWEN_NATIVE_KV,
            "kv",
        ));
    }
    if with_host {
        allocations.push(row(
            D::Host,
            C::ModelSession,
            Source::BackendManaged,
            93_592_576,
            "h",
        ));
    }
    // A pool-owned KV row is the runtime's, never the parent's to charge for a child.
    allocations.push(row(
        D::Cuda {
            device_id: device_ids[0],
        },
        C::KvCache,
        Source::RuntimeManaged,
        0,
        "pool-kv",
    ));
    MemoryReport { allocations }
}

fn cuda_total(report: &MemoryReport, device_id: usize) -> usize {
    report
        .allocations
        .iter()
        .filter(|a| a.domain == kapsl_engine_api::MemoryDomain::Cuda { device_id })
        .map(|a| a.bytes)
        .sum()
}

#[test]
fn an_isolated_gguf_worker_is_leased_at_the_in_process_plan() {
    let file = tempfile::NamedTempFile::new().unwrap();
    file.as_file().set_len(QWEN_FILE as u64).unwrap();
    let domains = [MemoryDomain::Cuda { device_id: 0 }];
    // What the file-size estimate held in run 9.
    let estimate = isolated_worker_memory_report(file.path(), &domains, 1, 0).unwrap();
    assert_eq!(cuda_total(&estimate, 0), 882_685_496);

    let planned = gguf_plan(&[0], true);
    let (report, notes) = isolated_worker_report_from_plan(&planned, &estimate, &domains, 1, 0);
    assert!(notes.is_empty(), "nothing fell back: {notes:?}");
    assert_eq!(cuda_total(&report, 0), 2_030_401_376, "the in-process plan");
    assert!(
        cuda_total(&report, 0) > cuda_total(&estimate, 0),
        "KV and compute buffers are no longer left out"
    );
    // Only the worker's own domain, only what a backend manages itself.
    assert!(report.allocations.iter().all(|a| a.domain
        == kapsl_engine_api::MemoryDomain::Cuda { device_id: 0 }
        && a.source == kapsl_engine_api::MemoryAllocationSource::BackendManaged
        && a.allocation_id.starts_with("isolated-worker:1:0:cuda:0:")));
    // One row per class, with distinct ids (the ledger keys on them).
    let ids: std::collections::HashSet<_> = report
        .allocations
        .iter()
        .map(|a| a.allocation_id.clone())
        .collect();
    assert_eq!(ids.len(), report.allocations.len());
}

#[test]
fn an_isolated_gguf_report_follows_the_devices_the_worker_uses() {
    let planned = gguf_plan(&[0, 1], true);
    let file = tempfile::NamedTempFile::new().unwrap();
    file.as_file().set_len(QWEN_FILE as u64).unwrap();
    let both = [
        MemoryDomain::Cuda { device_id: 0 },
        MemoryDomain::Cuda { device_id: 1 },
        MemoryDomain::Host,
    ];
    let estimate_for = |domains: &[MemoryDomain]| {
        isolated_worker_memory_report(file.path(), domains, 2, 1).unwrap()
    };
    let (report, notes) =
        isolated_worker_report_from_plan(&planned, &estimate_for(&both), &both, 2, 1);
    // The plan's single host row is a model row; its workspace comes from the estimate.
    assert_eq!(
        notes,
        vec!["host workspace from the file-size estimate".to_string()]
    );
    assert_eq!(cuda_total(&report, 0), 2_030_401_376);
    assert_eq!(cuda_total(&report, 1), 2_030_401_376);
    assert!(report
        .allocations
        .iter()
        .any(|a| a.domain == kapsl_engine_api::MemoryDomain::Host));
    let one = [MemoryDomain::Cuda { device_id: 1 }];
    let (only_one, _) = isolated_worker_report_from_plan(&planned, &estimate_for(&one), &one, 2, 1);
    assert_eq!(cuda_total(&only_one, 0), 0, "device 0 is not the worker's");
    assert_eq!(cuda_total(&only_one, 1), 2_030_401_376);
}

#[test]
fn a_worker_domain_the_plan_leaves_empty_takes_the_estimate_rows() {
    // The plan places everything on cuda:0; the worker also uses cuda:1 (another ordinal,
    // or `KAPSL_GGUF_N_GPU_LAYERS=0`). An empty domain would get runtime-managed CUDA
    // claims from the authority, which are refused without an admitted pool workload.
    let file = tempfile::NamedTempFile::new().unwrap();
    file.as_file().set_len(QWEN_FILE as u64).unwrap();
    let domains = [
        MemoryDomain::Cuda { device_id: 0 },
        MemoryDomain::Cuda { device_id: 1 },
    ];
    let estimate = isolated_worker_memory_report(file.path(), &domains, 3, 0).unwrap();
    let planned = gguf_plan(&[0], false);
    let (report, notes) = isolated_worker_report_from_plan(&planned, &estimate, &domains, 3, 0);
    assert_eq!(
        cuda_total(&report, 0),
        2_030_401_376,
        "the planned device keeps its plan"
    );
    assert_eq!(
        cuda_total(&report, 1),
        cuda_total(&estimate, 1),
        "the empty device takes the estimate"
    );
    assert_eq!(notes.len(), 2, "a note per missing row: {notes:?}");
    assert!(notes.iter().all(|note| note.starts_with("cuda:1 ")));
    // Every worker domain now has a model row and a workspace row.
    for device_id in [0usize, 1] {
        let domain = kapsl_engine_api::MemoryDomain::Cuda { device_id };
        assert!(report.allocations.iter().any(|a| a.domain == domain
            && a.class == kapsl_engine_api::MemoryAllocationClass::PersistentWeights));
        assert!(report.allocations.iter().any(|a| a.domain == domain
            && a.class == kapsl_engine_api::MemoryAllocationClass::TransientWorkspace));
    }
}

#[test]
fn a_plan_that_only_holds_host_rows_leaves_a_cuda_worker_on_the_estimate() {
    // Every layer on the CPU: the backend plans host rows only, whatever the worker's domain.
    let file = tempfile::NamedTempFile::new().unwrap();
    file.as_file().set_len(QWEN_FILE as u64).unwrap();
    let domains = [MemoryDomain::Cuda { device_id: 0 }];
    let estimate = isolated_worker_memory_report(file.path(), &domains, 4, 0).unwrap();
    let host_only = MemoryReport {
        allocations: vec![kapsl_engine_api::MemoryAllocation {
            allocation_id: "h".into(),
            domain: kapsl_engine_api::MemoryDomain::Host,
            class: kapsl_engine_api::MemoryAllocationClass::ModelSession,
            source: kapsl_engine_api::MemoryAllocationSource::BackendManaged,
            bytes: QWEN_FILE,
        }],
    };
    let (report, notes) = isolated_worker_report_from_plan(&host_only, &estimate, &domains, 4, 0);
    assert_eq!(cuda_total(&report, 0), cuda_total(&estimate, 0));
    assert_eq!(notes.len(), 2, "{notes:?}");
    assert!(report
        .allocations
        .iter()
        .all(|a| a.domain == kapsl_engine_api::MemoryDomain::Cuda { device_id: 0 }));
}

#[test]
fn the_reservation_line_says_where_the_bytes_came_from() {
    let planned = gguf_plan(&[0], false);
    let domains = [MemoryDomain::Cuda { device_id: 0 }];
    let file = tempfile::NamedTempFile::new().unwrap();
    file.as_file().set_len(QWEN_FILE as u64).unwrap();
    let estimate = isolated_worker_memory_report(file.path(), &domains, 5, 2).unwrap();
    let (report, notes) = isolated_worker_report_from_plan(&planned, &estimate, &domains, 5, 2);
    let line = isolated_reservation_line(5, 2, "planned", &report, &notes);
    assert!(line.starts_with("[memory-authority] isolated worker 5/2 reservation: source=planned total=2030401376 rows=["), "{line}");
    assert!(
        line.contains("cuda:0:persistentweights=491400032"),
        "{line}"
    );
    assert!(
        line.contains("cuda:0:transientworkspace=703727104"),
        "{line}"
    );
    assert!(line.contains("cuda:0:kvcache=835274240"), "{line}");
    assert!(line.ends_with("notes=[]"), "{line}");
    let fallback = isolated_reservation_line(
        5,
        2,
        "estimate",
        &estimate,
        &["planning on cuda:0 failed (stat GGUF model)".to_string()],
    );
    assert!(fallback.contains("source=estimate"), "{fallback}");
    assert!(
        fallback.contains("notes=[planning on cuda:0 failed (stat GGUF model)]"),
        "{fallback}"
    );
}

#[tokio::test]
async fn a_planned_isolated_worker_is_leased_at_the_plan_and_released_with_it() {
    let resources = RuntimeResources::new(&roomy_host_info(), NoBackendPacks::shared()).unwrap();
    let file = tempfile::NamedTempFile::new().unwrap();
    file.as_file().set_len(64 * MIB as u64).unwrap();
    let owner = MemoryOwner::new(73, 0);
    let used = |resources: &Arc<RuntimeResources>| {
        resources
            .memory()
            .snapshot()
            .rows
            .iter()
            .filter(|row| row.owner == owner)
            .map(|row| row.reserved_bytes.max(row.committed_bytes))
            .sum::<usize>()
    };
    // A host-domain plan: a 300 MiB session row and a 700 MiB workspace row.
    let planned = MemoryReport {
        allocations: vec![
            kapsl_engine_api::MemoryAllocation {
                allocation_id: "w".into(),
                domain: kapsl_engine_api::MemoryDomain::Host,
                class: kapsl_engine_api::MemoryAllocationClass::ModelSession,
                source: kapsl_engine_api::MemoryAllocationSource::BackendManaged,
                bytes: 300 * MIB,
            },
            kapsl_engine_api::MemoryAllocation {
                allocation_id: "s".into(),
                domain: kapsl_engine_api::MemoryDomain::Host,
                class: kapsl_engine_api::MemoryAllocationClass::TransientWorkspace,
                source: kapsl_engine_api::MemoryAllocationSource::BackendManaged,
                bytes: 700 * MIB,
            },
        ],
    };
    let memory = reserve_isolated_worker_memory(
        file.path(),
        &[MemoryDomain::Host],
        &resources,
        73,
        0,
        EngineKind::GgufGenerate,
        1,
        Ok(&planned),
    )
    .await
    .expect("fits");
    assert_eq!(
        used(&resources),
        1000 * MIB,
        "the lease is the plan, not the file estimate"
    );
    drop(memory);
    assert_eq!(used(&resources), 0);
}

#[tokio::test]
async fn an_isolated_worker_holds_a_parent_lease_until_it_exits() {
    let resources = RuntimeResources::new(&roomy_host_info(), NoBackendPacks::shared()).unwrap();
    let file = tempfile::NamedTempFile::new().unwrap();
    file.as_file().set_len(64 * MIB as u64).unwrap();
    let owner = MemoryOwner::new(71, 0);
    let host_used = |resources: &Arc<RuntimeResources>| {
        resources
            .memory()
            .snapshot()
            .rows
            .iter()
            .filter(|row| row.owner == owner)
            .map(|row| row.reserved_bytes.max(row.committed_bytes))
            .sum::<usize>()
    };
    assert_eq!(host_used(&resources), 0);
    let memory = reserve_isolated_worker_memory(
        file.path(),
        &[MemoryDomain::Host],
        &resources,
        71,
        0,
        EngineKind::Native,
        1,
        Err("test: no plan"),
    )
    .await
    .expect("a 64 MiB model fits a 64 GiB host");
    let estimate = estimated_model_memory(file.path()).unwrap();
    assert!(
        host_used(&resources) >= estimate.session_bytes,
        "the parent now charges the worker's weights: {}",
        host_used(&resources)
    );
    drop(memory);
    assert_eq!(host_used(&resources), 0, "released when the worker is gone");
}

#[tokio::test]
async fn an_isolated_worker_that_does_not_fit_is_denied_before_spawning() {
    // A 9 GiB (sparse) model plans 11+ GiB on a 10 GiB host.
    let resources = RuntimeResources::new(&device_info(), NoBackendPacks::shared()).unwrap();
    let file = tempfile::NamedTempFile::new().unwrap();
    file.as_file().set_len(9 * 1024 * MIB as u64).unwrap();
    let error = reserve_isolated_worker_memory(
        file.path(),
        &[MemoryDomain::Host],
        &resources,
        72,
        0,
        EngineKind::Native,
        1,
        Err("test: no plan"),
    )
    .await
    .err()
    .expect("denied");
    assert!(
        error.downcast_ref::<MemoryAdmissionFailure>().is_some(),
        "typed, so the API answers 409 and the arbiter may reclaim: {error}"
    );
}

/// The reservation is made before the worker process starts. Its model is
/// still loading while the worker starts and until the model is installed,
/// for the pressure release that must not stop a model that outranks it.
#[tokio::test]
async fn an_isolated_worker_load_counts_as_loading_until_the_model_is_installed() {
    use crate::runtime::model::reclaim::loading_requester;
    let resources = RuntimeResources::new(&roomy_host_info(), NoBackendPacks::shared()).unwrap();
    let file = tempfile::NamedTempFile::new().unwrap();
    file.as_file().set_len(64 * MIB as u64).unwrap();
    assert_eq!(loading_requester(&resources), None);
    let memory = reserve_isolated_worker_memory(
        file.path(),
        &[MemoryDomain::Host],
        &resources,
        74,
        0,
        EngineKind::Native,
        3,
        Err("test: no plan"),
    )
    .await
    .expect("fits");
    // Reserved, worker not started: loading.
    assert_eq!(loading_requester(&resources), Some((74, 3)));
    // Not even a ready worker ends it: only the install does.
    assert_eq!(loading_requester(&resources), Some((74, 3)));
    resources.priority().finish_loading_of(74);
    assert_eq!(loading_requester(&resources), None);
    drop(memory);
}

/// A reservation that is refused leaves no registration behind.
#[tokio::test]
async fn a_refused_isolated_worker_reservation_leaves_no_loading_registration() {
    use crate::runtime::model::reclaim::loading_requester;
    let resources = RuntimeResources::new(&device_info(), NoBackendPacks::shared()).unwrap();
    let file = tempfile::NamedTempFile::new().unwrap();
    file.as_file().set_len(9 * 1024 * MIB as u64).unwrap();
    let outcome = reserve_isolated_worker_memory(
        file.path(),
        &[MemoryDomain::Host],
        &resources,
        75,
        0,
        EngineKind::Native,
        1,
        Err("test: no plan"),
    )
    .await;
    assert!(outcome.is_err());
    assert_eq!(loading_requester(&resources), None);
}
