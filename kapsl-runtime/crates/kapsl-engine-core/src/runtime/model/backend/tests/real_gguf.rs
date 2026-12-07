//! Planning an isolated worker from a real GGUF file. Opt-in: the tests
//! are `#[ignore]` and need `KAPSL_TEST_GGUF`.

use crate::runtime::memory::{MemoryDomain, MemoryOwner};
use crate::runtime::model::backend::tests::roomy_host_info;
use crate::runtime::model::backend::{
    create_runtime_backend_for_device_with_pool, isolated_reservation_line,
    isolated_worker_memory_report, isolated_worker_report_from_plan,
    planned_gguf_report_for_worker, reserve_isolated_worker_memory,
};
use crate::runtime::model::NoBackendPacks;
use crate::runtime::resources::RuntimeResources;
use kapsl_core::loader::Manifest;
use kapsl_core::EngineKind;
use kapsl_engine_api::MemoryReport;
use std::path::PathBuf;
use std::sync::Arc;

// ---- real-GGUF checks of the planning backend the parent builds for an isolated worker (opt-in)
//
//   KAPSL_GGUF_N_GPU_LAYERS=0 KAPSL_TEST_GGUF=/path/qwen2.5-0.5b-instruct-q4_k_m.gguf \
//     cargo test -p kapsl --features gpu-device-pool real_gguf_planning -- --ignored --test-threads=1 --nocapture
#[cfg(feature = "gpu-device-pool")]
fn real_gguf() -> PathBuf {
    PathBuf::from(std::env::var("KAPSL_TEST_GGUF").expect("set KAPSL_TEST_GGUF to a .gguf path"))
}

#[cfg(feature = "gpu-device-pool")]
fn gguf_manifest() -> Manifest {
    serde_json::from_value(serde_json::json!({
        "project_name": "qwen-test",
        "framework": "gguf",
        "version": "1.0.0",
        "created_at": "2026-11-22",
        "model_file": "model.gguf",
        "hardware_requirements": { "preferred_provider": "cpu" },
    }))
    .expect("a GGUF manifest")
}

#[cfg(feature = "gpu-device-pool")]
fn backend_managed_total(report: &MemoryReport, domain: &kapsl_engine_api::MemoryDomain) -> usize {
    report
        .allocations
        .iter()
        .filter(|a| {
            &a.domain == domain
                && a.source == kapsl_engine_api::MemoryAllocationSource::BackendManaged
        })
        .map(|a| a.bytes)
        .sum()
}

#[cfg(feature = "gpu-device-pool")]
#[tokio::test]
#[ignore = "needs KAPSL_TEST_GGUF (real GGUF, CPU)"]
async fn real_gguf_planning_a_cpu_isolated_worker_is_leased_at_its_backends_planned_memory() {
    let path = real_gguf();
    let info = roomy_host_info();
    let resources = RuntimeResources::new(&info, NoBackendPacks::shared()).unwrap();
    let manifest = gguf_manifest();
    // What the backend itself plans for an in-process load (built without a pool, as the worker is).
    let direct = create_runtime_backend_for_device_with_pool(
        &manifest, None, "cpu", 0, &info, None, &resources, 7, 0, false,
    )
    .expect("a GGUF backend is built on the CPU")
    .planned_memory(&path)
    .expect("planned_memory on a real GGUF");
    let host = kapsl_engine_api::MemoryDomain::Host;
    let direct_host = backend_managed_total(&direct, &host);
    eprintln!(
        "planned_memory rows: {:?}",
        direct
            .allocations
            .iter()
            .map(|a| (
                format!("{:?}", a.domain),
                format!("{:?}", a.class),
                a.source,
                a.bytes
            ))
            .collect::<Vec<_>>()
    );
    assert!(
        direct_host > 0,
        "the backend plans host memory for a CPU GGUF"
    );

    // The helper (no CUDA domain: the host is planned once) returns the same plan.
    let domains = [MemoryDomain::Host];
    let planned = planned_gguf_report_for_worker(
        &manifest, None, &domains, &info, None, &resources, 7, 0, &path,
    )
    .expect("planned_gguf_report_for_worker on a real GGUF");
    assert_eq!(backend_managed_total(&planned, &host), direct_host);

    // The reservation it becomes equals that plan to the byte (nothing fell back) ...
    let estimate =
        isolated_worker_memory_report(&path, &domains, 7, 0, EngineKind::GgufGenerate, 1, false)
            .unwrap();
    let (report, notes) = isolated_worker_report_from_plan(&planned, &estimate, &domains, 7, 0);
    eprintln!(
        "{}",
        isolated_reservation_line(7, 0, "planned", &report, &notes)
    );
    let reserved: usize = report.allocations.iter().map(|a| a.bytes).sum();
    let from_plan = estimate_notes_free(&notes, reserved, direct_host, &estimate);
    assert!(
        from_plan,
        "reserved {reserved} B, backend planned {direct_host} B, notes {notes:?}"
    );

    // ... and so does the lease the authority holds, released with the worker.
    let owner = MemoryOwner::new(7, 0);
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
    let lease = reserve_isolated_worker_memory(
        &path,
        &domains,
        &resources,
        7,
        0,
        EngineKind::GgufGenerate,
        1,
        false,
        1,
        Ok(&planned),
    )
    .await
    .expect("a 0.5B model fits a 64 GiB host");
    assert_eq!(used(&resources), reserved, "the lease is the reservation");
    drop(lease);
    assert_eq!(used(&resources), 0);
}

/// The reservation equals the backend's plan when no row fell back; when the plan lacked a workspace
/// row the estimate filled exactly that row.
#[cfg(feature = "gpu-device-pool")]
fn estimate_notes_free(
    notes: &[String],
    reserved: usize,
    planned_host: usize,
    estimate: &MemoryReport,
) -> bool {
    if notes.is_empty() {
        return reserved == planned_host;
    }
    let ws: usize = estimate
        .allocations
        .iter()
        .filter(|a| a.class == kapsl_engine_api::MemoryAllocationClass::TransientWorkspace)
        .map(|a| a.bytes)
        .sum();
    notes.len() == 1 && reserved == planned_host + ws
}

#[cfg(feature = "gpu-device-pool")]
#[test]
#[ignore = "needs KAPSL_TEST_GGUF (real GGUF, CPU)"]
fn real_gguf_planning_a_cuda_worker_on_a_cpu_build_falls_back_to_the_estimate_per_domain() {
    let path = real_gguf();
    let info = roomy_host_info();
    let resources = RuntimeResources::new(&info, NoBackendPacks::shared()).unwrap();
    let manifest = gguf_manifest();
    let domains = [MemoryDomain::Cuda { device_id: 0 }];
    let estimate =
        isolated_worker_memory_report(&path, &domains, 8, 0, EngineKind::GgufGenerate, 1, false)
            .unwrap();
    let cuda = kapsl_engine_api::MemoryDomain::Cuda { device_id: 0 };
    match planned_gguf_report_for_worker(
        &manifest, None, &domains, &info, None, &resources, 8, 0, &path,
    ) {
        Err(reason) => {
            eprintln!("planning refused (warning logged): {reason}");
            assert!(!reason.is_empty());
        }
        Ok(planned) => {
            // A CPU build places nothing on a CUDA ordinal: the domain must not be left empty.
            let (report, notes) =
                isolated_worker_report_from_plan(&planned, &estimate, &domains, 8, 0);
            eprintln!(
                "{}",
                isolated_reservation_line(8, 0, "planned+estimate", &report, &notes)
            );
            assert_eq!(
                backend_managed_total(&report, &cuda),
                backend_managed_total(&estimate, &cuda),
                "a CUDA worker domain with no planned rows reserves the estimate (notes {notes:?})"
            );
            assert!(!notes.is_empty());
        }
    }
}

#[cfg(feature = "gpu-device-pool")]
#[test]
#[ignore = "needs KAPSL_TEST_GGUF (real GGUF, CPU)"]
fn real_gguf_planning_a_model_that_cannot_be_planned_keeps_the_estimate() {
    let real = real_gguf();
    let info = roomy_host_info();
    let resources = RuntimeResources::new(&info, NoBackendPacks::shared()).unwrap();
    let manifest = gguf_manifest();
    // `planned_memory` stats the file: a path that is gone cannot be planned.
    let gone = real.with_file_name("no-such-model.gguf");
    let err = planned_gguf_report_for_worker(
        &manifest,
        None,
        &[MemoryDomain::Host],
        &info,
        None,
        &resources,
        9,
        0,
        &gone,
    )
    .expect_err("a missing model cannot be planned");
    assert!(err.contains("planning on cpu:0 failed"), "{err}");
    // A model that is not GGUF is not planned from a backend at all.
    let mut onnx = gguf_manifest();
    onnx.framework = "onnx".to_string();
    let err = planned_gguf_report_for_worker(
        &onnx,
        None,
        &[MemoryDomain::Host],
        &info,
        None,
        &resources,
        9,
        0,
        &real,
    )
    .expect_err("not GGUF");
    assert!(err.contains("not a GGUF model"), "{err}");
    // The reservation then reports the estimate, and says why.
    let estimate = isolated_worker_memory_report(
        &real,
        &[MemoryDomain::Host],
        9,
        0,
        EngineKind::GgufGenerate,
        1,
        false,
    )
    .unwrap();
    let line = isolated_reservation_line(9, 0, "estimate", &estimate, &[err]);
    assert!(
        line.contains("source=estimate") && line.contains("notes=[not a GGUF model"),
        "{line}"
    );
}
