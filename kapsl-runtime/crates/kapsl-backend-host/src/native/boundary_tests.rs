//! Load a real cdylib built against the published ABI. The only substitution
//! is the physical pool; loading, initialization, callbacks and dispatch are
//! the production host path. No CUDA driver, GPU or performance gates.
use crate::native::{
    allocator, describe_backend, load_native_backend_pack, pack_capabilities_from_abi, tests,
    validate_native_backend_api, validate_native_backend_descriptor, ActiveNativePack,
    NativePackInstance, NativePackedEngine,
};
use allocator::tests::{ElasticFixture, FakePool, ELASTIC_POOL_BYTES};
use futures::StreamExt;
use kapsl_backend_abi::*;
use kapsl_core::Manifest;
use kapsl_engine_api::{
    BatchingMode, BinaryTensorPacket, CancellationToken, Engine, EngineError, EngineMetrics,
    InferenceRequest, MemoryAllocationSource, MemoryDomain, TensorDtype,
};
use kapsl_engine_core::runtime::memory::MemoryAllocationClass as RuntimeMemoryClass;
use std::ffi::c_void;
use std::path::Path;
use std::sync::{Arc, OnceLock};

fn adapter_library() -> (std::path::PathBuf, String) {
    let executable = std::env::current_exe().unwrap();
    let root = executable.parent().unwrap().to_path_buf();
    let filename = format!(
        "{}kapsl_native_test_adapter{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    );
    assert!(
        root.join(&filename).is_file(),
        "Cargo must build the native adapter cdylib at {}",
        root.join(&filename).display()
    );
    (root, filename)
}

fn pack() -> Arc<ActiveNativePack> {
    static PACK: OnceLock<Arc<ActiveNativePack>> = OnceLock::new();
    Arc::clone(PACK.get_or_init(|| {
        let (root, filename) = adapter_library();
        let mut manifest = tests::test_manifest("cuda", kapsl_native_test_adapter::CAPABILITIES);
        manifest.backend = "fake-native".into();
        manifest.entrypoint = filename;
        load_native_backend_pack(&manifest, &root).unwrap()
    }))
}

/// The test pack as a pack without concurrent inference: the host calls it
/// for nothing else while a request runs.
fn exclusive_pack() -> Arc<ActiveNativePack> {
    static PACK: OnceLock<Arc<ActiveNativePack>> = OnceLock::new();
    Arc::clone(PACK.get_or_init(|| {
        let shared = pack();
        let mut api = shared.api;
        api.capabilities &= !KAPSL_BACKEND_CAP_CONCURRENT_INFERENCE;
        let (root, filename) = adapter_library();
        Arc::new(ActiveNativePack {
            manifest: shared.manifest.clone(),
            api,
            // A second handle to the same library keeps the table's
            // functions loaded for as long as this pack lives.
            // SAFETY: the library is the test adapter the shared pack loaded.
            library: unsafe { libloading::Library::new(root.join(filename)) }.unwrap(),
        })
    }))
}

fn model(mode: &str) -> Manifest {
    serde_json::from_value(serde_json::json!({
        "project_name": mode, "framework": "onnx", "version": "1.0",
        "created_at": "2026-09-10", "model_file": "fake.onnx"
    }))
    .unwrap()
}

fn engine(
    pool: &Arc<FakePool>,
    owner: (u32, u32),
    mode: &str,
) -> Result<NativePackedEngine, String> {
    engine_with_options(pool, owner, mode, &serde_json::Map::new())
}

fn engine_with_options(
    pool: &Arc<FakePool>,
    owner: (u32, u32),
    mode: &str,
    options: &serde_json::Map<String, serde_json::Value>,
) -> Result<NativePackedEngine, String> {
    engine_of(pack(), pool, owner, mode, options)
}

fn engine_of(
    pack: Arc<ActiveNativePack>,
    pool: &Arc<FakePool>,
    owner: (u32, u32),
    mode: &str,
    options: &serde_json::Map<String, serde_json::Value>,
) -> Result<NativePackedEngine, String> {
    let host = pool.host(owner.0, owner.1, 2048);
    NativePackInstance::initialize_with_host(pack, &model(mode), host, 0, owner.0, owner.1, options)
        .map(NativePackedEngine::new)
}

fn request() -> InferenceRequest {
    InferenceRequest::new(BinaryTensorPacket::new(vec![1], TensorDtype::Uint8, vec![7]).unwrap())
}

fn probe(instance: &NativePackInstance, counter: u32) -> u64 {
    unsafe {
        let function: libloading::Symbol<'_, unsafe extern "C" fn(*mut c_void, u32) -> u64> =
            instance.pack.library.get(b"kapsl_test_probe_v1\0").unwrap();
        function(instance.handle, counter)
    }
}

async fn wait_started(instance: &NativePackInstance, count: u64) {
    tokio::time::timeout(std::time::Duration::from_secs(3), async {
        while probe(instance, 0) < count {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("fake adapter never entered inference");
}

#[tokio::test]
async fn packaged_assets_reach_the_adapter_after_source_and_extraction_cleanup() {
    use crate::test_package::write_test_package;
    use kapsl_core::PackageLoader;

    let temp = tempfile::tempdir().unwrap();
    let context = temp.path().join("source");
    std::fs::create_dir_all(context.join("graphs")).unwrap();
    std::fs::create_dir_all(context.join("assets")).unwrap();
    let files = [
        ("graphs/model.onnx", "fake model"),
        ("vocab.json", "root vocabulary"),
        ("graphs/vocab.json", "graph vocabulary"),
        ("assets/config.json", "model configuration"),
    ];
    for (relative, contents) in files {
        std::fs::write(context.join(relative), contents).unwrap();
    }
    let mut manifest = model("package-assets");
    manifest.model_file = "graphs/model.onnx".into();
    let package = temp.path().join("model.aimod");
    let entries = files.map(|(relative, _)| (context.join(relative), relative));
    write_test_package(&package, &manifest, &entries);
    let loader = PackageLoader::load(&package).unwrap();
    let model_path = loader.get_model_path();
    let extracted = loader.extracted_path.clone();
    let pool = Arc::new(FakePool::default());
    let instance = NativePackInstance::initialize_with_host(
        pack(),
        &loader.manifest,
        pool.host(7, 2, 2048),
        0,
        7,
        2,
        &serde_json::Map::new(),
    )
    .unwrap();
    drop(loader);
    assert!(!extracted.exists());
    std::fs::remove_dir_all(&context).unwrap();
    std::fs::remove_file(&package).unwrap();

    let mut engine = NativePackedEngine::new(instance);
    // The loaded cdylib reads the model and root/nested assets from the exact
    // path passed through the production native ABI, using only the cache.
    for _ in 0..2 {
        engine.load(&model_path).await.unwrap();
        assert_eq!(engine.infer(&request()).unwrap().data, vec![42]);
        engine.unload();
        assert_eq!(pool.bytes((7, 2)), 0);
    }
}

#[test]
fn a_packs_settings_cross_the_loaded_native_boundary_as_they_are() {
    let pool = Arc::new(FakePool::default());
    let options = serde_json::json!({
        "vendor_config": { "strategy": "paged", "shape": [2, 4], "enabled": true },
        "extension": null,
    });
    let engine =
        engine_with_options(&pool, (7, 2), "normal", options.as_object().unwrap()).unwrap();
    let received: serde_json::Value = engine
        .instance
        .call_json_report(engine.instance.pack.api.model_info.unwrap())
        .unwrap();
    // The engine adds nothing of its own: a pack refuses a setting it does
    // not declare.
    assert_eq!(received["options"], options);
}

#[tokio::test]
async fn loaded_adapter_exercises_reporting_batching_streaming_and_reload() {
    let pool = Arc::new(FakePool::default());
    let mut engine = engine(&pool, (7, 2), "normal").unwrap();
    let descriptor = describe_backend(&engine.instance.pack.api).unwrap();
    assert_eq!(descriptor["backend"], "fake-native");
    assert!(engine.infer(&request()).is_err());
    assert_eq!(
        engine
            .planned_memory(Path::new("fake.onnx"))
            .unwrap()
            .allocations[0]
            .bytes,
        256
    );
    assert_eq!(
        engine.planned_request_memory(&request()).allocations[0].bytes,
        64
    );
    assert!(engine.health_check().is_err());
    engine.load(Path::new("fake.onnx")).await.unwrap();
    assert!(engine.load(Path::new("fake.onnx")).await.is_err());
    engine.health_check().unwrap();
    assert_eq!(
        engine.model_info().unwrap().framework.as_deref(),
        Some("fake")
    );
    assert_eq!(engine.max_batch(), 4);
    assert!(!engine.self_batches());
    assert_eq!(
        engine.batching_policy().mode,
        BatchingMode::RequestCoalescing
    );
    assert_eq!(engine.infer(&request()).unwrap().data, [42]);
    let batch = engine.infer_batch(&[request(), request()]).unwrap();
    assert_eq!(batch.len(), 2);
    assert!(batch.iter().all(|output| output.data == [42]));
    let chunks: Vec<_> = engine.infer_stream(&request()).collect().await;
    assert_eq!(chunks.len(), 2);
    assert!(chunks.into_iter().all(|chunk| chunk.unwrap().data == [42]));
    let report = engine.actual_memory();
    assert_eq!(
        report.bytes_for_domain(&MemoryDomain::Cuda { device_id: 0 }),
        512
    );
    assert!(report
        .allocations
        .iter()
        .all(|row| row.source == MemoryAllocationSource::RuntimeManaged));
    assert!(report
        .allocations
        .iter()
        .any(|row| row.allocation_id.contains("scope-4-")
            && row.allocation_id.contains("requests-[")));
    let metrics = engine.metrics();
    assert_eq!(metrics.throughput, 3.0);
    assert_eq!(metrics.batch_size, 2);
    assert_eq!(metrics.memory_usage, 512);
    engine.instance.unload().unwrap();
    assert_eq!(pool.bytes((7, 2)), 0);
    assert!(engine.actual_memory().allocations.is_empty());
    assert!(engine.infer(&request()).is_err());
    engine.load(Path::new("fake.onnx")).await.unwrap();
    assert_eq!(engine.infer(&request()).unwrap().data, [42]);
    drop(engine);
    assert_eq!(pool.bytes((7, 2)), 0);
}

#[tokio::test]
async fn live_host_memory_reaches_metrics_without_double_counting_governed_allocations() {
    let pool = Arc::new(FakePool::default());
    for (mode, model_device_bytes) in [("host-memory", 0), ("mixed-memory", 256)] {
        let mut engine = engine(&pool, (7, 2), mode).unwrap();
        assert_eq!(engine.metrics().memory_usage, 0);
        for _ in 0..2 {
            engine.load(Path::new("fake.onnx")).await.unwrap();
            let raw_metrics: EngineMetrics = engine
                .instance
                .call_json_report(engine.instance.pack.api.metrics.unwrap())
                .unwrap();
            assert_eq!(raw_metrics.memory_usage, 0);
            assert_eq!(pool.bytes((7, 2)), model_device_bytes);
            assert_eq!(
                engine.actual_memory().bytes_for_domain(&MemoryDomain::Host),
                1536
            );
            assert_eq!(engine.metrics().memory_usage, 1536 + model_device_bytes);
            assert_eq!(engine.infer(&request()).unwrap().data, [42]);
            assert_eq!(pool.bytes((7, 2)), model_device_bytes + 64);
            assert_eq!(
                engine.metrics().memory_usage,
                1536 + model_device_bytes + 64
            );
            engine.instance.unload().unwrap();
            assert_eq!(pool.bytes((7, 2)), 0);
            assert_eq!(engine.metrics().memory_usage, 0);
        }
    }
}

#[tokio::test]
async fn shared_pool_isolates_models_and_replicas_through_unload_and_bad_ownership() {
    let pool = Arc::new(FakePool::default());
    let mut first = engine(&pool, (7, 2), "invalid-scope").unwrap();
    let mut replica = engine(&pool, (7, 3), "normal").unwrap();
    let mut other = engine(&pool, (8, 2), "normal").unwrap();
    for engine in [&mut first, &mut replica, &mut other] {
        engine.load(Path::new("fake.onnx")).await.unwrap();
    }
    assert_eq!(first.infer(&request()).unwrap().data, [42]);
    assert_eq!(replica.infer(&request()).unwrap().data, [42]);
    assert_eq!(other.infer(&request()).unwrap().data, [42]);
    first.instance.unload().unwrap();
    assert_eq!(pool.bytes((7, 2)), 0);
    assert_eq!(pool.bytes((7, 3)), 320);
    assert_eq!(pool.bytes((8, 2)), 320);
    drop(replica);
    drop(other);
    assert_eq!(pool.bytes((7, 3)), 0);
    assert_eq!(pool.bytes((8, 2)), 0);
}

#[tokio::test]
async fn failure_paths_reclaim_only_after_the_adapter_releases_ownership() {
    let pool = Arc::new(FakePool::default());
    for mode in ["fail-initialize", "fail-initialize-null"] {
        assert!(engine(&pool, (7, 2), mode).is_err());
        assert_eq!(pool.bytes((7, 2)), 0, "{mode}");
    }
    for mode in ["fail-load", "fail-load-cleanup"] {
        let mut engine = engine(&pool, (7, 2), mode).unwrap();
        assert!(engine.load(Path::new("fake.onnx")).await.is_err());
        assert!(engine.infer(&request()).is_err());
        assert_eq!(
            pool.bytes((7, 2)),
            if mode == "fail-load" { 0 } else { 256 }
        );
        drop(engine);
        assert_eq!(pool.bytes((7, 2)), 0, "{mode}");
    }
    for mode in ["fail-infer", "leak-unload", "fail-unload"] {
        let mut engine = engine(&pool, (7, 2), mode).unwrap();
        engine.load(Path::new("fake.onnx")).await.unwrap();
        assert_eq!(engine.infer(&request()).is_err(), mode == "fail-infer");
        assert_eq!(pool.bytes((7, 2)), 320);
        if mode == "fail-unload" {
            assert!(engine.instance.unload().is_err());
            assert_eq!(pool.bytes((7, 2)), 320);
            assert!(engine.infer(&request()).is_err());
            assert!(engine.load(Path::new("fake.onnx")).await.is_err());
        }
        engine.instance.unload().unwrap();
        assert_eq!(pool.bytes((7, 2)), 0, "{mode}");
    }
}

#[tokio::test]
async fn synchronization_failure_blocks_reload_and_preserves_memory_reporting() {
    let pool = Arc::new(FakePool::default());
    let mut engine = engine(&pool, (7, 2), "leak-unload").unwrap();
    engine.load(Path::new("fake.onnx")).await.unwrap();
    pool.fail_sync(true);
    assert!(engine.instance.unload().is_err());
    assert_eq!(engine.actual_memory().allocations[0].bytes, 256);
    assert_eq!(engine.metrics().memory_usage, 256);
    assert!(engine.health_check().is_err());
    assert!(engine.load(Path::new("fake.onnx")).await.is_err());
    pool.fail_sync(false);
    engine.instance.unload().unwrap();
    engine.load(Path::new("fake.onnx")).await.unwrap();
    drop(engine);
    assert_eq!(pool.bytes((7, 2)), 0);
}

fn elastic_engine(fixture: &ElasticFixture, mode: &str) -> NativePackedEngine {
    let options = serde_json::Map::new();
    NativePackInstance::initialize_with_host(
        pack(),
        &model(mode),
        fixture.host(),
        0,
        7,
        2,
        &options,
    )
    .map(NativePackedEngine::new)
    .unwrap()
}

/// Take a whole pool of the replica, so that its backend gets nothing more.
fn exhaust(
    fixture: &ElasticFixture,
    class: RuntimeMemoryClass,
) -> kapsl_engine_core::runtime::memory::ElasticAllocation {
    fixture
        .memory
        .allocate(class, ELASTIC_POOL_BYTES, 64)
        .unwrap()
}

#[tokio::test]
async fn a_run_without_elastic_memory_is_refused_and_the_next_one_works() {
    let fixture = ElasticFixture::new();
    let mut engine = elastic_engine(&fixture, "normal");
    engine.load(Path::new("fake.onnx")).await.unwrap();
    assert!(engine.actual_memory().allocations.is_empty());
    assert_eq!(engine.metrics().memory_usage, ELASTIC_POOL_BYTES);

    let taken = exhaust(&fixture, RuntimeMemoryClass::TransientWorkspace);
    let refused = |error: EngineError| {
        assert!(
            matches!(error, EngineError::ResourceExhausted { .. }),
            "{error}"
        );
    };
    refused(engine.infer(&request()).unwrap_err());
    refused(engine.infer_batch(&[request(), request()]).unwrap_err());
    let mut chunks: Vec<_> = engine.infer_stream(&request()).collect().await;
    refused(chunks.pop().unwrap().unwrap_err());
    // The backend did not lose its model over it.
    engine.health_check().unwrap();

    taken.free().unwrap();
    assert_eq!(engine.infer(&request()).unwrap().data, [42]);
    assert_eq!(engine.metrics().memory_usage, 2 * ELASTIC_POOL_BYTES);

    engine.instance.unload().unwrap();
    assert!(!fixture.memory.is_open());
    assert_eq!(engine.metrics().memory_usage, 0);
    // A reload opens new pools.
    engine.load(Path::new("fake.onnx")).await.unwrap();
    assert_eq!(engine.infer(&request()).unwrap().data, [42]);
    drop(engine);
    assert!(!fixture.memory.is_open());
}

#[tokio::test]
async fn a_failure_with_elastic_memory_left_is_not_called_a_lack_of_memory() {
    let fixture = ElasticFixture::new();
    let mut engine = elastic_engine(&fixture, "fail-infer");
    engine.load(Path::new("fake.onnx")).await.unwrap();
    let error = engine.infer(&request()).unwrap_err();
    assert!(matches!(error, EngineError::Backend { .. }), "{error}");
}

#[tokio::test]
async fn a_load_without_elastic_memory_is_refused_and_can_be_tried_again() {
    let fixture = ElasticFixture::new();
    let mut engine = elastic_engine(&fixture, "normal");
    let taken = exhaust(&fixture, RuntimeMemoryClass::PersistentWeights);
    let error = engine.load(Path::new("fake.onnx")).await.unwrap_err();
    assert!(
        matches!(error, EngineError::ResourceExhausted { .. }),
        "{error}"
    );
    // The failed load has unmapped the pools, and `taken` with them.
    drop(taken);
    assert!(!fixture.memory.is_open());
    engine.load(Path::new("fake.onnx")).await.unwrap();
    assert_eq!(engine.infer(&request()).unwrap().data, [42]);
}

#[tokio::test]
async fn an_unload_that_cannot_unmap_elastic_memory_blocks_a_reload_until_it_can() {
    let fixture = ElasticFixture::new();
    let mut engine = elastic_engine(&fixture, "normal");
    engine.load(Path::new("fake.onnx")).await.unwrap();
    fixture.backing.fail_release(true);
    assert!(engine.instance.unload().is_err());
    assert_eq!(engine.metrics().memory_usage, ELASTIC_POOL_BYTES);
    assert!(engine.infer(&request()).is_err());
    assert!(engine.load(Path::new("fake.onnx")).await.is_err());

    fixture.backing.fail_release(false);
    engine.instance.unload().unwrap();
    assert_eq!(engine.metrics().memory_usage, 0);
    engine.load(Path::new("fake.onnx")).await.unwrap();
    assert_eq!(engine.infer(&request()).unwrap().data, [42]);
}

#[tokio::test]
async fn initialization_allocations_remain_owned_through_load_and_unload() {
    let pool = Arc::new(FakePool::default());
    let mut engine = engine(&pool, (7, 2), "initialize-allocates").unwrap();
    assert_eq!(pool.bytes((7, 2)), 256);
    engine.load(Path::new("fake.onnx")).await.unwrap();
    assert_eq!(pool.bytes((7, 2)), 512);
    engine.instance.unload().unwrap();
    assert_eq!(pool.bytes((7, 2)), 0);
}

#[tokio::test]
async fn stream_chunks_cannot_cross_request_ownership() {
    let pool = Arc::new(FakePool::default());
    let mut engine = engine(&pool, (7, 2), "stream-wrong-owner").unwrap();
    engine.load(Path::new("fake.onnx")).await.unwrap();
    let chunks: Vec<_> = engine.infer_stream(&request()).collect().await;
    assert_eq!(chunks.len(), 1);
    assert!(chunks
        .into_iter()
        .next()
        .unwrap()
        .unwrap_err()
        .to_string()
        .contains("different request"));
    engine.instance.unload().unwrap();
    assert_eq!(pool.bytes((7, 2)), 0);
}

#[tokio::test]
async fn cancellation_covers_single_batch_and_concurrent_dispatch_ownership() {
    let pool = Arc::new(FakePool::default());
    let mut engine = engine(&pool, (7, 2), "wait-cancel").unwrap();
    engine.load(Path::new("fake.onnx")).await.unwrap();
    let mut first = request();
    let mut second = request();
    let first_token = CancellationToken::new();
    let second_token = CancellationToken::new();
    first.cancellation = Some(first_token.clone());
    second.cancellation = Some(second_token.clone());
    let instance = Arc::clone(&engine.instance);
    let single = tokio::task::spawn_blocking(move || instance.infer(&first));
    let instance = Arc::clone(&engine.instance);
    let batch = tokio::task::spawn_blocking(move || instance.infer_batch(&[second, request()]));
    wait_started(&engine.instance, 2).await;
    assert_eq!(pool.bytes((7, 2)), 448);
    first_token.cancel();
    assert!(matches!(
        single.await.unwrap().unwrap_err(),
        EngineError::Cancelled { .. }
    ));
    second_token.cancel();
    assert!(matches!(
        batch.await.unwrap().unwrap_err(),
        EngineError::Cancelled { .. }
    ));
    assert_eq!(probe(&engine.instance, 1), 2);
    assert_eq!(
        pool.bytes((7, 2)),
        448,
        "request completion must not free retained arenas"
    );
    engine.instance.unload().unwrap();
    assert_eq!(pool.bytes((7, 2)), 0);
}

/// The scheduler asks for metrics and for a request's memory before it hands
/// each request over. If those waited for the requests that run, a pack
/// would serve one group of requests after another, not side by side.
#[tokio::test]
async fn reports_answer_while_a_request_runs() {
    let pool = Arc::new(FakePool::default());
    let mut engine = engine(&pool, (7, 2), "wait-cancel").unwrap();
    engine.load(Path::new("fake.onnx")).await.unwrap();
    let mut running = request();
    let token = CancellationToken::new();
    running.cancellation = Some(token.clone());
    let instance = Arc::clone(&engine.instance);
    let inference = tokio::task::spawn_blocking(move || instance.infer(&running));
    wait_started(&engine.instance, 1).await;

    let engine = Arc::new(engine);
    let reporting = Arc::clone(&engine);
    let mut reports = tokio::task::spawn_blocking(move || {
        (
            reporting.metrics(),
            reporting.actual_memory(),
            reporting.batching_policy(),
            reporting.planned_request_memory(&request()),
        )
    });
    let answered = tokio::time::timeout(std::time::Duration::from_secs(2), &mut reports).await;
    // End the request before judging, so a failure leaves nothing running.
    token.cancel();
    assert!(matches!(
        inference.await.unwrap().unwrap_err(),
        EngineError::Cancelled { .. }
    ));
    let (metrics, _memory, policy, planned) = answered
        .expect("a report waited for the running request to end")
        .unwrap();
    assert!(metrics.memory_usage > 0);
    assert_eq!(policy.max_requests, 4);
    assert_eq!(planned.allocations[0].bytes, 64);
    engine.instance.unload().unwrap();
    assert_eq!(pool.bytes((7, 2)), 0);
}

/// A pack without concurrent inference cannot answer while a request runs.
/// The reports the runtime reads while it serves answer anyway: the batching
/// policy and the description from the load, the metrics and the memory from
/// the last time the pack was free (engine #571).
#[tokio::test]
async fn reports_of_an_exclusive_pack_answer_while_a_request_runs() {
    let pool = Arc::new(FakePool::default());
    let mut engine = engine_of(
        exclusive_pack(),
        &pool,
        (7, 3),
        "wait-cancel",
        &serde_json::Map::new(),
    )
    .unwrap();
    engine.load(Path::new("fake.onnx")).await.unwrap();
    let mut running = request();
    let token = CancellationToken::new();
    running.cancellation = Some(token.clone());
    let instance = Arc::clone(&engine.instance);
    let inference = tokio::task::spawn_blocking(move || instance.infer(&running));
    wait_started(&engine.instance, 1).await;

    let engine = Arc::new(engine);
    let reporting = Arc::clone(&engine);
    let mut reports = tokio::task::spawn_blocking(move || {
        (
            reporting.metrics(),
            reporting.actual_memory(),
            reporting.batching_policy(),
            reporting.max_batch(),
            reporting.model_info(),
        )
    });
    let answered = tokio::time::timeout(std::time::Duration::from_secs(2), &mut reports).await;
    token.cancel();
    assert!(matches!(
        inference.await.unwrap().unwrap_err(),
        EngineError::Cancelled { .. }
    ));
    let (metrics, memory, policy, max_batch, info) = answered
        .expect("a report waited for the running request to end")
        .unwrap();
    assert!(metrics.memory_usage > 0);
    assert!(!memory.allocations.is_empty());
    assert_eq!(policy.max_requests, 4);
    assert_eq!(max_batch, 4);
    assert_eq!(info.unwrap().framework.as_deref(), Some("fake"));
    engine.instance.unload().unwrap();
    assert_eq!(pool.bytes((7, 3)), 0);
}

/// A health check answers while a request runs, whether or not the pack runs
/// requests side by side. A supervisor gives it two seconds and replaces the
/// backend when that keeps failing, so one that waited for the request would
/// end a long request that is fine.
#[tokio::test]
async fn a_health_check_answers_while_a_request_runs() {
    for (replica, pack) in [(6, pack()), (7, exclusive_pack())] {
        let pool = Arc::new(FakePool::default());
        let mut engine = engine_of(
            pack,
            &pool,
            (7, replica),
            "wait-cancel",
            &serde_json::Map::new(),
        )
        .unwrap();
        engine.load(Path::new("fake.onnx")).await.unwrap();
        let mut running = request();
        let token = CancellationToken::new();
        running.cancellation = Some(token.clone());
        let instance = Arc::clone(&engine.instance);
        let inference = tokio::task::spawn_blocking(move || instance.infer(&running));
        wait_started(&engine.instance, 1).await;

        let engine = Arc::new(engine);
        let asked = Arc::clone(&engine);
        let mut health = tokio::task::spawn_blocking(move || asked.health_check());
        let answered = tokio::time::timeout(std::time::Duration::from_secs(2), &mut health).await;
        let still_running = !inference.is_finished();
        token.cancel();
        assert!(matches!(
            inference.await.unwrap().unwrap_err(),
            EngineError::Cancelled { .. }
        ));
        assert!(still_running, "the request ended before the health check");
        answered
            .expect("the health check waited for the running request to end")
            .unwrap()
            .unwrap();
        engine.instance.unload().unwrap();
        assert!(engine.health_check().is_err());
        assert_eq!(pool.bytes((7, replica)), 0);
    }
}

/// The memory one request plans to use has to be asked of the pack, which
/// answers only once the running request ends. The wait happens off the
/// runtime's worker: with one worker, a task beside it keeps running.
#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn a_report_that_waits_for_the_pack_leaves_the_runtime_running() {
    let pool = Arc::new(FakePool::default());
    let mut engine = engine_of(
        exclusive_pack(),
        &pool,
        (7, 4),
        "wait-cancel",
        &serde_json::Map::new(),
    )
    .unwrap();
    engine.load(Path::new("fake.onnx")).await.unwrap();
    let engine = Arc::new(engine);
    let mut running = request();
    let token = CancellationToken::new();
    running.cancellation = Some(token.clone());
    let instance = Arc::clone(&engine.instance);
    let inference = tokio::task::spawn_blocking(move || instance.infer(&running));
    wait_started(&engine.instance, 1).await;

    // On the runtime's one worker: waits until the request ends.
    let planning = Arc::clone(&engine);
    let planned = tokio::spawn(async move { planning.planned_request_memory(&request()) });
    // The test's own thread is not a worker of the runtime, and only a
    // worker drives its timers: wait here without them, so a stalled worker
    // fails the test instead of hanging it.
    std::thread::sleep(std::time::Duration::from_millis(50));
    let ticks = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let counting = Arc::clone(&ticks);
    let ticker = tokio::spawn(async move {
        loop {
            counting.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    });
    std::thread::sleep(std::time::Duration::from_millis(300));
    let counted = ticks.load(std::sync::atomic::Ordering::Relaxed);
    assert!(!planned.is_finished(), "the plan did not wait for the pack");
    token.cancel();
    assert!(matches!(
        inference.await.unwrap().unwrap_err(),
        EngineError::Cancelled { .. }
    ));
    let planned = tokio::time::timeout(std::time::Duration::from_secs(3), planned)
        .await
        .expect("the plan never answered")
        .unwrap();
    ticker.abort();
    assert!(
        counted >= 10,
        "the runtime ran {counted} ticks while a report waited for the pack"
    );
    assert_eq!(planned.allocations[0].bytes, 64);
    engine.instance.unload().unwrap();
    assert_eq!(pool.bytes((7, 4)), 0);
}

/// A stop unloads the pack on a worker of the runtime while requests still
/// run. The wait for them happens off the worker, like a report's: with one
/// worker, a task beside it keeps running (engine #586).
#[tokio::test(flavor = "multi_thread", worker_threads = 1)]
async fn an_unload_that_waits_for_the_pack_leaves_the_runtime_running() {
    let pool = Arc::new(FakePool::default());
    let mut engine = engine(&pool, (7, 5), "wait-cancel").unwrap();
    engine.load(Path::new("fake.onnx")).await.unwrap();
    let engine = Arc::new(engine);
    let mut running = request();
    let token = CancellationToken::new();
    running.cancellation = Some(token.clone());
    let instance = Arc::clone(&engine.instance);
    let inference = tokio::task::spawn_blocking(move || instance.infer(&running));
    wait_started(&engine.instance, 1).await;

    // On the runtime's one worker: waits until the request ends.
    let unloading = Arc::clone(&engine.instance);
    let unloaded = tokio::spawn(async move { unloading.unload() });
    // The test's own thread is not a worker of the runtime, and only a
    // worker drives its timers: wait here without them, so a stalled worker
    // fails the test instead of hanging it.
    std::thread::sleep(std::time::Duration::from_millis(50));
    let ticks = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let counting = Arc::clone(&ticks);
    let ticker = tokio::spawn(async move {
        loop {
            counting.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    });
    std::thread::sleep(std::time::Duration::from_millis(300));
    let counted = ticks.load(std::sync::atomic::Ordering::Relaxed);
    assert!(
        !unloaded.is_finished(),
        "the unload did not wait for the pack"
    );
    token.cancel();
    assert!(matches!(
        inference.await.unwrap().unwrap_err(),
        EngineError::Cancelled { .. }
    ));
    tokio::time::timeout(std::time::Duration::from_secs(3), unloaded)
        .await
        .expect("the unload never finished")
        .unwrap()
        .unwrap();
    ticker.abort();
    assert!(
        counted >= 10,
        "the runtime ran {counted} ticks while an unload waited for the pack"
    );
    assert_eq!(pool.bytes((7, 5)), 0);
}

#[tokio::test]
async fn dropping_a_live_stream_cancels_before_unload_reclaims_memory() {
    let pool = Arc::new(FakePool::default());
    let mut engine = engine(&pool, (7, 2), "stream-wait-cancel").unwrap();
    engine.load(Path::new("fake.onnx")).await.unwrap();
    let mut stream = engine.infer_stream(&request());
    assert_eq!(stream.next().await.unwrap().unwrap().data, [42]);
    assert_eq!(pool.bytes((7, 2)), 320);
    drop(stream);
    assert_eq!(probe(&engine.instance, 1), 1);
    engine.instance.unload().unwrap();
    assert_eq!(pool.bytes((7, 2)), 0);
}

#[test]
fn adapter_requires_full_versioned_host_table_and_every_allocator_callback() {
    let pack = pack();
    let pool = Arc::new(FakePool::default());
    let host = pool.host(7, 2, 1024);
    let valid = *unsafe { KapslBackendHostScopedAllocatorV1::from_base(host.table()) }.unwrap();
    let mut invalid = Vec::new();
    macro_rules! invalid { ($field:ident $(.$sub:ident)?, $value:expr) => {{ let mut table = valid; table.$field $(.$sub)? = $value; invalid.push(table); }}; }
    invalid!(
        base.struct_size,
        std::mem::size_of::<KapslBackendHostV1>() as u32
    );
    invalid!(base.abi_version, 99);
    invalid!(scoped_allocator_version, 99);
    invalid!(reserved, 1);
    invalid!(allocate_device_scoped, None);
    invalid!(base.allocate_device, None);
    invalid!(base.free_device, None);
    invalid!(base.synchronize_device, None);
    for table in invalid {
        let config = KapslBackendConfigV1 {
            struct_size: std::mem::size_of::<KapslBackendConfigV1>() as u32,
            device_id: 0,
            model_id: 7,
            replica_id: 2,
            require_governed_device_memory: 1,
            reserved: 0,
            profile: KapslSlice::empty(),
            manifest_json: KapslSlice::empty(),
            options_json: KapslSlice::empty(),
            host: &table.base,
        };
        let mut handle = std::ptr::null_mut();
        let mut error = KapslOwnedBuffer::empty();
        assert_eq!(
            unsafe { pack.api.initialize.unwrap()(&config, &mut handle, &mut error) },
            KAPSL_STATUS_INCOMPATIBLE_ABI
        );
        assert!(handle.is_null());
    }
}

#[test]
fn advertised_capabilities_and_required_functions_are_audited_against_loaded_table() {
    let pack = pack();
    macro_rules! missing { ($($field:ident),+ $(,)?) => { $(
        let mut api = pack.api;
        api.$field = None;
        assert!(validate_native_backend_api(&pack.manifest, &api).is_err(), "accepted missing {}", stringify!($field));
    )+ }; }
    missing!(
        describe,
        initialize,
        planned_memory,
        load_model,
        planned_request_memory,
        infer,
        actual_memory,
        metrics,
        model_info,
        batching_policy,
        health_check,
        unload,
        shutdown,
        release_result,
        free_buffer,
        infer_batch,
        release_batch_result,
        infer_stream,
        cancel
    );
    let mut api = pack.api;
    api.capabilities |= KAPSL_BACKEND_CAP_KV_PARTICIPANT;
    let mut manifest = pack.manifest.clone();
    manifest.capabilities = pack_capabilities_from_abi(api.capabilities);
    assert!(validate_native_backend_api(&manifest, &api).is_err());
    for field in [
        "backend",
        "profiles",
        "schema_version",
        "backend_abi",
        "wire_format",
        "execution_mode",
        "formats",
        "tasks",
        "governed_device_memory",
    ] {
        let mut descriptor = describe_backend(&pack.api).unwrap();
        descriptor[field] = serde_json::Value::Null;
        assert!(
            validate_native_backend_descriptor(&pack.manifest, &pack.api, &descriptor).is_err(),
            "accepted descriptor mismatch: {field}"
        );
    }
}
