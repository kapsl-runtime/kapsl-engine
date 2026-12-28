//! The host against a real adapter process: the example
//! `managed_test_adapter`, installed as a pack in a temporary directory.

use super::super::elastic_memory::ElasticPolicy;
use super::super::launcher::{LaunchedAdapter, RunningAdapter};
use super::*;
use futures::StreamExt;
use kapsl_core::Manifest;
use kapsl_engine_api::{
    BatchingMode, BinaryTensorPacket, CancellationToken, EngineError, InferenceRequest,
    KvBackendCapabilities, MemoryDomain, OpenAiWireEndpoint, OpenAiWireFormat, OpenAiWireRequest,
    RequestMemoryAdmission, RequestMetadata, TensorDtype,
};
use kapsl_engine_core::runtime::memory::{KvLiveResize, KvServing, LiveResize};
use kapsl_engine_core::runtime::model::{InstalledPack, PackSettings, SettingOverride};
use kapsl_engine_core::runtime::resources::{LifecycleStage, Placement, RunningBackend};
use kapsl_hal::device::DeviceInfo;
use kapsl_kv_abi::KvCoordinator as _;
use kapsl_managed_abi::{Capabilities, Descriptor, Method};
use kapsl_monitor::metrics::KapslMetrics;
use kapsl_pack_manifest::PackManifest;
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::io;
use std::process::ExitStatus;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

#[cfg(target_os = "linux")]
mod containers;
mod elastic;
mod runner;
mod runtime;

const MODEL: u32 = 7;
const REPLICA: u32 = 2;

/// Tear down every replica of the model through its lifecycle, as the
/// runtime does when it stops the model. Returns how many were torn down.
fn tear_down_model(host: &ManagedPackHost, model_id: u32) -> Result<usize, String> {
    let mut torn_down = 0;
    for lifecycle in host.replica_lifecycles(model_id) {
        match lifecycle.tear_down() {
            TearDown::Proven => torn_down += 1,
            TearDown::Unproven(reason) => return Err(reason),
        }
    }
    Ok(torn_down)
}

/// The example Cargo builds next to the tests.
fn adapter_binary() -> PathBuf {
    let tests = std::env::current_exe().unwrap();
    let binary = tests
        .parent()
        .and_then(Path::parent)
        .unwrap()
        .join("examples")
        .join(format!(
            "managed_test_adapter{}",
            std::env::consts::EXE_SUFFIX
        ));
    assert!(
        binary.is_file(),
        "Cargo builds the example {} with this crate's tests unless they run with `--lib`",
        binary.display()
    );
    binary
}

fn signed_manifest() -> PackManifest {
    let entrypoint = format!("bin/adapter{}", std::env::consts::EXE_SUFFIX);
    let digest = "0".repeat(64);
    PackManifest::from_value(json!({
        "schema_version": 1,
        "backend": "fake-managed",
        "aliases": ["fake"],
        "profile": "cpu",
        "pack_version": "1.0.0",
        "runtime_abi": 1,
        "adapter_abi": "kapsl-managed-v1",
        "compatible_kapsl": "*",
        "platform": std::env::consts::OS,
        "architecture": std::env::consts::ARCH,
        "accelerator_profile": "cpu",
        "accelerator_requirements": { "kind": "cpu" },
        "execution_mode": "managed",
        "formats": ["onnx"],
        "tasks": ["forward"],
        "capabilities": {
            "batching": true,
            "streaming": true,
            "cancellation": true,
            "memory_reporting": true,
            "governed_device_allocator": false,
            "scoped_device_allocator": false,
            "kv_participation": false,
            "concurrent_inference": true,
            "openai_wire": true
        },
        "memory_behavior": {
            "planned_reporting": true,
            "live_reporting": true,
            "request_reporting": true,
            "synchronize_before_free": false
        },
        "limits": { "tensor_parallel": 2 },
        "entrypoint": entrypoint,
        "installed_bytes": 1,
        "files": { (entrypoint.as_str()): digest, "LICENSE": digest },
        "licenses": [{ "name": "Apache-2.0", "path": "LICENSE" }]
    }))
    .unwrap()
}

/// The manifest of the model package the fixture loads.
fn package() -> Manifest {
    serde_json::from_value(json!({
        "project_name": "demo", "framework": "onnx", "version": "1.0",
        "created_at": "2026-09-10", "model_file": "model.onnx"
    }))
    .unwrap()
}

/// What an adapter that keeps the manifest's promises says about itself.
fn descriptor_of(manifest: &PackManifest) -> Descriptor {
    let capabilities = Capabilities {
        batching: manifest.capabilities.batching,
        streaming: manifest.capabilities.streaming,
        cancellation: manifest.capabilities.cancellation,
        memory_reporting: manifest.capabilities.memory_reporting,
        concurrent_inference: manifest.capabilities.concurrent_inference,
        openai_wire: manifest.capabilities.openai_wire,
        kv_participation: manifest.capabilities.kv_participation,
        elastic_memory: false,
    };
    let mut methods = vec![
        Method::Describe,
        Method::Initialize,
        Method::PlannedMemory,
        Method::Load,
        Method::PlannedRequestMemory,
        Method::Infer,
        Method::ActualMemory,
        Method::Metrics,
        Method::ModelInfo,
        Method::BatchingPolicy,
        Method::Health,
        Method::Unload,
        Method::Shutdown,
    ];
    for (declared, method) in [
        (capabilities.batching, Method::InferBatch),
        (capabilities.streaming, Method::InferStream),
        (capabilities.cancellation, Method::Cancel),
        (capabilities.kv_participation, Method::KvCapabilities),
        (capabilities.kv_participation, Method::KvTopology),
    ] {
        if declared {
            methods.push(method);
        }
    }
    Descriptor {
        schema_version: 1,
        protocol_version: 1,
        execution_mode: "managed".to_string(),
        backend: manifest.backend.clone(),
        profile: manifest.profile.clone(),
        pack_version: manifest.pack_version.clone(),
        formats: manifest.formats.clone(),
        model_types: manifest.model_types.clone(),
        tasks: manifest.tasks.clone(),
        capabilities,
        methods: methods.into_iter().collect(),
    }
}

/// An installed pack, the host that runs it and a runtime to run it for.
struct Fixture {
    directory: tempfile::TempDir,
    pack: InstalledPack,
    host: Arc<ManagedPackHost>,
    resources: Arc<RuntimeResources>,
    metrics: KapslMetrics,
    model_path: PathBuf,
    /// The engine's KV settings of the packages the fixture loads.
    kv_serving: std::sync::Mutex<KvServing>,
}

impl Fixture {
    fn new() -> Self {
        Self::with(|_| {}, |_| {})
    }

    /// A pack whose signed manifest and whose adapter's description are the
    /// defaults with these changes. The description follows the manifest
    /// unless `describe` makes it differ.
    fn with(sign: impl FnOnce(&mut PackManifest), describe: impl FnOnce(&mut Descriptor)) -> Self {
        Self::build(sign, describe, Supervision::default(), false, |_| None)
    }

    /// The default pack on a host that supervises its adapters like this.
    fn supervised(supervision: Supervision) -> Self {
        Self::build(|_| {}, |_| {}, supervision, false, |_| None)
    }

    /// A host that is connected to a KV control plane, with a pack that
    /// takes part in the engine's KV memory or one that does not.
    fn with_kv(kv_participation: bool, supervision: Supervision) -> Self {
        Self::build(
            |manifest| manifest.capabilities.kv_participation = kv_participation,
            |_| {},
            supervision,
            true,
            |_| None,
        )
    }

    /// A pack with elastic memory on a host that knows it as one and
    /// resizes its memory as `elastic_memory` says.
    fn elastic(elastic_memory: fn(&PackManifest) -> Option<ElasticPolicy>) -> Self {
        Self::build(
            |_| {},
            |descriptor| {
                descriptor.capabilities.elastic_memory = true;
                descriptor.methods.insert(Method::MemoryDemand);
                descriptor.methods.insert(Method::ResizeMemory);
            },
            quick(),
            false,
            elastic_memory,
        )
    }

    fn build(
        sign: impl FnOnce(&mut PackManifest),
        describe: impl FnOnce(&mut Descriptor),
        supervision: Supervision,
        kv: bool,
        elastic_memory: fn(&PackManifest) -> Option<ElasticPolicy>,
    ) -> Self {
        let mut manifest = signed_manifest();
        sign(&mut manifest);
        let mut descriptor = descriptor_of(&manifest);
        describe(&mut descriptor);

        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().join("pack");
        let entrypoint = root.join(&manifest.entrypoint);
        std::fs::create_dir_all(entrypoint.parent().unwrap()).unwrap();
        // The adapter finds its description next to the path it is started
        // by, so a link is enough where the system has them.
        #[cfg(unix)]
        std::os::unix::fs::symlink(adapter_binary(), &entrypoint).unwrap();
        #[cfg(not(unix))]
        std::fs::copy(adapter_binary(), &entrypoint).unwrap();
        std::fs::write(
            entrypoint.with_file_name("descriptor.json"),
            serde_json::to_vec(&descriptor).unwrap(),
        )
        .unwrap();

        let host = ManagedPackHost::build(
            Some(&directory.path().join("state")),
            &[],
            kv.then_some((None, 30_000)),
            supervision,
            elastic_memory,
        )
        .unwrap()
        .host;
        let resources = RuntimeResources::new(&DeviceInfo {
            cpu_cores: 1,
            total_memory: 64 * 1024 * 1024,
            os_type: "test".to_string(),
            os_release: "test".to_string(),
            has_cuda: false,
            has_metal: false,
            has_rocm: false,
            has_directml: false,
            devices: Vec::new(),
        })
        .unwrap();
        Self {
            directory,
            pack: InstalledPack { manifest, root },
            host,
            resources,
            metrics: KapslMetrics::new(&Arc::new(prometheus::Registry::new())),
            model_path: PathBuf::from("model.onnx"),
            kv_serving: std::sync::Mutex::default(),
        }
    }

    fn create(&self, settings: Value) -> Result<Box<dyn Engine>, String> {
        self.create_replica(MODEL, REPLICA, settings, 1)
    }

    fn create_replica(
        &self,
        model_id: u32,
        replica_id: u32,
        settings: Value,
        tensor_parallel_size: usize,
    ) -> Result<Box<dyn Engine>, String> {
        let package = package();
        let overrides = settings
            .as_object()
            .unwrap()
            .iter()
            .map(|(key, value)| SettingOverride {
                key: key.clone(),
                value: value.clone(),
            })
            .collect::<Vec<_>>();
        let settings = PackSettings::for_pack(&package, &self.pack.manifest, &overrides).unwrap();
        Arc::clone(&self.host).spin_up(
            &self.resources,
            PackReplicaRequest {
                pack: &self.pack,
                settings: &settings,
                kv: *self.kv_serving.lock().unwrap(),
                manifest: &package,
                model_path: &self.model_path,
                model_id,
                replica_id,
                device_ids: &[],
                tensor_parallel_size,
                target_concurrency: 1,
                metrics: &self.metrics,
            },
        )
    }

    /// A loaded engine on the pack.
    async fn serving(&self, settings: Value) -> Box<dyn Engine> {
        let mut engine = self.create(settings).unwrap();
        engine.planned_memory(Path::new("model.onnx")).unwrap();
        engine.load(Path::new("model.onnx")).await.unwrap();
        engine
    }

    /// The directory the host runs its adapters in.
    fn runtime_root(&self) -> PathBuf {
        self.directory
            .path()
            .join("state")
            .join("managed-packs")
            .join(std::process::id().to_string())
    }

    /// The labels of a series of the fixture's replica, then `more`.
    fn replica_labels(&self, more: &[&str]) -> Vec<String> {
        let mut labels = vec![
            self.pack.manifest.backend.clone(),
            "demo".to_string(),
            REPLICA.to_string(),
        ];
        labels.extend(more.iter().map(|label| (*label).to_string()));
        labels
    }

    /// How many requests the replica relayed to its adapter like this.
    fn relayed(&self, mode: &str, stream: &str) -> u64 {
        let labels = self.replica_labels(&[mode, stream]);
        let labels: Vec<&str> = labels.iter().map(String::as_str).collect();
        self.metrics
            .managed_backend
            .bridge_requests_total
            .with_label_values(&labels)
            .get()
    }

    /// How many of them the replica cancelled because their callers
    /// stopped waiting.
    fn cancelled(&self, mode: &str) -> u64 {
        let labels = self.replica_labels(&[mode]);
        let labels: Vec<&str> = labels.iter().map(String::as_str).collect();
        self.metrics
            .managed_backend
            .bridge_cancellations_total
            .with_label_values(&labels)
            .get()
    }

    /// The replica's adapter of the moment, counted from 0. `None` when
    /// the replica has no such series.
    fn restart_generation(&self) -> Option<i64> {
        use prometheus::core::Collector as _;
        use prometheus::Encoder as _;
        let families = self.metrics.managed_backend.restart_generation.collect();
        let mut text = Vec::new();
        for family in &families {
            // The encoder refuses a family without series: one whose series
            // were all removed has nothing to show.
            let _ = prometheus::TextEncoder::new().encode(std::slice::from_ref(family), &mut text);
        }
        let replica = format!("replica=\"{REPLICA}\"");
        String::from_utf8(text)
            .unwrap()
            .lines()
            .find(|line| !line.starts_with('#') && line.contains(&replica))
            .map(|line| line.rsplit(' ').next().unwrap().parse().unwrap())
    }

    fn adapter_log(&self) -> String {
        std::fs::read_to_string(
            self.runtime_root()
                .join(format!("model-{MODEL}-replica-{REPLICA}/adapter.log")),
        )
        .unwrap()
    }
}

/// What the adapter of a loaded replica was initialized with, and which
/// start of the adapter it is.
fn received_by(engine: &dyn Engine) -> Value {
    let info = engine.model_info().unwrap();
    serde_json::from_str(info.model_version.as_deref().unwrap()).unwrap()
}

/// The engine's KV coordinator, over a machine without devices.
fn kv_coordinator() -> Arc<ExternalKvCoordinator> {
    use kapsl_hal::device::{Device, DeviceBackend};
    let info = DeviceInfo {
        cpu_cores: 1,
        total_memory: 1024 * 1024,
        os_type: "test".to_string(),
        os_release: "test".to_string(),
        has_cuda: false,
        has_metal: false,
        has_rocm: false,
        has_directml: false,
        devices: vec![Device {
            id: 0,
            name: "test-cpu".to_string(),
            backend: DeviceBackend::Cpu,
            memory_mb: 0,
            compute_units: 1,
            pci_bus_id: None,
            partition_id: None,
            driver_version: None,
            cuda_version: None,
            compute_capability: None,
            utilization_gpu_pct: None,
            temperature_c: None,
            supports_fp16: false,
            supports_int8: true,
        }],
    };
    let memory = kapsl_engine_core::runtime::memory::MemoryAuthority::new(&info).unwrap();
    ExternalKvCoordinator::new(memory, Duration::from_secs(30)).unwrap()
}

/// What a backend registers for the KV pool it runs itself, under the name
/// its adapter was given with a suffix of its own.
fn kv_registration(participant_base: &str) -> kapsl_kv_abi::KvParticipantRegistration {
    kapsl_kv_abi::KvParticipantRegistration {
        participant_id: format!("{participant_base}:scheduler"),
        backend: "fake-managed".to_string(),
        model_fingerprint: "sha256:test".to_string(),
        capabilities: kapsl_kv_abi::KvBackendCapabilities::opaque_connected(),
        capacity_model: kapsl_kv_abi::KvCapacityModel {
            groups: vec![kapsl_kv_abi::KvCapacityGroup {
                group_id: "fake.kv.0".to_string(),
                pool_id: "fake.pool.0".to_string(),
                allocation_granularity_tokens: 1,
                bytes_per_allocation: 64,
                memory_domains: vec![kapsl_kv_abi::KvMemoryDomain::Host],
                max_allocations: Some(100),
            }],
        },
        adapter_profile: None,
        topology: None,
        provisioning_grant: None,
    }
}

/// What a backend sends to have room for 10 tokens of one request in the
/// pool of [`kv_registration`].
fn kv_reservation(request_id: &str) -> kapsl_kv_abi::KvReserveRequest {
    kapsl_kv_abi::KvReserveRequest {
        sequence: kapsl_kv_abi::KvSequenceKey {
            request_id: request_id.to_string(),
            sequence_id: request_id.to_string(),
        },
        groups: vec![kapsl_kv_abi::KvGroupReservation {
            group_id: "fake.kv.0".to_string(),
            token_capacity: 10,
            minimum_blocks: None,
        }],
        prefix: None,
        priority: 0,
        ttl_ms: None,
    }
}

/// What a backend sends to have 16 KiB of the machine's memory set aside
/// for its KV pool before it registers under `participant_base`.
fn kv_grant_request(participant_base: &str) -> kapsl_kv_abi::KvProvisionalGrantRequest {
    kapsl_kv_abi::KvProvisionalGrantRequest {
        participant_base: participant_base.to_string(),
        backend: "fake-managed".to_string(),
        model_fingerprint: "sha256:test".to_string(),
        geometry_digest: format!("sha256:{}", "ab".repeat(32)),
        adapter_profile: kapsl_kv_abi::KvAdapterProfile {
            adapter_id: "fake-adapter".to_string(),
            adapter_version: "1.0.0".to_string(),
            backend_version: "fake-1".to_string(),
            profile_id: "fake-direct-v1".to_string(),
        },
        capacity_pool_id: "fake.pool.0".to_string(),
        group_ids: BTreeSet::from(["fake.kv.0".to_string()]),
        memory_domains: BTreeSet::from([KvMemoryDomain::Host]),
        candidates: vec![kapsl_kv_abi::KvProvisionalCandidate {
            block_count: 4,
            bytes_per_block: 4096,
            effective_target_concurrency: 1,
        }],
        maximum_block_count: None,
        stripe_count: None,
        ttl_ms: 30_000,
    }
}

/// Supervision at the speed of a test.
fn quick() -> Supervision {
    Supervision {
        interval: Duration::from_millis(25),
        health_failures: 2,
        cancel_grace: Duration::from_millis(500),
        backoff: Duration::from_millis(10),
        max_restarts: 2,
        restart_window: Duration::from_secs(600),
    }
}

fn wait_until(what: &str, done: impl Fn() -> bool) {
    let started = Instant::now();
    while !done() {
        assert!(
            started.elapsed() < Duration::from_secs(20),
            "waited in vain until {what}"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Which start of its adapter a loaded replica runs on. The first is 1.
fn start_of(engine: &dyn Engine) -> u64 {
    received_by(engine)["start"].as_u64().unwrap()
}

/// Why the replica does not serve.
fn health_error(engine: &dyn Engine) -> String {
    engine
        .health_check()
        .err()
        .map(|error| error.to_string())
        .unwrap_or_default()
}

fn create_error(fixture: &Fixture, settings: Value) -> String {
    fixture.create(settings).err().unwrap()
}

fn tensor(bytes: &[u8]) -> InferenceRequest {
    InferenceRequest::new(
        BinaryTensorPacket::new(vec![bytes.len() as i64], TensorDtype::Uint8, bytes.to_vec())
            .unwrap(),
    )
}

/// Counts what the runtime's memory admission would see.
#[derive(Clone, Default)]
struct Admissions {
    acquired: Arc<AtomicUsize>,
    released: Arc<AtomicUsize>,
}

impl Admissions {
    fn admission(&self) -> RequestMemoryAdmission {
        struct Release(Arc<AtomicUsize>);
        impl Drop for Release {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        let (acquired, released) = (Arc::clone(&self.acquired), Arc::clone(&self.released));
        RequestMemoryAdmission::new(move || {
            acquired.fetch_add(1, Ordering::SeqCst);
            Ok(Release(Arc::clone(&released)))
        })
    }

    fn counts(&self) -> (usize, usize) {
        (
            self.acquired.load(Ordering::SeqCst),
            self.released.load(Ordering::SeqCst),
        )
    }

    /// Wait until every admission that was acquired is released again.
    fn wait_released(&self, within: Duration) -> Duration {
        let started = Instant::now();
        while self.counts().0 != self.counts().1 {
            assert!(
                started.elapsed() < within,
                "the request still holds its memory: {:?}",
                self.counts()
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        started.elapsed()
    }
}

#[tokio::test]
async fn a_replica_is_started_initialized_loaded_and_served() {
    let fixture = Fixture::new();
    assert_eq!(fixture.host.execution_mode(), ExecutionMode::Managed);
    // A host that started no adapter left nothing on disk.
    assert!(!fixture.runtime_root().exists());
    let mut engine = fixture.create(json!({ "planned_bytes": 1000 })).unwrap();
    assert!(fixture.runtime_root().is_dir());
    let model = Path::new("model.onnx");

    // Before the load: a plan, no memory, and a pack that may not be asked
    // for a batch yet.
    let planned = engine.planned_memory(model).unwrap();
    assert_eq!(planned.bytes_for_domain(&MemoryDomain::Host), 1000);
    assert!(engine.actual_memory().allocations.is_empty());
    assert_eq!(engine.max_batch(), 1);
    assert!(engine.model_info().is_none());
    engine.health_check().unwrap();

    engine.load(model).await.unwrap();
    assert_eq!(
        engine.actual_memory().bytes_for_domain(&MemoryDomain::Host),
        1000
    );
    assert_eq!(
        engine.batching_policy().mode,
        BatchingMode::RequestCoalescing
    );
    assert_eq!(engine.max_batch(), 4);
    assert!(!engine.self_batches());
    assert!(engine.supports_openai_wire());

    // What the adapter was initialized with.
    let received = received_by(&*engine);
    assert_eq!(
        received["devices"],
        json!([{ "kind": "cpu", "device_id": 0 }])
    );
    assert_eq!(received["options"], json!({ "planned_bytes": 1000 }));
    assert_eq!(received["manifest"]["project_name"], "demo");
    assert_eq!(received["kv_connection"], Value::Null);
    assert!(
        received["working_directory"]
            .as_str()
            .unwrap()
            .ends_with(&format!("model-{MODEL}-replica-{REPLICA}")),
        "{received}"
    );

    // Requests, with and without the runtime's admission.
    assert_eq!(engine.infer(&tensor(&[1, 2, 3])).unwrap().data, [3, 2, 1]);
    let admissions = Admissions::default();
    let request = tensor(&[4, 5, 6, 7]);
    let plan = engine.planned_request_memory(&request);
    assert_eq!(plan.bytes_for_domain(&MemoryDomain::Host), 4);
    let output = engine
        .infer_with_memory_admission(&request, admissions.admission())
        .unwrap();
    assert_eq!(output.data, [7, 6, 5, 4]);
    // The request's memory is back when the caller has its answer.
    assert_eq!(admissions.counts(), (1, 1));

    let batch = engine
        .infer_batch(&[tensor(&[1, 2]), tensor(&[3, 4, 5])])
        .unwrap();
    assert_eq!(batch[0].data, [2, 1]);
    assert_eq!(batch[1].data, [5, 4, 3]);

    engine.health_check().unwrap();
    assert_eq!(engine.metrics().generated_tokens_total, 2);

    engine.unload();
    assert!(engine.actual_memory().allocations.is_empty());
    assert!(engine.health_check().is_err());
    assert!(
        fixture
            .adapter_log()
            .contains("started as fake-managed/cpu"),
        "{}",
        fixture.adapter_log()
    );
}

#[tokio::test]
async fn a_stream_delivers_its_chunks_and_a_dropped_stream_is_cancelled() {
    let fixture = Fixture::new();
    let engine = fixture.serving(json!({ "chunk_delay_ms": 20 })).await;

    let chunks: Vec<_> = engine.infer_stream(&tensor(&[1, 2, 3])).collect().await;
    let chunks: Vec<_> = chunks
        .into_iter()
        .map(|chunk| chunk.unwrap().data)
        .collect();
    assert_eq!(chunks, [[1], [2], [3]]);

    // Two hundred chunks would take four seconds. The consumer leaves after
    // the first one, and the request's memory stays admitted until the
    // adapter has ended the stream, which the cancel makes it do at once.
    let admissions = Admissions::default();
    let mut stream =
        engine.infer_stream_with_memory_admission(&tensor(&[9; 200]), admissions.admission());
    assert_eq!(stream.next().await.unwrap().unwrap().data, [9]);
    assert_eq!(admissions.counts(), (1, 0));
    drop(stream);
    assert!(admissions.wait_released(Duration::from_secs(10)) < Duration::from_secs(3));

    // A request that is cancelled ends with the adapter's own answer.
    let cancellation = CancellationToken::new();
    let mut request = tensor(&[9; 200]);
    request.cancellation = Some(cancellation.clone());
    let mut stream = engine.infer_stream(&request);
    assert_eq!(stream.next().await.unwrap().unwrap().data, [9]);
    cancellation.cancel();
    let mut last = None;
    while let Some(item) = stream.next().await {
        last = Some(item);
    }
    assert!(
        matches!(&last, Some(Err(EngineError::Cancelled { .. }))),
        "{last:?}"
    );
    // Both were cancelled for their callers.
    assert_eq!(fixture.relayed("tensor", "true"), 3);
    assert_eq!(fixture.cancelled("tensor"), 2);
}

#[tokio::test]
async fn openai_requests_pass_through_unchanged() {
    let fixture = Fixture::new();
    let engine = fixture.serving(json!({})).await;
    let body = br#"{"model":"demo","prompt":"hello"}"#.to_vec();

    let unary = OpenAiWireRequest::new(
        OpenAiWireEndpoint::Completions,
        OpenAiWireFormat::Json,
        body.clone(),
    );
    let admissions = Admissions::default();
    let plan = engine.planned_openai_wire_request_memory(&unary);
    assert_eq!(plan.bytes_for_domain(&MemoryDomain::Host), body.len());
    let response = engine
        .infer_openai_wire_with_memory_admission(&unary, admissions.admission())
        .await
        .unwrap();
    assert_eq!(response.head.status, 200);
    assert_eq!(response.body, body);
    assert_eq!(admissions.counts(), (1, 1));

    let streamed = OpenAiWireRequest::new(
        OpenAiWireEndpoint::Completions,
        OpenAiWireFormat::ServerSentEvents,
        body.clone(),
    );
    let response = engine.infer_openai_wire_stream(&streamed).await.unwrap();
    assert_eq!(response.head.status, 200);
    let chunks: Vec<_> = response.body.collect().await;
    assert_eq!(chunks.len(), 2);
    let relayed: Vec<u8> = chunks.into_iter().flat_map(Result::unwrap).collect();
    assert_eq!(relayed, body);

    // Each call takes the format it answers in.
    assert!(matches!(
        engine.infer_openai_wire(&streamed).await,
        Err(EngineError::InvalidInput { .. })
    ));
    assert!(matches!(
        engine.infer_openai_wire_stream(&unary).await,
        Err(EngineError::InvalidInput { .. })
    ));
    // The replica counts what it relayed, and not what it refused.
    assert_eq!(fixture.relayed("wire", "false"), 1);
    assert_eq!(fixture.relayed("wire", "true"), 1);
    assert_eq!(fixture.relayed("tensor", "false"), 0);
    assert_eq!(fixture.cancelled("wire"), 0);

    // A pack that does not take OpenAI requests is not sent any.
    let fixture = Fixture::with(|manifest| manifest.capabilities.openai_wire = false, |_| {});
    let engine = fixture.serving(json!({})).await;
    assert!(!engine.supports_openai_wire());
    let error = engine.infer_openai_wire(&unary).await.err().unwrap();
    assert!(
        error
            .to_string()
            .contains("does not serve OpenAI requests as they are"),
        "{error}"
    );
}

#[tokio::test]
async fn a_pack_that_serves_one_request_at_a_time_gets_one_at_a_time() {
    for concurrent in [false, true] {
        let fixture = Fixture::with(
            |manifest| manifest.capabilities.concurrent_inference = concurrent,
            |_| {},
        );
        let engine = fixture.serving(json!({ "infer_delay_ms": 150 })).await;
        std::thread::scope(|scope| {
            let callers: Vec<_> = (0..4_u8)
                .map(|value| {
                    let engine = &engine;
                    scope.spawn(move || engine.infer(&tensor(&[value, 0])).unwrap().data)
                })
                .collect();
            for (value, caller) in callers.into_iter().enumerate() {
                assert_eq!(caller.join().unwrap(), [0, value as u8]);
            }
        });
        // The adapter counts the requests it worked on at the same time.
        let peak = engine.metrics().queue_depth;
        assert_eq!(peak > 1, concurrent, "at most {peak} at the same time");
    }
}

#[tokio::test]
async fn a_request_ends_when_it_is_cancelled_or_its_deadline_passes() {
    let fixture = Fixture::new();
    let engine = fixture.serving(json!({ "infer_delay_ms": 30_000 })).await;

    let cancellation = CancellationToken::new();
    let mut request = tensor(&[1]);
    request.cancellation = Some(cancellation.clone());
    let admissions = Admissions::default();
    let started = Instant::now();
    let outcome = std::thread::scope(|scope| {
        scope.spawn(|| {
            std::thread::sleep(Duration::from_millis(100));
            cancellation.cancel();
        });
        engine.infer_with_memory_admission(&request, admissions.admission())
    });
    assert!(
        matches!(outcome, Err(EngineError::Cancelled { .. })),
        "{outcome:?}"
    );
    assert!(started.elapsed() < Duration::from_secs(10));
    assert_eq!(admissions.counts(), (1, 1));
    assert_eq!(fixture.cancelled("tensor"), 1);

    // A request that was cancelled before its dispatch never reaches the
    // adapter.
    let outcome = engine.infer_with_memory_admission(&request, admissions.admission());
    assert!(
        matches!(outcome, Err(EngineError::Cancelled { .. })),
        "{outcome:?}"
    );
    assert_eq!(admissions.counts(), (1, 1));
    assert_eq!(fixture.relayed("tensor", "false"), 1);

    // After the deadline the caller has its error, and the request's memory
    // stays admitted until the adapter has ended the request.
    let request = tensor(&[1]).with_metadata(RequestMetadata {
        timeout_ms: Some(100),
        ..RequestMetadata::default()
    });
    let admissions = Admissions::default();
    let started = Instant::now();
    let outcome = engine.infer_with_memory_admission(&request, admissions.admission());
    assert!(
        matches!(outcome, Err(EngineError::TimeoutError { .. })),
        "{outcome:?}"
    );
    admissions.wait_released(Duration::from_secs(10));
    assert!(started.elapsed() < Duration::from_secs(10));
    assert_eq!(admissions.counts(), (1, 1));
    // The deadline cancelled it, not its caller.
    assert_eq!(fixture.cancelled("tensor"), 1);

    // The same for a caller that goes away while its request runs.
    let request = OpenAiWireRequest::new(
        OpenAiWireEndpoint::Completions,
        OpenAiWireFormat::Json,
        b"{}".to_vec(),
    );
    let admissions = Admissions::default();
    let started = Instant::now();
    let abandoned = tokio::time::timeout(
        Duration::from_millis(100),
        engine.infer_openai_wire_with_memory_admission(&request, admissions.admission()),
    )
    .await;
    assert!(abandoned.is_err());
    assert_eq!(admissions.counts().0, 1);
    assert_eq!(fixture.cancelled("wire"), 1);
    admissions.wait_released(Duration::from_secs(10));
    assert!(started.elapsed() < Duration::from_secs(10));
}

#[tokio::test]
async fn a_pack_that_cannot_serve_is_refused_with_its_reason() {
    // Not a pack for this host.
    let fixture = Fixture::new();
    let mut native = Fixture::new();
    native.pack.manifest.execution_mode = ExecutionMode::Native;
    assert_eq!(
        create_error(&native, json!({})),
        "backend pack fake-managed/cpu is native, not a managed pack"
    );
    assert_eq!(
        fixture
            .create_replica(MODEL, REPLICA, json!({}), 3)
            .err()
            .unwrap(),
        "backend pack fake-managed/cpu runs a replica on at most 2 device(s), and 3 were asked for"
    );

    // An adapter that is not what its signed manifest says.
    let other_version = Fixture::with(
        |_| {},
        |descriptor| descriptor.pack_version = "2.0.0".into(),
    );
    assert_eq!(
        create_error(&other_version, json!({})),
        "the adapter of fake-managed/cpu model 7 replica 2 does not match its signed manifest: \
         `pack_version` is `2.0.0`, the manifest says `1.0.0`"
    );
    let claims_less = Fixture::with(
        |_| {},
        |descriptor| {
            descriptor.capabilities.batching = false;
            descriptor.methods.remove(&Method::InferBatch);
        },
    );
    assert_eq!(
        create_error(&claims_less, json!({})),
        "the adapter of fake-managed/cpu model 7 replica 2 does not match its signed manifest: \
         capability `batching` is false, the manifest says true"
    );
    // No manifest this engine reads can sign elastic memory.
    let claims_elastic_memory = Fixture::with(
        |_| {},
        |descriptor| {
            descriptor.capabilities.elastic_memory = true;
            descriptor
                .methods
                .extend([Method::MemoryDemand, Method::ResizeMemory]);
        },
    );
    assert_eq!(
        create_error(&claims_elastic_memory, json!({})),
        "the adapter of fake-managed/cpu model 7 replica 2 does not match its signed manifest: \
         capability `elastic_memory` is true, the manifest says false"
    );
    let other_tasks = Fixture::with(
        |_| {},
        |descriptor| descriptor.tasks = vec!["generate".into()],
    );
    let error = create_error(&other_tasks, json!({}));
    assert!(
        error.ends_with("`tasks` is [\"generate\"], the manifest says [\"forward\"]"),
        "{error}"
    );

    // No adapter at the entrypoint.
    let mut missing = Fixture::new();
    missing.pack.manifest.entrypoint = "bin/missing".to_string();
    let error = create_error(&missing, json!({}));
    assert!(
        error.starts_with("start the adapter of fake-managed/cpu model 7 replica 2 ("),
        "{error}"
    );

    // Settings the pack does not have.
    let error = create_error(&fixture, json!({ "window": 4 }));
    assert!(
        error.starts_with(
            "fake-managed/cpu model 7 replica 2 refused to initialize: the adapter answered \
             invalid_argument: this pack does not have that setting"
        ),
        "{error}"
    );

    // A load the backend fails, and a backend that says it is not healthy.
    let mut engine = fixture
        .create(json!({ "load_error": "the weights are damaged", "unhealthy": "no disk" }))
        .unwrap();
    engine.planned_memory(Path::new("model.onnx")).unwrap();
    let error = engine.load(Path::new("model.onnx")).await.err().unwrap();
    assert_eq!(
        error.to_string(),
        "Backend error: fake-managed/cpu model 7 replica 2: the adapter answered backend_error: \
         the weights are damaged"
    );
    assert_eq!(
        engine.health_check().err().unwrap().to_string(),
        "Backend error: fake-managed/cpu model 7 replica 2 reports that it is not healthy: no disk"
    );
    // Nothing was loaded, so nothing serves.
    let error = engine.infer(&tensor(&[1])).err().unwrap();
    assert!(error.to_string().contains("not_ready"), "{error}");
    engine.unload();
}

#[tokio::test]
async fn an_adapter_that_dies_is_replaced_and_the_model_serves_again() {
    let fixture = Fixture::supervised(quick());
    let mut engine = fixture
        .serving(json!({ "first_start": { "exit_on_infer": true } }))
        .await;
    assert_eq!(start_of(&*engine), 1);
    assert_eq!(fixture.restart_generation(), Some(0));

    // The request the adapter died on fails, and gives its memory back.
    let admissions = Admissions::default();
    let error = engine
        .infer_with_memory_admission(&tensor(&[1]), admissions.admission())
        .err()
        .unwrap();
    assert_eq!(
        error.to_string(),
        "Backend error: fake-managed/cpu model 7 replica 2: the adapter connection is closed: \
         the adapter closed its output"
    );
    assert_eq!(admissions.counts(), (1, 1));
    assert!(engine.health_check().is_err());
    // The model's memory stays charged: it is loaded again into the same.
    assert_eq!(
        engine.actual_memory().bytes_for_domain(&MemoryDomain::Host),
        4096
    );

    wait_until("the model serves again", || engine.health_check().is_ok());
    assert_eq!(start_of(&*engine), 2);
    assert_eq!(fixture.restart_generation(), Some(1));
    assert_eq!(engine.infer(&tensor(&[1, 2])).unwrap().data, [2, 1]);
    assert_eq!(
        engine.actual_memory().bytes_for_domain(&MemoryDomain::Host),
        4096
    );
    let log = fixture.adapter_log();
    assert!(log.contains("start 1") && log.contains("start 2"), "{log}");
    engine.unload();
    assert!(engine.actual_memory().allocations.is_empty());
    // A replica that is gone has no series.
    assert_eq!(fixture.restart_generation(), None);
}

#[tokio::test]
async fn an_adapter_that_stays_unhealthy_is_replaced() {
    let fixture = Fixture::supervised(quick());
    let engine = fixture
        .serving(json!({ "first_start": { "unhealthy": "stuck" } }))
        .await;
    assert!(health_error(&*engine).ends_with("reports that it is not healthy: stuck"));
    wait_until("the adapter is replaced", || engine.health_check().is_ok());
    assert_eq!(start_of(&*engine), 2);
    assert_eq!(engine.infer(&tensor(&[3, 4])).unwrap().data, [4, 3]);
}

#[tokio::test]
async fn an_adapter_that_does_not_end_a_cancelled_request_is_replaced() {
    let fixture = Fixture::supervised(quick());
    let engine = fixture
        .serving(json!({
            "first_start": { "ignore_cancel": true, "infer_delay_ms": 30_000 }
        }))
        .await;

    let request = tensor(&[1]).with_metadata(RequestMetadata {
        timeout_ms: Some(100),
        ..RequestMetadata::default()
    });
    let admissions = Admissions::default();
    let outcome = engine.infer_with_memory_admission(&request, admissions.admission());
    assert!(
        matches!(outcome, Err(EngineError::TimeoutError { .. })),
        "{outcome:?}"
    );
    // The adapter still works on the request, so its memory stays admitted
    // until the supervisor has stopped the adapter.
    assert_eq!(admissions.counts(), (1, 0));
    admissions.wait_released(Duration::from_secs(20));

    wait_until("the model serves again", || engine.health_check().is_ok());
    assert_eq!(start_of(&*engine), 2);
    assert_eq!(engine.infer(&tensor(&[5, 6])).unwrap().data, [6, 5]);
}

#[tokio::test]
async fn a_replica_that_keeps_failing_is_given_up() {
    let once = Supervision {
        max_restarts: 1,
        ..quick()
    };
    let given_up = |engine: &dyn Engine| {
        wait_until("the replica is given up", || {
            health_error(engine).contains("failed and is not restarted")
        });
        health_error(engine)
    };

    // An adapter that dies on every request.
    let fixture = Fixture::supervised(once);
    let mut engine = fixture.serving(json!({ "exit_on_infer": true })).await;
    assert!(engine.infer(&tensor(&[1])).is_err());
    wait_until("the adapter is replaced", || engine.health_check().is_ok());
    assert_eq!(start_of(&*engine), 2);
    assert!(engine.infer(&tensor(&[1])).is_err());
    let error = given_up(&*engine);
    assert!(
        error.ends_with("it was already restarted 1 time(s) within 600s"),
        "{error}"
    );
    // Its process group is gone, and with it the model's memory.
    assert!(engine.actual_memory().allocations.is_empty());
    let error = engine.infer(&tensor(&[1])).err().unwrap().to_string();
    assert!(error.contains("failed and is not restarted"), "{error}");
    engine.unload();
    assert_eq!(
        health_error(&*engine),
        "Backend error: fake-managed/cpu model 7 replica 2 was stopped"
    );

    // A new adapter that does not load the model again.
    let fixture = Fixture::supervised(once);
    let engine = fixture
        .serving(json!({
            "first_start": { "exit_on_infer": true },
            "later_starts": { "load_error": "the weights are damaged" }
        }))
        .await;
    assert!(engine.infer(&tensor(&[1])).is_err());
    let error = given_up(&*engine);
    assert!(
        error.contains("its new adapter did not load the model")
            && error.contains("the weights are damaged"),
        "{error}"
    );

    // A new adapter that needs more memory than the runtime admitted.
    let fixture = Fixture::supervised(once);
    let engine = fixture
        .serving(json!({
            "first_start": { "exit_on_infer": true },
            "later_starts": { "planned_bytes": 8192 }
        }))
        .await;
    assert!(engine.infer(&tensor(&[1])).is_err());
    let error = given_up(&*engine);
    assert!(
        error.contains(
            "the model now needs 8192 bytes of Host memory, and 4096 were admitted for it"
        ),
        "{error}"
    );
}

/// Runs adapters as processes, and says that they are not proven gone until
/// `proven` is set.
struct UnprovenStops {
    proven: Arc<AtomicBool>,
}

struct UnprovenAdapter {
    adapter: Box<dyn RunningAdapter>,
    proven: Arc<AtomicBool>,
}

impl AdapterLauncher for UnprovenStops {
    fn launch(&self, spec: &AdapterProcessSpec) -> io::Result<LaunchedAdapter> {
        let launched = ProcessLauncher.launch(spec)?;
        Ok(LaunchedAdapter {
            adapter: Box::new(UnprovenAdapter {
                adapter: launched.adapter,
                proven: Arc::clone(&self.proven),
            }),
            answers: launched.answers,
            commands: launched.commands,
            devices: launched.devices,
        })
    }
}

impl RunningAdapter for UnprovenAdapter {
    fn try_wait(&self) -> io::Result<Option<ExitStatus>> {
        self.adapter.try_wait()
    }

    fn stop(&self) -> bool {
        self.adapter.stop() && self.proven.load(Ordering::SeqCst)
    }
}

#[tokio::test]
async fn the_memory_of_an_adapter_stays_charged_until_it_is_proven_gone() {
    let proven = Arc::new(AtomicBool::new(false));
    let mut fixture = Fixture::supervised(quick());
    Arc::get_mut(&mut fixture.host).unwrap().launcher = Arc::new(UnprovenStops {
        proven: Arc::clone(&proven),
    });
    let host_bytes =
        |engine: &dyn Engine| engine.actual_memory().bytes_for_domain(&MemoryDomain::Host);

    // No adapter is started next to one that may still hold the memory.
    let engine = fixture.serving(json!({ "exit_on_infer": true })).await;
    assert!(engine.infer(&tensor(&[1])).is_err());
    wait_until("the replica is given up", || {
        health_error(&*engine).contains("failed and is not restarted")
    });
    let error = health_error(&*engine);
    assert!(
        error.ends_with("could not be proven gone, so its memory stays charged"),
        "{error}"
    );
    assert_eq!(host_bytes(&*engine), 4096);
    let log = fixture.adapter_log();
    assert!(!log.contains("start 2"), "{log}");

    // Tearing the replica down does not free it either, and can be tried
    // again.
    let error = tear_down_model(&fixture.host, MODEL).unwrap_err();
    assert!(
        error.contains("fake-managed/cpu model 7 replica 2 could not be stopped completely"),
        "{error}"
    );
    let lifecycles = fixture.host.replica_lifecycles(MODEL);
    assert_eq!(lifecycles.len(), 1);
    assert_eq!(lifecycles[0].stage(), LifecycleStage::Stopping);
    assert_eq!(host_bytes(&*engine), 4096);
    proven.store(true, Ordering::SeqCst);
    assert_eq!(tear_down_model(&fixture.host, MODEL), Ok(1));
    assert_eq!(lifecycles[0].stage(), LifecycleStage::Gone);
    assert!(engine.actual_memory().allocations.is_empty());
}

#[tokio::test]
async fn stopping_a_replica_ends_the_replacement_of_its_adapter() {
    let fixture = Fixture::supervised(Supervision {
        backoff: Duration::from_secs(5),
        ..quick()
    });
    let mut engine = fixture
        .serving(json!({ "first_start": { "exit_on_infer": true } }))
        .await;
    assert!(engine.infer(&tensor(&[1])).is_err());
    wait_until("the supervisor has seen the failure", || {
        health_error(&*engine).contains("is being restarted")
    });

    let started = Instant::now();
    engine.unload();
    assert!(started.elapsed() < Duration::from_secs(4));
    assert_eq!(
        health_error(&*engine),
        "Backend error: fake-managed/cpu model 7 replica 2 was stopped"
    );
    assert!(engine.actual_memory().allocations.is_empty());
    let log = fixture.adapter_log();
    assert!(!log.contains("start 2"), "{log}");
}

#[tokio::test]
async fn a_backend_is_told_what_the_package_says_about_elastic_kv() {
    let fixture = Fixture::with_kv(true, quick());
    fixture.host.install_kv(kv_coordinator()).unwrap();
    *fixture.kv_serving.lock().unwrap() = KvServing {
        live_resize: LiveResize::On(KvLiveResize {
            maximum_concurrency: Some(8),
            grow_utilization_percent: 70,
            shrink_utilization_percent: 10,
            shrink_idle: Duration::from_secs(15),
        }),
    };
    let mut engine = fixture.serving(json!({})).await;
    assert_eq!(
        received_by(&*engine)["kv_connection"]["live_resize"],
        json!({
            "maximum_concurrency": 8,
            "grow_utilization_percent": 70,
            "shrink_utilization_percent": 10,
            "shrink_idle_seconds": 15
        })
    );
    engine.unload();
    // The replica's name is free for another once its engine is gone.
    drop(engine);

    // The size of the pool's range is the backend's to choose when the
    // package names none.
    *fixture.kv_serving.lock().unwrap() = KvServing {
        live_resize: LiveResize::On(KvLiveResize::default()),
    };
    let mut engine = fixture.serving(json!({})).await;
    assert_eq!(
        received_by(&*engine)["kv_connection"]["live_resize"],
        json!({
            "grow_utilization_percent": 80,
            "shrink_utilization_percent": 25,
            "shrink_idle_seconds": 60
        })
    );
    engine.unload();
    drop(engine);

    // A package that turns it off is not one that does not say: only then
    // may the backend choose.
    *fixture.kv_serving.lock().unwrap() = KvServing {
        live_resize: LiveResize::Off,
    };
    let mut engine = fixture.serving(json!({})).await;
    assert_eq!(
        received_by(&*engine)["kv_connection"]["live_resize"],
        json!(false)
    );
    engine.unload();
    drop(engine);
    *fixture.kv_serving.lock().unwrap() = KvServing::default();
    let mut engine = fixture.serving(json!({})).await;
    let connection = &received_by(&*engine)["kv_connection"];
    assert!(connection.is_object());
    assert!(connection.get("live_resize").is_none(), "{connection}");
    engine.unload();
}

#[tokio::test]
async fn a_backend_can_take_its_kv_memory_from_the_engine() {
    const BASE: &str = "kapsl-demo-7-2";
    let fixture = Fixture::with_kv(true, quick());
    let coordinator = kv_coordinator();
    fixture.host.install_kv(Arc::clone(&coordinator)).unwrap();
    // The same coordinator again is fine, another one is not.
    fixture.host.install_kv(Arc::clone(&coordinator)).unwrap();
    assert!(fixture.host.install_kv(kv_coordinator()).is_err());

    // The adapter is told where the KV control plane is and under which
    // name its backend registers.
    let mut engine = fixture
        .serving(json!({ "first_start": { "exit_on_infer": true } }))
        .await;
    let socket = fixture.runtime_root().join("kv-control.sock");
    assert_eq!(
        received_by(&*engine)["kv_connection"],
        json!({
            "kapsl_control_endpoint": format!("unix://{}", socket.display()),
            "kapsl_participant_id": BASE,
            "kapsl_memory_domains": [{ "kind": "host" }],
            "lease_ttl_ms": 30_000,
            "target_concurrency": 1
        })
    );
    assert!(fixture.host.has_kv_participant(BASE));
    assert!(!fixture.host.has_kv_participant("kapsl-demo-7-20"));
    // A scrape reads the pools of the host's backends. This one shows the
    // engine no pool, which is nothing to publish and nothing to fail on.
    fixture.host.refresh_kv_gauges();
    // The backend says how it takes part. This one runs a pool of its own
    // and does not show its layout.
    assert_eq!(
        engine.kv_capabilities(),
        KvBackendCapabilities::opaque_connected()
    );
    assert_eq!(engine.kv_topology(), None);

    // The backend's pool is charged to an owner of its own, which the
    // runtime's ledger reads through the host.
    assert!(fixture.host.external_kv_owners().is_empty());
    coordinator.register(&kv_registration(BASE)).unwrap();
    let owner = coordinator
        .managed_participant_owner(BASE)
        .unwrap()
        .unwrap();
    assert_eq!(fixture.host.external_kv_owners(), [(MODEL, REPLICA, owner)]);

    // The model's metrics show the pool and the requests that hold part of
    // it, which the adapter does not report.
    let metrics = engine.metrics();
    assert_eq!(metrics.kv_cache_bytes_capacity, 100 * 64);
    assert_eq!(metrics.kv_cache_sequences, 0);
    let lease = coordinator
        .reserve(&format!("{BASE}:scheduler"), &kv_reservation("request-1"))
        .unwrap();
    let metrics = engine.metrics();
    assert_eq!(metrics.kv_cache_bytes_used, 10 * 64);
    assert_eq!(metrics.kv_cache_sequences, 1);
    coordinator
        .release(&format!("{BASE}:scheduler"), &lease.lease_id, None)
        .unwrap();
    assert_eq!(engine.metrics().kv_cache_sequences, 0);

    // An adapter that is replaced starts without what the old backend
    // registered.
    assert!(engine.infer(&tensor(&[1])).is_err());
    wait_until("the model serves again", || engine.health_check().is_ok());
    assert_eq!(coordinator.managed_participant_owner(BASE).unwrap(), None);

    // And a replica that is stopped leaves nothing registered.
    coordinator.register(&kv_registration(BASE)).unwrap();
    assert_eq!(fixture.host.external_kv_owners().len(), 1);
    engine.unload();
    assert_eq!(coordinator.managed_participant_owner(BASE).unwrap(), None);
    assert!(fixture.host.external_kv_owners().is_empty());
    assert!(!fixture.host.has_kv_participant(BASE));

    // A pack that does not say it takes part is told nothing of the KV
    // control plane: the protocol refuses it the connection.
    let fixture = Fixture::with_kv(false, quick());
    fixture.host.install_kv(kv_coordinator()).unwrap();
    let engine = fixture.serving(json!({})).await;
    assert_eq!(received_by(&*engine)["kv_connection"], Value::Null);
    assert!(!fixture.host.has_kv_participant(BASE));
    assert_eq!(engine.kv_capabilities(), KvBackendCapabilities::unmanaged());

    // A host without a KV control plane takes a coordinator and has no use
    // for it. It refuses a pack that takes part before it starts anything.
    let fixture = Fixture::build(
        |manifest| manifest.capabilities.kv_participation = true,
        |_| {},
        quick(),
        false,
        |_| None,
    );
    fixture.host.install_kv(kv_coordinator()).unwrap();
    assert_eq!(
        fixture.create(json!({})).err().unwrap(),
        "backend pack fake-managed/cpu takes its KV memory from the engine, and this engine \
         runs no KV control plane for backend packs; start Kapsl with the model (`kapsl run \
         --model ...`) or with `--kv-control-socket`"
    );
    assert!(!fixture.runtime_root().exists());
    assert!(!fixture.host.has_kv_participant(BASE));
}

/// Whether the supervisor of the fixture's one replica has seen the KV
/// participant of its backend.
fn kv_participant_seen(fixture: &Fixture) -> bool {
    fixture.host.live_replicas()[0]
        .state
        .lock()
        .kv_gate
        .is_some_and(|gate| gate.registered)
}

#[tokio::test]
async fn a_replica_serves_only_while_its_backend_holds_its_kv_memory() {
    const BASE: &str = "kapsl-demo-7-2";
    // Slow to replace an adapter: the test gives the participant back first.
    let patient = Supervision {
        health_failures: u8::MAX,
        ..quick()
    };
    let fixture = Fixture::with_kv(true, patient);
    let coordinator = kv_coordinator();
    fixture.host.install_kv(Arc::clone(&coordinator)).unwrap();
    let engine = fixture.serving(json!({})).await;

    // A backend that registered nothing serves, and so does one whose
    // participant has no shared pool to activate.
    engine.infer(&tensor(&[1])).unwrap();
    coordinator.register(&kv_registration(BASE)).unwrap();
    wait_until("the supervisor saw the participant", || {
        kv_participant_seen(&fixture)
    });
    engine.infer(&tensor(&[1])).unwrap();

    // The control plane takes the participant away. From that moment the
    // replica is given no request, although its adapter is healthy.
    coordinator
        .retire_participants_after_backend_exit(BASE)
        .unwrap();
    let refused = engine.infer(&tensor(&[1])).unwrap_err().to_string();
    assert!(refused.contains("is given no requests"), "{refused}");
    wait_until("the supervisor found the participant gone", || {
        health_error(&*engine).contains("no longer registered")
    });
    assert!(engine.infer(&tensor(&[1])).is_err());

    // The backend registers again, and the replica serves again on the
    // adapter it had.
    coordinator.register(&kv_registration(BASE)).unwrap();
    wait_until("the replica serves again", || {
        engine.infer(&tensor(&[1])).is_ok() && engine.health_check().is_ok()
    });
    assert_eq!(start_of(&*engine), 1);

    // A pool the backend runs itself is not one the engine can resize or
    // trim. Waking its supervisor for KV demand finds nothing to grow, and
    // nothing is reported for reclaim.
    let (growth, mut refused_growth) = tokio::sync::mpsc::channel(4);
    fixture.host.install_kv_growth_demand(growth);
    assert!(!fixture.host.model_has_live_resize_headroom(MODEL));
    let replica = fixture.host.live_replicas().remove(0);
    replica.wake_for_kv_demand();
    wait_until("the supervisor read the pool", || {
        !replica.kv_demand_pending()
    });
    engine.infer(&tensor(&[1])).unwrap();
    assert_eq!(start_of(&*engine), 1);
    assert!(refused_growth.try_recv().is_err());
    drop(replica);
    assert!(fixture.host.kv_trim_candidates(MODEL).is_empty());
    let refused = fixture
        .host
        .trim_kv(BASE, 1, Duration::from_secs(1))
        .await
        .unwrap_err();
    assert!(
        refused.contains("did not certify live pool resizing"),
        "{refused}"
    );

    // A backend that stays without its participant is replaced, like one
    // that keeps failing its health checks. The new backend starts clean.
    let fixture = Fixture::with_kv(true, quick());
    let coordinator = kv_coordinator();
    fixture.host.install_kv(Arc::clone(&coordinator)).unwrap();
    let engine = fixture.serving(json!({})).await;
    coordinator.register(&kv_registration(BASE)).unwrap();
    wait_until("the supervisor saw the participant", || {
        kv_participant_seen(&fixture)
    });
    coordinator
        .retire_participants_after_backend_exit(BASE)
        .unwrap();
    wait_until("the adapter was replaced and serves", || {
        engine.health_check().is_ok() && start_of(&*engine) == 2
    });
    engine.infer(&tensor(&[1])).unwrap();

    // A host without a KV control plane has no pool to trim.
    let fixture = Fixture::new();
    assert!(fixture.host.kv_trim_candidates(MODEL).is_empty());
    assert_eq!(
        fixture
            .host
            .trim_kv(BASE, 1, Duration::from_secs(1))
            .await
            .unwrap_err(),
        "the host of managed packs has no KV coordinator installed"
    );
}

#[tokio::test]
async fn a_backend_asks_for_kv_memory_ahead_of_its_registration() {
    use kapsl_kv_abi::{KvContractError, KvProvisionalGrantRequest};

    const BASE: &str = "kapsl-demo-7-2";
    let fixture = Fixture::with_kv(true, quick());
    let coordinator = kv_coordinator();
    fixture.host.install_kv(Arc::clone(&coordinator)).unwrap();
    let reserve = |change: fn(&mut KvProvisionalGrantRequest)| {
        let mut request = kv_grant_request(BASE);
        change(&mut request);
        coordinator.reserve_provisional(&request)
    };

    // Before the host starts the replica, nobody may ask under its name.
    assert!(matches!(
        reserve(|_| {}),
        Err(KvContractError::NotFound { .. })
    ));

    let mut engine = fixture
        .serving(json!({ "first_start": { "exit_on_infer": true } }))
        .await;
    // The backend asks under the id of its pack or one of its aliases, for
    // the memory of the replica's devices. This replica runs on the CPU.
    assert!(matches!(
        reserve(|request| request.backend = "vllm".to_string()),
        Err(KvContractError::InvalidRequest { .. })
    ));
    assert!(matches!(
        reserve(|request| {
            request
                .memory_domains
                .insert(KvMemoryDomain::Cuda { device_id: 0 });
        }),
        Err(KvContractError::InvalidRequest { .. })
    ));
    assert!(matches!(
        reserve(|request| request.participant_base = "kapsl-demo-7-20".to_string()),
        Err(KvContractError::NotFound { .. })
    ));
    reserve(|request| request.backend = "fake".to_string()).unwrap();
    coordinator.cancel_provisional(BASE).unwrap();

    // A grant the backend did not use goes with the adapter that is
    // replaced, and the backend of the new adapter asks again.
    reserve(|_| {}).unwrap();
    assert!(matches!(
        reserve(|_| {}),
        Err(KvContractError::InvalidRequest { .. })
    ));
    assert!(engine.infer(&tensor(&[1])).is_err());
    wait_until("the model serves again", || engine.health_check().is_ok());
    reserve(|_| {}).unwrap();

    // The backend of a stopped replica gets nothing more, and the grant it
    // held is given back: the name is free for whoever is announced next.
    engine.unload();
    assert!(matches!(
        reserve(|_| {}),
        Err(KvContractError::NotFound { .. })
    ));
    let _permit = coordinator
        .allow_provisional_launcher(ProvisionalKvLauncher {
            participant_base: BASE.to_string(),
            backends: BTreeSet::from(["fake-managed".to_string()]),
            memory_domains: BTreeSet::from([KvMemoryDomain::Host]),
        })
        .unwrap();
    reserve(|_| {}).unwrap();
}

#[tokio::test]
async fn stopping_a_model_stops_the_adapters_of_its_replicas() {
    let fixture = Fixture::new();
    let create = |model_id, replica_id| {
        fixture
            .create_replica(model_id, replica_id, json!({}), 1)
            .unwrap()
    };
    let (first, second, other) = (create(7, 0), create(7, 1), create(8, 0));
    for engine in [&first, &second, &other] {
        engine.health_check().unwrap();
    }

    // The runtime ends the replicas of a model through their lifecycles: it
    // idles one that is to serve again, and tears down one that is not.
    let lifecycles = fixture.host.replica_lifecycles(7);
    assert_eq!(lifecycles.len(), 2);
    for (replica_id, lifecycle) in lifecycles.iter().enumerate() {
        assert_eq!(lifecycle.replica_id() as usize, replica_id);
        assert_eq!(lifecycle.placement(), Placement::Process);
        // Spun up, and no model is loaded.
        assert_eq!(lifecycle.stage(), LifecycleStage::Starting);
        // Its adapter runs in a process of its own.
        assert!(matches!(
            lifecycle.running(),
            Some(RunningBackend::Process { pid }) if pid != std::process::id()
        ));
    }
    assert_eq!(lifecycles[0].idle(), TearDown::Proven);
    assert_eq!(lifecycles[0].stage(), LifecycleStage::Idle);
    assert_eq!(lifecycles[1].tear_down(), TearDown::Proven);
    assert_eq!(lifecycles[1].stage(), LifecycleStage::Gone);
    // A replica that is stopped runs in nothing.
    assert_eq!(lifecycles[0].running(), None);
    assert_eq!(lifecycles[1].running(), None);
    assert!(first.health_check().is_err());
    assert!(second.health_check().is_err());
    other.health_check().unwrap();
    // Nothing of the model is left to end.
    assert!(fixture.host.replica_lifecycles(7).is_empty());

    // An engine that is dropped stops its adapter itself.
    let dropped = create(9, 0);
    drop(dropped);
    assert!(fixture.host.replica_lifecycles(9).is_empty());

    assert_eq!(fixture.host.shutdown_all(), Ok(1));
    assert!(other.health_check().is_err());
}
