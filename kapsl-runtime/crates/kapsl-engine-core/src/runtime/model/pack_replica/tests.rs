//! A load that a backend pack serves, from the plan to the running replica.
//!
//! The packs here are made up: the planner and the loader only see their
//! manifests, a catalog and a host.

use super::*;
use crate::runtime::model::load_plan::{
    isolated_placement, Isolation, ModelLoadDefaults, ModelLoadOptions, ModelLoadPlanner,
};
use crate::runtime::model::manager::ModelManager;
use crate::runtime::model::replica::load_replica;
use crate::runtime::model::PackageRead;
use crate::runtime::model::{
    BackendRequest, BackendSelector, BackendTarget, InstalledPack, ModelRuntime, PackCatalog,
    PackRouting, PackSelection,
};
use crate::runtime::resources::{PackHost, Placement};
use futures::stream;
use kapsl_engine_api::{
    BinaryTensorPacket, Engine, EngineError, EngineMetrics, EngineStream, InferenceRequest,
    MemoryAllocation, MemoryAllocationClass, MemoryAllocationSource,
    MemoryDomain as EngineMemoryDomain, MemoryReport,
};
use kapsl_hal::device::{Device, DeviceBackend};
use serde_json::{json, Value};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

const MODEL_ID: u32 = 7;

/// A host with `cuda_devices` CUDA devices and 64 GiB of memory.
fn host(cuda_devices: usize) -> DeviceInfo {
    DeviceInfo {
        cpu_cores: 8,
        total_memory: 64 * 1024 * 1024,
        os_type: "linux".to_string(),
        os_release: "test".to_string(),
        has_cuda: cuda_devices > 0,
        has_metal: false,
        has_rocm: false,
        has_directml: false,
        devices: (0..cuda_devices)
            .map(|id| Device {
                id,
                name: format!("fake-cuda-{id}"),
                backend: DeviceBackend::Cuda,
                memory_mb: 24 * 1024,
                compute_units: 1,
                pci_bus_id: None,
                partition_id: None,
                driver_version: None,
                cuda_version: Some("12.6".to_string()),
                compute_capability: Some("8.6".to_string()),
                utilization_gpu_pct: None,
                temperature_c: None,
                supports_fp16: true,
                supports_int8: true,
            })
            .collect(),
    }
}

/// The manifest of a pack that serves the made-up format `kapsl-fake`.
/// `edit` changes the JSON before it is parsed and validated.
fn pack(
    backend: &str,
    mode: &str,
    accelerator: &str,
    edit: impl FnOnce(&mut Value),
) -> PackManifest {
    let native = mode == "native";
    let mut manifest = json!({
        "schema_version": 1,
        "backend": backend,
        "profile": accelerator,
        "pack_version": "1.0.0",
        "runtime_abi": 1,
        "adapter_abi": if native { "kapsl-backend-v1" } else { "kapsl-managed-v1" },
        "compatible_kapsl": "=0.3.3",
        "platform": "linux-x86_64",
        "architecture": "x86_64",
        "accelerator_profile": accelerator,
        "accelerator_requirements": { "kind": accelerator },
        "execution_mode": mode,
        "formats": ["kapsl-fake"],
        "model_types": ["fake-echo"],
        "tasks": ["generate"],
        "capabilities": {
            "batching": true,
            "streaming": true,
            "cancellation": true,
            "memory_reporting": true,
            "governed_device_allocator": false,
            "scoped_device_allocator": false,
            "kv_participation": false,
            "concurrent_inference": true
        },
        "memory_behavior": {
            "planned_reporting": true,
            "live_reporting": true,
            "request_reporting": true,
            "synchronize_before_free": false
        },
        "priority": 0,
        "entrypoint": if native { "lib/libfake.so" } else { "bin/fake" },
        "installed_bytes": 1024,
        "files": {
            (if native { "lib/libfake.so" } else { "bin/fake" }): "1".repeat(64),
            "LICENSE": "2".repeat(64)
        },
        "licenses": [{ "name": "Apache-2.0", "path": "LICENSE" }]
    });
    if native {
        manifest["kv_mode"] = json!("native");
        manifest["memory_behavior"]["device_allocation"] = json!("none");
        manifest["accelerator_requirements"] = json!({
            "kind": accelerator,
            "execution_providers": [accelerator],
            "implicit_cpu_fallback": false
        });
        // A native pack for an accelerator allocates from the device pool.
        manifest["capabilities"]["governed_device_allocator"] = json!(accelerator != "cpu");
    }
    if accelerator == "cuda" {
        manifest["minimum_cuda"] = json!("12.0");
    }
    edit(&mut manifest);
    PackManifest::from_value(manifest).expect("a valid pack manifest")
}

/// A catalog of the given manifests. Every pack is "installed" in `root`.
struct ScriptedCatalog {
    packs: Vec<PackManifest>,
    root: PathBuf,
    ensured: Mutex<Vec<String>>,
}

impl ScriptedCatalog {
    fn new(packs: Vec<PackManifest>) -> Arc<Self> {
        Arc::new(Self {
            packs,
            root: PathBuf::from("/packs/installed"),
            ensured: Mutex::default(),
        })
    }
}

impl PackCatalog for ScriptedCatalog {
    fn candidates(&self) -> Result<Vec<PackManifest>, String> {
        Ok(self.packs.clone())
    }

    fn ensure(&self, selection: &PackSelection) -> Result<InstalledPack, String> {
        self.ensured.lock().unwrap().push(format!(
            "{}/{}",
            selection.pack_id(),
            selection.profile()
        ));
        Ok(InstalledPack {
            manifest: selection.manifest.clone(),
            root: self.root.clone(),
        })
    }
}

/// What a host was asked to build an engine for.
#[derive(Clone, Debug, PartialEq)]
struct Asked {
    pack: String,
    root: PathBuf,
    settings: Value,
    model: String,
    replica: (u32, u32),
    device_ids: Vec<usize>,
    tensor_parallel_size: usize,
    target_concurrency: usize,
}

/// A host of one execution mode whose engines only record what happens to
/// them.
struct ScriptedHost {
    mode: ExecutionMode,
    asked: Mutex<Vec<Asked>>,
    events: Arc<Mutex<Vec<&'static str>>>,
}

impl ScriptedHost {
    fn new(mode: ExecutionMode) -> Arc<Self> {
        Arc::new(Self {
            mode,
            asked: Mutex::default(),
            events: Arc::default(),
        })
    }

    fn events(&self) -> Vec<&'static str> {
        self.events.lock().unwrap().clone()
    }
}

#[async_trait::async_trait]
impl PackHost for ScriptedHost {
    fn execution_mode(&self) -> ExecutionMode {
        self.mode
    }

    fn spin_up(
        self: Arc<Self>,
        _resources: &RuntimeResources,
        replica: PackReplicaRequest<'_>,
    ) -> Result<Box<dyn Engine>, String> {
        self.asked.lock().unwrap().push(Asked {
            pack: format!(
                "{}/{}",
                replica.pack.manifest.backend, replica.pack.manifest.profile
            ),
            root: replica.pack.root.clone(),
            settings: Value::Object(replica.settings.as_object().clone()),
            model: replica.manifest.project_name.clone(),
            replica: (replica.model_id, replica.replica_id),
            device_ids: replica.device_ids.to_vec(),
            tensor_parallel_size: replica.tensor_parallel_size,
            target_concurrency: replica.target_concurrency,
        });
        Ok(Box::new(RecordingEngine {
            events: Arc::clone(&self.events),
            openai_wire: replica.pack.manifest.capabilities.openai_wire,
        }))
    }
}

struct RecordingEngine {
    events: Arc<Mutex<Vec<&'static str>>>,
    /// What the pack's manifest declares, as a host of managed packs
    /// answers for its engines.
    openai_wire: bool,
}

impl RecordingEngine {
    fn report() -> MemoryReport {
        MemoryReport {
            allocations: vec![MemoryAllocation {
                allocation_id: "weights".to_string(),
                domain: EngineMemoryDomain::Host,
                class: MemoryAllocationClass::PersistentWeights,
                source: MemoryAllocationSource::BackendManaged,
                bytes: 1024,
            }],
        }
    }
}

#[async_trait::async_trait]
impl Engine for RecordingEngine {
    fn planned_memory(&self, _path: &Path) -> Result<MemoryReport, EngineError> {
        self.events.lock().unwrap().push("plan");
        Ok(Self::report())
    }

    async fn load(&mut self, _path: &Path) -> Result<(), EngineError> {
        self.events.lock().unwrap().push("load");
        Ok(())
    }

    fn actual_memory(&self) -> MemoryReport {
        Self::report()
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        Ok(request.input.clone())
    }

    fn infer_stream(&self, request: &InferenceRequest) -> EngineStream {
        let output = request.input.clone();
        Box::pin(stream::once(async move { Ok(output) }))
    }

    fn unload(&mut self) {
        self.events.lock().unwrap().push("unload");
    }

    fn metrics(&self) -> EngineMetrics {
        EngineMetrics::default()
    }

    fn health_check(&self) -> Result<(), EngineError> {
        Ok(())
    }

    fn supports_openai_wire(&self) -> bool {
        self.openai_wire
    }
}

/// A `.aimod` package with `manifest` as its `metadata.json` and a small
/// model file under the name the manifest gives.
fn package(dir: &Path, manifest: Value) -> PathBuf {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let number = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let path = dir.join(format!("model-{number}.aimod"));
    write_package(
        &path,
        manifest,
        b"{\"kapsl_fake_model\": 1}",
        flate2::Compression::fast(),
    );
    path
}

/// [`package`] at `path`, with `data` as the model file.
fn write_package(path: &Path, manifest: Value, data: &[u8], compression: flate2::Compression) {
    let model_file = manifest["model_file"].as_str().unwrap().to_string();
    let encoder = flate2::write::GzEncoder::new(std::fs::File::create(path).unwrap(), compression);
    let mut builder = tar::Builder::new(encoder);
    for (name, data) in [
        ("metadata.json", serde_json::to_vec(&manifest).unwrap()),
        (model_file.as_str(), data.to_vec()),
    ] {
        let mut header = tar::Header::new_gnu();
        header.set_path(name).unwrap();
        header.set_size(data.len() as u64);
        header.set_mode(0o644);
        header.set_cksum();
        builder.append(&header, data.as_slice()).unwrap();
    }
    builder
        .into_inner()
        .unwrap()
        .finish()
        .unwrap()
        .flush()
        .unwrap();
}

/// The manifest of a model in the made-up format, with `serving` as its
/// `metadata.serving`.
fn fake_model(serving: Value) -> Value {
    json!({
        "project_name": "echo",
        "framework": "kapsl-fake",
        "version": "1.0.0",
        "created_at": "2026-12-13",
        "model_file": "fake-model.json",
        "format": "kapsl-fake",
        "model_type": "fake-echo",
        "task": "generate",
        "metadata": { "serving": serving },
    })
}

fn planner(
    device_info: &DeviceInfo,
    packs: Option<(Arc<ScriptedCatalog>, &str)>,
) -> ModelLoadPlanner {
    let planner = ModelLoadPlanner::new(
        Arc::new(device_info.clone()),
        ModelLoadDefaults {
            batch_size: 4,
            scheduler_queue_size: 8,
            scheduler_max_micro_batch: 1,
            scheduler_queue_delay_ms: 0,
            options: ModelLoadOptions::new("data-parallel", 1),
        },
    );
    match packs {
        Some((catalog, target)) => planner.with_pack_routing(PackRouting::new(
            catalog,
            BackendSelector::new(BackendTarget::from_triple(target).unwrap(), "0.3.3").unwrap(),
        )),
        None => planner,
    }
}

fn two_cpu_packs() -> Arc<ScriptedCatalog> {
    ScriptedCatalog::new(vec![
        pack("fake-managed", "managed", "cpu", |_| {}),
        pack("fake-native", "native", "cpu", |_| {}),
    ])
}

fn refusal(planner: &ModelLoadPlanner, model: &Path, options: Option<&ModelLoadOptions>) -> String {
    planner
        .prepare(MODEL_ID, MODEL_ID, 0, model, options)
        .err()
        .expect("the load is refused")
        .to_string()
}

#[test]
fn a_gguf_model_without_axes_reaches_its_pack_with_the_contract_it_was_chosen_for() {
    let dir = tempfile::tempdir().unwrap();
    let packs = ScriptedCatalog::new(vec![
        pack("fake-gguf", "native", "cpu", |manifest| {
            manifest["formats"] = json!(["gguf"]);
            manifest["model_types"] = json!(["causal-lm", "embedding"]);
            manifest["tasks"] = json!(["generate", "embed"]);
        }),
        pack("fake-onnx", "native", "cpu", |manifest| {
            manifest["formats"] = json!(["onnx"]);
            manifest["model_types"] = json!(["causal-lm", "opaque"]);
            manifest["tasks"] = json!(["generate", "forward"]);
        }),
    ]);
    let planner = planner(&host(0), Some((packs, "linux-x86_64-cpu")));
    let planned = |model: &Path| {
        let plan = planner.prepare(MODEL_ID, MODEL_ID, 0, model, None).unwrap();
        let manifest = plan.manifest();
        [&manifest.format, &manifest.model_type, &manifest.task].map(Clone::clone)
    };
    let legacy = |framework: &str, model_file: &str| {
        package(
            dir.path(),
            json!({
                "project_name": "legacy",
                "framework": framework,
                "version": "1.0.0",
                "created_at": "2026-12-28",
                "model_file": model_file,
                "format": null,
                "model_type": null,
                "task": null,
            }),
        )
    };
    let generates = ["gguf", "causal-lm", "generate"].map(|axis| Some(axis.to_string()));

    assert_eq!(planned(&legacy("gguf", "model.gguf")), generates);
    let model_file = dir.path().join("model.gguf");
    std::fs::write(&model_file, b"gguf").unwrap();
    assert_eq!(planned(&model_file), generates);

    // An ONNX package is passed on as it was built.
    for framework in ["onnx", "llm"] {
        let axes = planned(&legacy(framework, "model.onnx"));
        assert_eq!(axes, [None, None, None], "{framework}");
    }
}

#[test]
fn a_model_is_planned_on_the_pack_that_serves_it() {
    let dir = tempfile::tempdir().unwrap();
    let model = package(
        dir.path(),
        fake_model(json!({
            "backend": "fake-managed",
            "fake-managed": { "chunk_delay_ms": 20 },
            "fake-native": { "chunk_delay_ms": 1 },
        })),
    );
    let device_info = host(0);
    let planner = planner(&device_info, Some((two_cpu_packs(), "linux-x86_64-cpu")));

    let plan = planner
        .prepare(MODEL_ID, MODEL_ID, 0, &model, None)
        .unwrap();
    let route = plan.pack_route();
    assert_eq!(route.pack_name(), "fake-managed/cpu");
    assert_eq!(route.pack().execution_mode, ExecutionMode::Managed);
    assert_eq!(
        Value::Object(route.settings.as_object().clone()),
        json!({ "chunk_delay_ms": 20 })
    );
    assert!(
        route
            .decision
            .reason
            .starts_with("the package names backend `fake-managed`"),
        "{}",
        route.decision.reason
    );
    // A managed pack sizes its own threads.
    assert!(!plan.selects_cpu_provider());
    assert!(!plan.uses_managed_pack_kv());

    // A managed pack that takes its KV memory from the engine needs the KV
    // control plane.
    let takes_kv = ScriptedCatalog::new(vec![pack("fake-managed", "managed", "cpu", |manifest| {
        manifest["capabilities"]["kv_participation"] = json!(true);
    })]);
    let kv_plan = self::planner(&device_info, Some((takes_kv, "linux-x86_64-cpu")))
        .prepare(MODEL_ID, MODEL_ID, 0, &model, None)
        .unwrap();
    assert!(kv_plan.uses_managed_pack_kv());

    // The other pack by its name: an in-process pack on the CPU.
    let model = package(
        dir.path(),
        fake_model(json!({ "backend_pack": "fake-native" })),
    );
    let plan = planner
        .prepare(MODEL_ID, MODEL_ID, 0, &model, None)
        .unwrap();
    let route = plan.pack_route();
    assert_eq!(route.pack_name(), "fake-native/cpu");
    assert!(route.settings.is_empty());
    assert!(plan.selects_cpu_provider());

    // A requested `auto` undoes the package's choice. Two level packs serve
    // the model, and the engine does not guess.
    let auto =
        ModelLoadOptions::new("data-parallel", 1).with_serving_backend(Some(BackendRequest::Auto));
    let error = refusal(&planner, &model, Some(&auto));
    assert!(
        error.starts_with(
            "Backend selection rejected model 7 replica 0: backend selection is ambiguous"
        ),
        "{error}"
    );

    // A load request names any backend by its pack id, and the operator's
    // settings go on top of the ones the package holds for that pack.
    let named = ModelLoadOptions::new("data-parallel", 1)
        .with_serving_backend(Some(BackendRequest::parse("fake-managed").unwrap()))
        .with_pack_settings(vec![
            "stream_chunks=2".parse().unwrap(),
            "chunk_delay_ms=null".parse().unwrap(),
        ]);
    let plan = planner
        .prepare(MODEL_ID, MODEL_ID, 0, &model, Some(&named))
        .unwrap();
    let route = plan.pack_route();
    assert_eq!(route.pack_name(), "fake-managed/cpu");
    assert_eq!(
        Value::Object(route.settings.as_object().clone()),
        json!({ "stream_chunks": 2 })
    );
    assert!(
        route
            .decision
            .reason
            .starts_with("the load request names backend `fake-managed`"),
        "{}",
        route.decision.reason
    );

    // A backend no pack has is refused with the backends there are.
    let nobody = ModelLoadOptions::new("data-parallel", 1)
        .with_serving_backend(Some(BackendRequest::parse("nobody").unwrap()));
    let error = refusal(&planner, &model, Some(&nobody));
    assert!(
        error.starts_with(
            "Backend selection rejected model 7 replica 0: the load request names backend \
             `nobody`, but no backend pack has that id or alias"
        ),
        "{error}"
    );
}

#[test]
fn a_gguf_model_is_planned_on_the_pack_that_serves_it() {
    let dir = tempfile::tempdir().unwrap();
    // A pack for GGUF that is also named `llama_cpp`, as the llama.cpp pack
    // is: the backend of the 0.3.2 serving policy.
    let catalog = ScriptedCatalog::new(vec![pack("gguf-native", "native", "cpu", |manifest| {
        manifest["aliases"] = json!(["llama_cpp", "llama.cpp"]);
        manifest["formats"] = json!(["gguf"]);
        manifest["model_types"] = json!([]);
    })]);
    let device_info = host(0);
    let planner = planner(&device_info, Some((catalog, "linux-x86_64-cpu")));

    let raw = dir.path().join("model.gguf");
    std::fs::write(&raw, b"GGUF").unwrap();
    let plan = planner.prepare(MODEL_ID, MODEL_ID, 0, &raw, None).unwrap();
    assert_eq!(plan.pack_route().pack_name(), "gguf-native/cpu");
    for name in ["llama_cpp", "llama.cpp"] {
        let named = ModelLoadOptions::new("data-parallel", 1)
            .with_serving_backend(Some(BackendRequest::parse(name).unwrap()));
        let plan = planner
            .prepare(MODEL_ID, MODEL_ID, 0, &raw, Some(&named))
            .unwrap();
        assert_eq!(plan.pack_route().pack_name(), "gguf-native/cpu", "{name}");
    }

    // A model in another format that names it is refused by the pack's
    // manifest, which does not list that format.
    let model = package(dir.path(), fake_model(json!({ "backend": "llama_cpp" })));
    let error = refusal(&planner, &model, None);
    assert!(
        error.starts_with("Backend selection rejected model 7 replica 0:"),
        "{error}"
    );
}

#[test]
fn a_model_that_no_pack_serves_is_refused_with_the_reason() {
    let dir = tempfile::tempdir().unwrap();
    let device_info = host(0);
    let with_packs = planner(&device_info, Some((two_cpu_packs(), "linux-x86_64-cpu")));

    // A backend that no pack has.
    let model = package(dir.path(), fake_model(json!({ "backend": "nope" })));
    assert_eq!(
        refusal(&with_packs, &model, None),
        "Backend selection rejected model 7 replica 0: the package names backend `nope`, but no \
         backend pack has that id or alias; the backends are: fake-managed, fake-native"
    );

    // A file the model contract explains better than "no pack serves it".
    let mut pytorch = fake_model(json!({}));
    pytorch["framework"] = json!("pytorch");
    pytorch["model_file"] = json!("weights.bin");
    for axis in ["format", "model_type", "task"] {
        pytorch.as_object_mut().unwrap().remove(axis);
    }
    let model = package(dir.path(), pytorch);
    let error = refusal(&with_packs, &model, None);
    assert!(
        error.starts_with(
            "Model contract rejected model 7 replica 0: unsupported framework `pytorch`"
        ),
        "{error}"
    );

    // An engine that was given no packs has no backend for any model.
    let without_packs = planner(&device_info, None);
    let model = package(dir.path(), fake_model(json!({ "backend": "fake-managed" })));
    assert_eq!(
        refusal(&without_packs, &model, None),
        "Backend selection rejected model 7 replica 0: this engine has no backend packs to \
         serve model `echo`"
    );
}

#[test]
fn a_replica_reports_its_runtime_assets_and_model_axes() {
    let dir = tempfile::tempdir().unwrap();
    let device_info = host(0);
    let model = package(dir.path(), fake_model(json!({ "backend": "fake-native" })));
    let mut plan = planner(&device_info, Some((two_cpu_packs(), "linux-x86_64-cpu")))
        .prepare(MODEL_ID, MODEL_ID, 0, &model, None)
        .unwrap();
    plan.absolute_path = PathBuf::from("/source/model.aimod");
    plan.model_file_path = PathBuf::from("/cache/fake-model.json");

    let info = model_info_for_plan(&plan, ReplicaLoadRole::Primary, "cpu");

    assert_eq!(info.device, "cpu");
    assert_eq!(info.model_path, "/cache/fake-model.json");
    assert_eq!(info.format.as_deref(), Some("kapsl-fake"));
    assert_eq!(info.model_type.as_deref(), Some("fake-echo"));
    assert_eq!(info.task.as_deref(), Some("generate"));

    // A canonical Windows path is shown in its plain form.
    plan.model_file_path = PathBuf::from(r"\\?\F:\models\.kapsl-model-cache\1f3c\model.gguf");
    let info = model_info_for_plan(&plan, ReplicaLoadRole::Primary, "cpu");
    assert_eq!(
        info.model_path,
        r"F:\models\.kapsl-model-cache\1f3c\model.gguf"
    );
}

#[tokio::test]
async fn a_pipeline_load_is_refused_on_a_backend_pack() {
    let dir = tempfile::tempdir().unwrap();
    let device_info = host(0);
    let model = package(dir.path(), fake_model(json!({ "backend": "fake-native" })));
    let mut plan = planner(&device_info, Some((two_cpu_packs(), "linux-x86_64-cpu")))
        .prepare(MODEL_ID, MODEL_ID, 0, &model, None)
        .unwrap();
    plan.use_pipeline_backend = true;
    let resources = RuntimeResources::new(&device_info).unwrap();

    let refused = load_replica(
        plan,
        ReplicaLoadRole::Primary,
        &device_info,
        resources,
        &metrics(),
    )
    .await;

    let error = refused
        .err()
        .expect("backend packs have no pipeline executor");
    assert!(
        error.to_string().contains("multi-device pipeline executor"),
        "{error}"
    );
}

/// The bytes the memory authority holds for `owner`.
fn held(resources: &RuntimeResources, owner: crate::runtime::memory::MemoryOwner) -> usize {
    resources
        .memory()
        .snapshot()
        .rows
        .iter()
        .filter(|row| row.owner == owner)
        .map(|row| row.used_bytes())
        .sum()
}

fn metrics() -> kapsl_monitor::metrics::KapslMetrics {
    kapsl_monitor::metrics::KapslMetrics::new(&Arc::new(prometheus::Registry::new()))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_replica_is_loaded_on_the_host_of_its_pack() {
    let dir = tempfile::tempdir().unwrap();
    let model = package(
        dir.path(),
        fake_model(json!({
            "backend": "fake-managed",
            "fake-managed": { "chunk_delay_ms": 20 },
        })),
    );
    let device_info = host(0);
    let catalog = two_cpu_packs();
    let planner = planner(&device_info, Some((catalog.clone(), "linux-x86_64-cpu")));
    let resources = RuntimeResources::new(&device_info).unwrap();
    let managed = ScriptedHost::new(ExecutionMode::Managed);
    resources.install_pack_host(managed.clone()).unwrap();

    let plan = planner
        .prepare(MODEL_ID, MODEL_ID, 0, &model, None)
        .unwrap();
    let replica = load_replica(
        plan,
        ReplicaLoadRole::Primary,
        &device_info,
        resources.clone(),
        &metrics(),
    )
    .await
    .unwrap();

    assert_eq!(*catalog.ensured.lock().unwrap(), ["fake-managed/cpu"]);
    assert_eq!(
        *managed.asked.lock().unwrap(),
        [Asked {
            pack: "fake-managed/cpu".to_string(),
            root: PathBuf::from("/packs/installed"),
            settings: json!({ "chunk_delay_ms": 20 }),
            model: "echo".to_string(),
            replica: (MODEL_ID, 0),
            device_ids: vec![0],
            tensor_parallel_size: 1,
            target_concurrency: 4,
        }]
    );
    assert_eq!(managed.events(), ["plan", "load"]);
    assert_eq!(replica.model_info.device, "cpu");
    assert_eq!(replica.model_info.format.as_deref(), Some("kapsl-fake"));
    assert_eq!(replica.swap_handles.len(), 1);
    replica.swap_handles[0].health_check().unwrap();

    // The engine's memory was admitted for the model, and is given back with
    // the replica.
    let owner = crate::runtime::memory::MemoryOwner::new(MODEL_ID, 0);
    assert!(held(&resources, owner) > 0);
    drop(replica);
    // The scheduler's workers let go of the engine as they end. An engine
    // may be told to unload more than once.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while held(&resources, owner) > 0 && std::time::Instant::now() < deadline {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert_eq!(held(&resources, owner), 0);
    let events = managed.events();
    assert_eq!(events[..2], ["plan", "load"]);
    assert!(
        events.len() > 2 && events[2..].iter().all(|event| *event == "unload"),
        "{events:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_load_its_pack_cannot_serve_here_is_refused_before_an_engine_is_built() {
    let dir = tempfile::tempdir().unwrap();
    let device_info = host(0);
    let catalog = two_cpu_packs();
    let planner = planner(&device_info, Some((catalog.clone(), "linux-x86_64-cpu")));
    let native = ScriptedHost::new(ExecutionMode::Native);
    let resources = RuntimeResources::new(&device_info).unwrap();
    resources.install_pack_host(native.clone()).unwrap();
    let metrics = metrics();
    let load = |plan| {
        let resources = resources.clone();
        let (device_info, metrics) = (&device_info, &metrics);
        async move {
            load_replica(
                plan,
                ReplicaLoadRole::Primary,
                device_info,
                resources,
                metrics,
            )
            .await
            .err()
            .expect("the load is refused")
            .to_string()
        }
    };

    // No host of managed packs is installed.
    let managed = package(dir.path(), fake_model(json!({ "backend": "fake-managed" })));
    let plan = planner
        .prepare(MODEL_ID, MODEL_ID, 0, &managed, None)
        .unwrap();
    assert_eq!(
        load(plan).await,
        "backend pack fake-managed/cpu cannot run in a process of its own here: this engine has \
         no host for that placement"
    );

    let in_process = package(dir.path(), fake_model(json!({ "backend": "fake-native" })));
    let mut plan = planner
        .prepare(MODEL_ID, MODEL_ID, 0, &in_process, None)
        .unwrap();
    plan.use_pipeline_backend = true;
    assert_eq!(
        load(plan).await,
        "model `echo` asks for the multi-device pipeline executor, which backend pack \
         fake-native/cpu does not provide"
    );

    // A pack for an accelerator, planned for a host that has one, on a host
    // where placement finds none.
    let gpu = ScriptedCatalog::new(vec![pack("fake-native", "native", "cuda", |_| {})]);
    let gpu_info = host(1);
    let gpu_planner = self::planner(&gpu_info, Some((gpu.clone(), "linux-x86_64-cuda")));
    let plan = gpu_planner
        .prepare(MODEL_ID, MODEL_ID, 0, &in_process, None)
        .unwrap();
    assert_eq!(
        load(plan).await,
        "backend pack fake-native/cuda needs 1 CUDA device(s) for model 7, and placement \
         selected 0"
    );

    assert!(catalog.ensured.lock().unwrap().is_empty() && gpu.ensured.lock().unwrap().is_empty());
    assert!(native.asked.lock().unwrap().is_empty());
}

/// Load `model` on an engine that has a host for libraries and a host for
/// programs, and name the packs each was asked to spin up: first inside the
/// engine, then in a process.
async fn hosts_asked(
    planner: &ModelLoadPlanner,
    device_info: &DeviceInfo,
    model: &Path,
    options: Option<&ModelLoadOptions>,
) -> Result<(Vec<String>, Vec<String>), String> {
    let resources = RuntimeResources::new(device_info).unwrap();
    let native = ScriptedHost::new(ExecutionMode::Native);
    let managed = ScriptedHost::new(ExecutionMode::Managed);
    resources.install_pack_host(native.clone()).unwrap();
    resources.install_pack_host(managed.clone()).unwrap();
    let plan = planner
        .prepare(MODEL_ID, MODEL_ID, 0, model, options)
        .map_err(|error| error.to_string())?;
    load_replica(
        plan,
        ReplicaLoadRole::Primary,
        device_info,
        resources,
        &metrics(),
    )
    .await
    .map_err(|error| error.to_string())?;
    let packs = |host: &ScriptedHost| -> Vec<String> {
        let asked = host.asked.lock().unwrap();
        asked.iter().map(|asked| asked.pack.clone()).collect()
    };
    Ok((packs(&native), packs(&managed)))
}

#[test]
fn a_pack_in_a_container_image_runs_in_it() {
    let dir = tempfile::tempdir().unwrap();
    let device_info = host(0);
    let in_image = pack("fake-image", "managed", "cpu", |manifest| {
        manifest["container"] = json!({
            "image": format!("registry.example.com/fake@sha256:{}", "4".repeat(64)),
            "image_bytes": 1
        });
    });
    let catalog = ScriptedCatalog::new(vec![
        in_image,
        pack("fake-managed", "managed", "cpu", |_| {}),
    ]);
    let planner = planner(&device_info, Some((catalog, "linux-x86_64-cpu")));
    let package_of = |serving: Value| package(dir.path(), fake_model(serving));
    let asking =
        |placement| ModelLoadOptions::new("data-parallel", 1).with_placement(Some(placement));

    // Where the load names no placement, the pack runs in its image.
    let on_image = package_of(json!({ "backend": "fake-image" }));
    let plan = planner
        .prepare(MODEL_ID, MODEL_ID, 0, &on_image, None)
        .unwrap();
    assert_eq!(plan.runs_in(), Placement::Container);
    let plan = planner
        .prepare(
            MODEL_ID,
            MODEL_ID,
            0,
            &on_image,
            Some(&asking(Placement::Container)),
        )
        .unwrap();
    assert_eq!(plan.runs_in(), Placement::Container);

    // Its program is in the image, not on this system.
    assert_eq!(
        refusal(&planner, &on_image, Some(&asking(Placement::Process))),
        "Backend selection rejected model 7 replica 0: the package names backend `fake-image`, \
         which cannot run in a process of its own on linux-x86_64 (cpu); set the placement to \
         `container`"
    );

    // A pack that brings its program without an image runs in a process.
    let on_program = package_of(json!({ "backend": "fake-managed" }));
    let plan = planner
        .prepare(MODEL_ID, MODEL_ID, 0, &on_program, None)
        .unwrap();
    assert_eq!(plan.runs_in(), Placement::Process);
    assert_eq!(
        refusal(&planner, &on_program, Some(&asking(Placement::Container))),
        "Backend selection rejected model 7 replica 0: the package names backend \
         `fake-managed`, which cannot run in a container on linux-x86_64 (cpu); set the \
         placement to `process`"
    );
}

/// The placements a pack offers are the ones its load accepts.
#[test]
fn a_pack_offers_the_placements_its_load_accepts() {
    use crate::runtime::resources::pack_placements;

    // A library runs inside the engine, and in a process of its own when
    // nothing keeps it inside.
    let library = pack("fake-native", "native", "cpu", |_| {});
    assert_eq!(
        pack_placements(&library),
        [Placement::Native, Placement::Process]
    );
    // A library that takes the engine's device allocator stays inside.
    let inside = pack("fake-native", "native", "cuda", |_| {});
    assert_eq!(pack_placements(&inside), [Placement::Native]);
    // A program runs in a process, or in the image its manifest names.
    let program = pack("fake-managed", "managed", "cpu", |_| {});
    assert_eq!(pack_placements(&program), [Placement::Process]);
    let in_image = pack("fake-image", "managed", "cpu", |manifest| {
        manifest["container"] = json!({
            "image": format!("registry.example.com/fake@sha256:{}", "4".repeat(64)),
            "image_bytes": 1
        });
    });
    assert_eq!(pack_placements(&in_image), [Placement::Container]);

    for (pack, offered) in [
        (&library, [true, true, false]),
        (&program, [false, true, false]),
        (&in_image, [false, false, true]),
    ] {
        for (placement, offered) in Placement::ALL.into_iter().zip(offered) {
            assert_eq!(placement.check_pack(pack).is_ok(), offered, "{placement:?}");
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_replica_runs_where_its_load_asks() {
    let dir = tempfile::tempdir().unwrap();
    let device_info = host(0);
    let planner = planner(&device_info, Some((two_cpu_packs(), "linux-x86_64-cpu")));
    let package_of = |serving: Value| package(dir.path(), fake_model(serving));
    let asking =
        |placement| ModelLoadOptions::new("data-parallel", 1).with_placement(Some(placement));
    let library = vec!["fake-native/cpu".to_string()];
    let program = vec!["fake-managed/cpu".to_string()];
    let nothing = Vec::<String>::new();

    // A pack runs where it is made to run: one that brings a library inside
    // the engine, one that brings a program in a process.
    let on_library = package_of(json!({ "backend": "fake-native" }));
    assert_eq!(
        hosts_asked(&planner, &device_info, &on_library, None).await,
        Ok((library.clone(), nothing.clone()))
    );
    let on_program = package_of(json!({ "backend": "fake-managed" }));
    assert_eq!(
        hosts_asked(&planner, &device_info, &on_program, None).await,
        Ok((nothing.clone(), program.clone()))
    );

    // The package asks for a process: the host that starts processes spins
    // up the pack that brings a library.
    let apart = package_of(json!({ "backend": "fake-native", "placement": "process" }));
    assert_eq!(
        hosts_asked(&planner, &device_info, &apart, None).await,
        Ok((nothing.clone(), library.clone()))
    );

    // What the load asks stands over the package.
    assert_eq!(
        hosts_asked(
            &planner,
            &device_info,
            &apart,
            Some(&asking(Placement::Native))
        )
        .await,
        Ok((library.clone(), nothing.clone()))
    );
    assert_eq!(
        hosts_asked(
            &planner,
            &device_info,
            &on_library,
            Some(&asking(Placement::Process))
        )
        .await,
        Ok((nothing.clone(), library.clone()))
    );

    // A pack that brings a program has no library to load into the engine.
    let inside = package_of(json!({ "backend": "fake-managed", "placement": "native" }));
    assert_eq!(
        hosts_asked(&planner, &device_info, &inside, None)
            .await
            .unwrap_err(),
        "Backend selection rejected model 7 replica 0: the package names backend `fake-managed`, \
         which cannot run inside the engine on linux-x86_64 (cpu); set the placement to \
         `process`"
    );

    // A pack that names no container image does not run in a container.
    assert_eq!(
        hosts_asked(
            &planner,
            &device_info,
            &on_library,
            Some(&asking(Placement::Container))
        )
        .await
        .unwrap_err(),
        "Backend selection rejected model 7 replica 0: the package names backend `fake-native`, \
         which cannot run in a container on linux-x86_64 (cpu); set the placement to `native` \
         or `process`"
    );

    // A placement the engine does not know is refused with the ones it knows.
    let unknown = package_of(json!({ "backend": "fake-native", "placement": "vm" }));
    assert_eq!(
        refusal(&planner, &unknown, None),
        "Backend selection rejected model 7 replica 0: metadata.serving.placement: `vm` is not \
         a placement: expected `native`, `process` or `container`"
    );
}

#[test]
fn the_isolation_settings_place_a_library_in_a_process() {
    let library = pack("fake-native", "native", "cpu", |_| {});
    let program = pack("fake-managed", "managed", "cpu", |_| {});
    // A pack for an accelerator that takes the engine's allocator.
    let inside = pack("fake-native", "native", "cuda", |_| {});
    let place = |placement, isolation, pack: &PackManifest| {
        isolated_placement(placement, isolation, pack, "model 7 replica 0")
    };
    let process = Some(Placement::Process);

    // Without isolation the placement stays as the load or package named it.
    for placement in [None, Some(Placement::Native), process] {
        assert_eq!(
            place(placement, Isolation::Off, &library),
            Ok((placement, false))
        );
    }
    // With it, a library runs in a process of its own, and only without
    // `strict` may it still run inside the engine.
    assert_eq!(
        place(None, Isolation::Strict, &library),
        Ok((process, false))
    );
    assert_eq!(
        place(None, Isolation::Advisory, &library),
        Ok((process, true))
    );
    // A placement the load or package names stands, and a pack that brings
    // a program runs in a process already.
    for isolation in [Isolation::Advisory, Isolation::Strict] {
        for placement in [Some(Placement::Native), Some(Placement::Container)] {
            assert_eq!(
                place(placement, isolation, &library),
                Ok((placement, false))
            );
        }
        assert_eq!(place(None, isolation, &program), Ok((None, false)));
    }
    // A library that cannot leave the engine is refused under `strict`, and
    // runs inside the engine otherwise.
    assert_eq!(
        place(None, Isolation::Strict, &inside),
        Err(
            "it requires process isolation, but backend pack fake-native/cuda cannot run in a \
             process of its own: it takes its device memory from the engine's allocator, which \
             reaches a pack only inside the engine process"
                .to_string()
        )
    );
    assert_eq!(place(None, Isolation::Advisory, &inside), Ok((None, false)));
}

// The lock is held across the loads on purpose: the plans read the isolation
// variables, and no other test may set them meanwhile.
#[allow(clippy::await_holding_lock)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_package_that_requires_isolation_runs_in_a_process() {
    let _env = crate::runtime::config::test_env_lock();
    let dir = tempfile::tempdir().unwrap();
    let device_info = host(0);
    let planner = planner(&device_info, Some((two_cpu_packs(), "linux-x86_64-cpu")));
    let mut model = fake_model(json!({ "backend": "fake-native" }));
    model["metadata"]["llm"] = json!({ "isolate_process_strict": true });
    let isolated = package(dir.path(), model);
    let library = vec!["fake-native/cpu".to_string()];

    // The host that starts processes spins up the pack that brings a library.
    assert_eq!(
        hosts_asked(&planner, &device_info, &isolated, None).await,
        Ok((Vec::new(), library.clone()))
    );
    // A placement the load names stands over the isolation settings.
    let inside = ModelLoadOptions::new("data-parallel", 1).with_placement(Some(Placement::Native));
    assert_eq!(
        hosts_asked(&planner, &device_info, &isolated, Some(&inside)).await,
        Ok((library, Vec::new()))
    );
}

/// A host of programs that cannot start one.
struct BrokenProcessHost;

#[async_trait::async_trait]
impl PackHost for BrokenProcessHost {
    fn execution_mode(&self) -> ExecutionMode {
        ExecutionMode::Managed
    }

    fn spin_up(
        self: Arc<Self>,
        _resources: &RuntimeResources,
        _replica: PackReplicaRequest<'_>,
    ) -> Result<Box<dyn Engine>, String> {
        Err("the pack runner did not start".to_string())
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_replica_isolated_without_strict_runs_inside_when_no_process_starts() {
    let dir = tempfile::tempdir().unwrap();
    let device_info = host(0);
    let planner = planner(&device_info, Some((two_cpu_packs(), "linux-x86_64-cpu")));
    let model = package(dir.path(), fake_model(json!({ "backend": "fake-native" })));
    let (planner, device_info, model) = (&planner, &device_info, &model);
    // Load the library as process isolation plans it, with or without
    // `strict`, and say how many replicas the engine itself spun up.
    let load = |process_host: Option<Arc<dyn PackHost>>, may_drop: bool| async move {
        let resources = RuntimeResources::new(device_info).unwrap();
        let native = ScriptedHost::new(ExecutionMode::Native);
        resources.install_pack_host(native.clone()).unwrap();
        if let Some(process_host) = process_host {
            resources.install_pack_host(process_host).unwrap();
        }
        let mut plan = planner.prepare(MODEL_ID, MODEL_ID, 0, model, None).unwrap();
        plan.placement = Some(Placement::Process);
        plan.isolation_may_drop = may_drop;
        let loaded = load_replica(
            plan,
            ReplicaLoadRole::Primary,
            device_info,
            resources,
            &metrics(),
        )
        .await
        .map(|_| ())
        .map_err(|error| error.to_string());
        let inside = native.asked.lock().unwrap().len();
        (loaded, inside)
    };
    let broken = || -> Option<Arc<dyn PackHost>> { Some(Arc::new(BrokenProcessHost)) };

    // The process does not start, or this engine starts none: the replica
    // runs inside the engine.
    assert_eq!(load(broken(), true).await, (Ok(()), 1));
    assert_eq!(load(None, true).await, (Ok(()), 1));
    // Under `strict` the load fails instead.
    assert_eq!(
        load(broken(), false).await,
        (Err("the pack runner did not start".to_string()), 0)
    );
    assert_eq!(
        load(None, false).await,
        (
            Err(
                "backend pack fake-native/cpu cannot run in a process of its own here: this \
                 engine has no host for that placement"
                    .to_string()
            ),
            0
        )
    );
}

// With the device pool built in, the admission asks the CUDA driver, which a
// test host does not have.
#[cfg(not(feature = "gpu-device-pool"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_native_pack_for_an_accelerator_is_built_on_its_device() {
    let dir = tempfile::tempdir().unwrap();
    let device_info = host(1);
    // Its manifest takes the runtime's device allocator, as the contract
    // asks of a native pack for an accelerator.
    let catalog = ScriptedCatalog::new(vec![pack("fake-native", "native", "cuda", |_| {})]);
    let planner = planner(&device_info, Some((catalog.clone(), "linux-x86_64-cuda")));
    let resources = RuntimeResources::new(&device_info).unwrap();
    let native = ScriptedHost::new(ExecutionMode::Native);
    resources.install_pack_host(native.clone()).unwrap();
    let mut manifest = fake_model(json!({ "backend": "fake-native" }));
    manifest["hardware_requirements"] = json!({ "preferred_provider": "cuda" });
    let model = package(dir.path(), manifest);

    let plan = planner
        .prepare(MODEL_ID, MODEL_ID, 0, &model, None)
        .unwrap();
    // The engine is built and its memory plan is admitted. This host has
    // no CUDA memory authority, so the admission stops the load there.
    let loaded = load_replica(
        plan,
        ReplicaLoadRole::Primary,
        &device_info,
        resources.clone(),
        &metrics(),
    )
    .await;
    assert!(loaded.is_err());

    assert_eq!(*catalog.ensured.lock().unwrap(), ["fake-native/cuda"]);
    let asked = native.asked.lock().unwrap().clone();
    assert_eq!(asked.len(), 1);
    assert_eq!(asked[0].device_ids, [0]);
    assert_eq!(native.events()[0], "plan");
    assert!(!native.events().contains(&"load"));
}

#[test]
fn a_pack_for_an_accelerator_gets_its_devices_from_the_packages_placement() {
    let dir = tempfile::tempdir().unwrap();
    let device_info = host(4);
    let catalog = ScriptedCatalog::new(vec![
        pack("fake-managed", "managed", "cuda", |_| {}),
        pack("fake-native", "native", "cuda", |_| {}),
    ]);
    let planner = planner(&device_info, Some((catalog, "linux-x86_64-cuda")));
    let model_on = |backend: &str| {
        let mut manifest = fake_model(json!({ "backend": backend }));
        manifest["hardware_requirements"] =
            json!({ "preferred_provider": "cuda", "strategy": "pool" });
        package(dir.path(), manifest)
    };
    let place = |model: &Path, replica_id: u32, ranks: usize| {
        let options = ModelLoadOptions::new("tensor-parallel", ranks);
        let mut plan = planner
            .prepare(MODEL_ID, MODEL_ID, replica_id, model, Some(&options))
            .unwrap();
        // The topology a package may have is not the subject here.
        plan.worker_tp_degree = ranks;
        let role = if replica_id == 0 {
            ReplicaLoadRole::Primary
        } else {
            ReplicaLoadRole::Autoscaled
        };
        place_pack_replica(
            &plan,
            role,
            &device_info,
            plan.pack_route(),
            plan.replica_id,
        )
    };
    let cuda = |device_ids: &[usize]| PackPlacement {
        device_ids: device_ids.to_vec(),
        domains: device_ids
            .iter()
            .map(|&device_id| MemoryDomain::Cuda { device_id })
            .collect(),
        provider: "cuda",
    };

    // A managed pack runs its own ranks: one device each, and the next
    // replica takes the next group.
    let managed = model_on("fake-managed");
    assert_eq!(place(&managed, 0, 2).unwrap(), cuda(&[0, 1]));
    assert_eq!(place(&managed, 1, 2).unwrap(), cuda(&[2, 3]));
    assert_eq!(
        place(&managed, 0, 8).unwrap_err(),
        "backend pack fake-managed/cuda needs 8 CUDA device(s) for model 7, and placement \
         selected 4"
    );

    // A native pack runs a replica on one device.
    let native = model_on("fake-native");
    assert_eq!(place(&native, 0, 2).unwrap(), cuda(&[0]));
    assert_eq!(place(&native, 1, 2).unwrap(), cuda(&[1]));
}

/// A runtime that loads models on the packs of `catalog`, with a host of
/// managed packs installed.
fn runtime_on(
    device_info: &DeviceInfo,
    catalog: Arc<ScriptedCatalog>,
) -> (ModelRuntime, Arc<ModelLoadPlanner>, Arc<ModelManager>) {
    let planner = Arc::new(planner(device_info, Some((catalog, "linux-x86_64-cpu"))));
    let resources = RuntimeResources::new(device_info).unwrap();
    resources
        .install_pack_host(ScriptedHost::new(ExecutionMode::Managed))
        .unwrap();
    let models = ModelManager::new(Arc::new(kapsl_core::ModelRegistry::new()));
    let runtime = ModelRuntime::new(planner.clone(), resources, models.clone(), metrics());
    (runtime, planner, models)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_startup_model_records_its_unpacked_package_for_its_first_wake() {
    let dir = tempfile::tempdir().unwrap();
    let device_info = host(0);
    let catalog = ScriptedCatalog::new(vec![pack("fake-managed", "managed", "cpu", |_| {})]);
    let (runtime, planner, models) = runtime_on(&device_info, catalog);
    let model = package(dir.path(), fake_model(json!({ "backend": "fake-managed" })));

    let plan = planner
        .prepare(MODEL_ID, MODEL_ID, 0, &model, None)
        .unwrap();
    assert_eq!(plan.package_read(), PackageRead::Unpacked);
    assert!(models.unpacked_package(MODEL_ID).is_none());
    let (pool, handles) = runtime.load_prepared_model(plan).await.unwrap();
    models.install_loaded(MODEL_ID, model.clone(), pool, handles);

    let kept = models.unpacked_package(MODEL_ID);
    assert!(kept.is_some(), "the load recorded where it unpacked");
    let wake = planner
        .prepare_reusing(MODEL_ID, MODEL_ID, 0, &model, None, kept.as_ref())
        .unwrap();
    assert_eq!(wake.package_read(), PackageRead::Reused);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_runtime_knows_the_pack_that_serves_a_model_while_it_is_loaded() {
    let dir = tempfile::tempdir().unwrap();
    let device_info = host(0);
    let catalog = ScriptedCatalog::new(vec![
        pack("fake-managed", "managed", "cpu", |manifest| {
            manifest["capabilities"]["openai_wire"] = json!(true);
        }),
        pack("fake-plain", "managed", "cpu", |_| {}),
    ]);
    let (runtime, planner, models) = runtime_on(&device_info, catalog);
    let load = |model_id: u32, backend: &str| {
        let model = package(dir.path(), fake_model(json!({ "backend": backend })));
        let plan = planner
            .prepare(model_id, model_id, 0, &model, None)
            .unwrap();
        (model, plan)
    };

    assert!(models.serving_pack(MODEL_ID).is_none());
    assert!(!models.speaks_openai_wire(MODEL_ID));

    let (model, plan) = load(MODEL_ID, "fake-managed");
    let (pool, handles) = runtime.load_prepared_model(plan).await.unwrap();
    models.install_loaded(MODEL_ID, model, pool, handles);
    let serving = models.serving_pack(MODEL_ID).expect("a pack serves it");
    assert_eq!(
        (serving.backend.as_str(), serving.profile.as_str()),
        ("fake-managed", "cpu")
    );
    // The pack declares the OpenAI wire, and its engine answers for it
    // through the engine's own wrappers.
    assert!(models.speaks_openai_wire(MODEL_ID));

    let (model, plan) = load(MODEL_ID + 1, "fake-plain");
    let (pool, handles) = runtime.load_prepared_model(plan).await.unwrap();
    models.install_loaded(MODEL_ID + 1, model, pool, handles);
    assert_eq!(
        models.serving_pack(MODEL_ID + 1).unwrap().backend,
        "fake-plain"
    );
    assert!(!models.speaks_openai_wire(MODEL_ID + 1));

    // The record goes with the load.
    models.stop_runtime(MODEL_ID);
    assert!(models.serving_pack(MODEL_ID).is_none());
    assert!(!models.speaks_openai_wire(MODEL_ID));
    assert!(models.serving_pack(MODEL_ID + 1).is_some());
}

/// A replica asks for the backend its model was loaded with, not the
/// runtime's default.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_scale_up_replica_plans_with_its_models_load_options() {
    let dir = tempfile::tempdir().unwrap();
    let device_info = host(0);
    let (runtime, _, models) = runtime_on(&device_info, two_cpu_packs());
    let model = package(dir.path(), fake_model(json!({ "backend": "fake-managed" })));
    let plan_replica = |replica_id: u32| {
        runtime.plan_scale_up_replica(MODEL_ID, replica_id, 1000 + replica_id, &model)
    };

    let plan = plan_replica(1)
        .await
        .expect("a replica of a command-line model takes the runtime defaults");
    assert_eq!(plan.pack_route().pack_name(), "fake-managed/cpu");

    let asking_for = |backend: &str| {
        ModelLoadOptions::new("data-parallel", 1)
            .with_serving_backend(Some(BackendRequest::parse(backend).unwrap()))
    };
    models.remember_load_options(MODEL_ID, asking_for("fake-native"));
    let plan = plan_replica(2)
        .await
        .expect("a replica on the pack asked for");
    assert_eq!(plan.pack_route().pack_name(), "fake-native/cpu");

    models.remember_load_options(MODEL_ID, asking_for("nobody"));
    let error = plan_replica(3)
        .await
        .err()
        .expect("the replica must ask for that backend too")
        .to_string();
    assert!(error.contains("names backend `nobody`"), "{error}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_model_gets_no_more_replicas_than_its_pack_runs() {
    let dir = tempfile::tempdir().unwrap();
    let device_info = host(0);
    let catalog = ScriptedCatalog::new(vec![pack("fake-managed", "managed", "cpu", |manifest| {
        manifest["limits"] = json!({ "replicas": 2 });
    })]);
    let (runtime, planner, models) = runtime_on(&device_info, catalog);
    let model = package(dir.path(), fake_model(json!({ "backend": "fake-managed" })));

    let plan = planner
        .prepare(MODEL_ID, MODEL_ID, 0, &model, None)
        .unwrap();
    let (pool, handles) = runtime.load_prepared_model(plan).await.unwrap();
    models.install_loaded(MODEL_ID, model.clone(), pool.clone(), handles);

    // The second replica is within the pack's limit.
    let (scheduler, handle) = runtime
        .scale_up_model(MODEL_ID, 1, 1001, &model)
        .await
        .unwrap();
    pool.add_replica(1, scheduler);
    models.add_swap_handle(MODEL_ID, handle);

    let refused = match runtime.scale_up_model(MODEL_ID, 2, 1002, &model).await {
        Ok(_) => panic!("a third replica is past the pack's limit"),
        Err(error) => error.to_string(),
    };
    assert_eq!(
        refused,
        "backend pack fake-managed/cpu runs at most 2 replica(s) of a model, and model 7 has 2"
    );
    assert_eq!(pool.size(), 2);
}

#[test]
fn only_a_native_pack_on_an_accelerator_takes_the_device_pool() {
    let takes = |mode: &str, accelerator: &str| {
        takes_device_pool(&pack(&format!("fake-{mode}"), mode, accelerator, |_| {}))
    };
    assert!(takes("native", "cuda"));
    assert!(!takes("native", "cpu"));
    // A managed pack's backend runs in its own process.
    assert!(!takes("managed", "cuda"));

    // A native accelerator pack that allocates its device memory itself
    // takes nothing from the pool but its KV memory, when it takes that
    // from the engine.
    let owner = |kv_mode: &str, accelerator: &str| {
        pack("fake-native", "native", accelerator, |manifest| {
            manifest["kv_mode"] = json!(kv_mode);
            if accelerator != "cpu" {
                manifest["capabilities"]["governed_device_allocator"] = json!(false);
                manifest["memory_behavior"]["device_allocation"] = json!("backend");
            }
            if kv_mode == "shared_pool" {
                manifest["capabilities"]["kv_participation"] = json!(true);
                manifest["capabilities"]["concurrent_inference"] = json!(false);
            }
        })
    };
    assert!(!takes_device_pool(&owner("native", "cuda")));
    assert!(!takes_engine_kv(&owner("native", "cuda")));
    assert!(!takes_device_pool(&owner("shared_pool", "cuda")));
    assert!(takes_engine_kv(&owner("shared_pool", "cuda")));
    assert!(!takes_engine_kv(&owner("native", "cpu")));
    let managed = pack("fake-managed", "managed", "cuda", |_| {});
    assert!(!takes_engine_kv(&managed));

    // The pool refuses every allocation of a model it did not admit. A pack
    // that takes all its device memory from the pool is always admitted: the
    // ONNX pack plans host memory only. A pack that takes its KV from the
    // engine is admitted when its model has KV there.
    let governed = pack("fake-native", "native", "cuda", |_| {});
    let shared_kv = owner("shared_pool", "cuda");
    for elastic_kv in [false, true] {
        assert_eq!(pack_pool_use(&governed, elastic_kv), PoolUse::Always);
        for other in [&managed, &owner("native", "cuda"), &owner("native", "cpu")] {
            assert_eq!(pack_pool_use(other, elastic_kv), PoolUse::Never);
        }
    }
    assert_eq!(pack_pool_use(&shared_kv, false), PoolUse::AsPlanned);
    assert_eq!(pack_pool_use(&shared_kv, true), PoolUse::Never);
}

#[test]
fn only_a_governed_cuda_pack_and_a_model_without_kv_get_elastic_device_memory() {
    use std::time::Duration;

    let on = Some(KvLiveResize {
        // Settings of a KV pool: they mean nothing here.
        maximum_concurrency: Some(9),
        grow_utilization_percent: 50,
        shrink_idle: Duration::from_secs(5),
        ..KvLiveResize::default()
    });
    let model = |task: Option<&str>, model_type: &str| -> Manifest {
        let mut manifest = fake_model(json!({}));
        manifest["task"] = json!(task);
        manifest["model_type"] = json!(model_type);
        serde_json::from_value(manifest).unwrap()
    };
    let embedding = model(Some("embed"), "embedding");
    let settings = |values: Value| -> PackSettings {
        PackSettings::resolved(
            &pack("fake-native", "native", "cuda", |_| {}),
            values.as_object().unwrap().clone(),
        )
        .unwrap()
    };
    let three_runs = settings(json!({ "tuning": { "sessions": 3 } }));
    let limited = pack("fake-limited", "native", "cuda", |manifest| {
        manifest["concurrent_runs"] = json!({ "setting": "tuning.sessions", "default_maximum": 1 });
    });
    let elastic = |pack: &PackManifest, model: &Manifest, live_resize| {
        elastic_device_memory(pack, model, &three_runs, live_resize)
    };
    let policy = ElasticKvPolicy {
        shrink_idle: Duration::from_secs(5),
    };

    assert_eq!(
        elastic(&limited, &embedding, on),
        Some(ElasticDeviceMemory {
            max_runs: 3,
            policy,
            declared_by_package: false
        })
    );
    // The pack's own default when the settings do not set the number.
    assert_eq!(
        elastic_device_memory(&limited, &embedding, &settings(json!({})), on)
            .unwrap()
            .max_runs,
        1
    );
    // A pack that declares nothing may run every request.
    let other = pack("fake-native", "native", "cuda", |_| {});
    assert_eq!(
        elastic(&other, &embedding, on),
        Some(ElasticDeviceMemory {
            max_runs: usize::MAX,
            policy,
            declared_by_package: false
        })
    );

    // The package turned it off, or the device cannot hold elastic pools.
    assert_eq!(elastic(&limited, &embedding, None), None);
    // A model that generates text, whether its package says so or not.
    assert_eq!(
        elastic(&limited, &model(Some("generate"), "causal-lm"), on),
        None
    );
    assert_eq!(elastic(&limited, &model(None, "causal-lm"), on), None);
    // Packs whose device memory is not all from the runtime's allocator, or
    // is not only that of its runs, and TensorRT.
    for fixed in [
        pack("fake-limited", "native", "tensorrt", |_| {}),
        pack("fake-limited", "native", "cpu", |_| {}),
        pack("fake-managed", "managed", "cuda", |_| {}),
        pack("fake-limited", "native", "cuda", |manifest| {
            manifest["capabilities"]["kv_participation"] = json!(true);
        }),
        pack("fake-limited", "native", "cuda", |manifest| {
            manifest["capabilities"]["governed_device_allocator"] = json!(false);
            manifest["memory_behavior"]["device_allocation"] = json!("backend");
        }),
    ] {
        assert_eq!(elastic(&fixed, &embedding, on), None);
    }
}

/// A load whose package turns elastic memory on counts on the pools of its
/// pack host. This host makes none.
#[cfg(not(feature = "gpu-device-pool"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_load_with_elastic_memory_needs_the_pools_of_its_pack_host() {
    let dir = tempfile::tempdir().unwrap();
    let device_info = host(1);
    let catalog = ScriptedCatalog::new(vec![pack("onnx", "native", "cuda", |manifest| {
        manifest["tasks"] = json!(["generate", "embed"]);
    })]);
    let planner = planner(&device_info, Some((catalog, "linux-x86_64-cuda")));
    let resources = RuntimeResources::new(&device_info).unwrap();
    let native = ScriptedHost::new(ExecutionMode::Native);
    resources.install_pack_host(native.clone()).unwrap();
    let mut errors = Vec::new();
    for task in ["embed", "generate"] {
        let mut manifest = fake_model(json!({ "backend": "onnx", "kv": { "live_resize": true } }));
        manifest["task"] = json!(task);
        manifest["hardware_requirements"] = json!({ "preferred_provider": "cuda" });
        let model = package(dir.path(), manifest);
        let plan = planner
            .prepare(MODEL_ID, MODEL_ID, 0, &model, None)
            .unwrap();
        let loaded = load_replica(
            plan,
            ReplicaLoadRole::Primary,
            &device_info,
            resources.clone(),
            &metrics(),
        )
        .await;
        errors.push(loaded.err().expect("the load is refused").to_string());
    }
    let missing = "made no elastic device memory";
    assert!(errors[0].contains(missing), "{}", errors[0]);
    // A text model stays on the device pool, which this build does not have.
    assert!(!errors[1].contains(missing), "{}", errors[1]);
    assert!(!native.events().contains(&"load"));
}

/// At startup the device pool is sized for the packs that draw from it. A
/// pack that allocates its device memory itself keeps its estimate beside
/// the pool, and the pool is made for its KV unless that KV is elastic.
#[cfg(feature = "gpu-device-pool")]
#[test]
fn the_startup_pool_is_made_for_the_kv_a_pack_takes_from_the_engine() {
    use crate::runtime::model::load_plan::device_memory_bootstrap_plan;

    let dir = tempfile::tempdir().unwrap();
    let device_info = host(1);
    let estimate = json!({ "accelerator_bytes": 1000, "minimum_workspace_bytes": 500 });
    let catalog = ScriptedCatalog::new(vec![
        pack("fake-governed", "native", "cuda", |manifest| {
            manifest["memory"] = estimate.clone();
        }),
        pack("fake-owner", "native", "cuda", |manifest| {
            manifest["memory"] = estimate.clone();
            manifest["kv_mode"] = json!("shared_pool");
            manifest["capabilities"]["governed_device_allocator"] = json!(false);
            manifest["capabilities"]["kv_participation"] = json!(true);
            manifest["capabilities"]["concurrent_inference"] = json!(false);
            manifest["memory_behavior"]["device_allocation"] = json!("backend");
        }),
    ]);
    let planner = planner(&device_info, Some((catalog, "linux-x86_64-cuda")));
    let demand_on = |serving: Value, elastic_kv: bool| {
        let mut manifest = fake_model(serving);
        manifest["hardware_requirements"] =
            json!({ "preferred_provider": "cuda", "strategy": "pool" });
        let model = package(dir.path(), manifest);
        let plan = planner
            .prepare(MODEL_ID, MODEL_ID, 0, &model, None)
            .unwrap();
        device_memory_bootstrap_plan(std::iter::once(&plan), &device_info)
            .unwrap()
            .implicit_pool_demand(0, elastic_kv)
    };
    // On a device that cannot hold elastic pools.
    let demand = |serving: Value| demand_on(serving, false);
    let model_bytes = b"{\"kapsl_fake_model\": 1}".len();
    let bytes = 1000 + model_bytes + 500;

    assert_eq!(
        demand(json!({ "backend": "fake-governed" })),
        Some((bytes, 0))
    );
    assert_eq!(demand(json!({ "backend": "fake-owner" })), Some((0, bytes)));
    assert_eq!(
        demand(json!({ "backend": "fake-owner", "kv": { "live_resize": true } })),
        None
    );

    // Where the device can hold elastic pools, a pack's KV needs no device
    // pool unless the package turns them off. What a pack allocates from the
    // pool itself still does.
    assert_eq!(demand_on(json!({ "backend": "fake-owner" }), true), None);
    assert_eq!(
        demand_on(
            json!({ "backend": "fake-owner", "kv": { "live_resize": false } }),
            true
        ),
        Some((0, bytes))
    );
    assert_eq!(
        demand_on(json!({ "backend": "fake-governed" }), true),
        Some((bytes, 0))
    );
}

#[test]
fn a_packs_device_demand_follows_its_memory_estimate() {
    use crate::runtime::model::load_plan::pack_device_demand_bytes;
    use kapsl_pack_manifest::MemoryEstimate;

    const MIB: u64 = 1 << 20;
    // Nothing estimated: the weights alone.
    assert_eq!(
        pack_device_demand_bytes(&MemoryEstimate::default(), 100 * MIB, 4),
        100 * MIB
    );
    let estimate = MemoryEstimate {
        accelerator_bytes: Some(64 * MIB),
        workspace_weight_ppm: Some(250_000),
        minimum_workspace_bytes: Some(32 * MIB),
        ..MemoryEstimate::default()
    };
    // Fixed bytes, weights, and a quarter of the weights as workspace.
    assert_eq!(
        pack_device_demand_bytes(&estimate, 400 * MIB, 4),
        64 * MIB + 400 * MIB + 100 * MIB
    );
    // The workspace is never below the pack's minimum.
    assert_eq!(
        pack_device_demand_bytes(&estimate, 40 * MIB, 4),
        64 * MIB + 40 * MIB + 32 * MIB
    );
    // A pack whose runs share nothing has weights and workspace for each run,
    // and its fixed bytes once.
    let per_run = MemoryEstimate {
        per_run: true,
        ..estimate
    };
    assert_eq!(
        pack_device_demand_bytes(&per_run, 400 * MIB, 4),
        64 * MIB + 4 * (400 * MIB + 100 * MIB)
    );
    // A huge estimate saturates instead of wrapping.
    let huge = MemoryEstimate {
        accelerator_bytes: Some(u64::MAX),
        ..MemoryEstimate::default()
    };
    assert_eq!(pack_device_demand_bytes(&huge, MIB, 1), u64::MAX);
    assert_eq!(pack_device_demand_bytes(&per_run, u64::MAX, 4), u64::MAX);
}

/// Startup plans the memory of every run of a pack whose runs each have their
/// own weights and workspace. A pool for one run left four ONNX models short
/// of memory (0.3.3 beta GPU run, stage s09).
#[cfg(feature = "gpu-device-pool")]
#[test]
fn the_startup_pool_is_made_for_every_run_a_pack_declares() {
    use crate::runtime::model::load_plan::device_memory_bootstrap_plan;

    let dir = tempfile::tempdir().unwrap();
    let device_info = host(1);
    let estimate = json!({ "accelerator_bytes": 1000, "minimum_workspace_bytes": 500 });
    let schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "properties": { "tuning": { "type": "object" } }
    });
    let catalog = ScriptedCatalog::new(vec![
        pack("fake-per-run", "native", "cuda", |manifest| {
            manifest["model_types"] = json!(["fake-echo", "causal-lm"]);
            manifest["tasks"] = json!(["generate", "embed"]);
            manifest["memory"] = estimate.clone();
            manifest["memory"]["per_run"] = json!(true);
            manifest["concurrent_runs"] =
                json!({ "setting": "tuning.sessions", "default_maximum": 1 });
            manifest["settings_schema"] = schema.clone();
        }),
        pack("fake-governed", "native", "cuda", |manifest| {
            manifest["tasks"] = json!(["embed"]);
            manifest["memory"] = estimate.clone();
            manifest["settings_schema"] = schema.clone();
        }),
    ]);
    let planner = planner(&device_info, Some((catalog, "linux-x86_64-cuda")));
    let demand = |model_type: &str, task: Option<&str>, serving: Value| {
        let mut manifest = fake_model(serving);
        manifest["model_type"] = json!(model_type);
        manifest["task"] = json!(task);
        manifest["hardware_requirements"] =
            json!({ "preferred_provider": "cuda", "strategy": "pool" });
        let model = package(dir.path(), manifest);
        let plan = planner
            .prepare(MODEL_ID, MODEL_ID, 0, &model, None)
            .unwrap();
        device_memory_bootstrap_plan(std::iter::once(&plan), &device_info)
            .unwrap()
            .implicit_pool_demand(0, false)
    };
    let model_bytes = b"{\"kapsl_fake_model\": 1}".len();
    let per_run = model_bytes + 500;
    let four_runs = json!({ "tuning": { "sessions": 4 } });

    // The pack's default when the settings set no number, four when they do.
    let embed = |serving: Value| demand("fake-echo", Some("embed"), serving);
    let with_four_runs = || json!({ "backend": "fake-per-run", "fake-per-run": four_runs });
    assert_eq!(
        embed(json!({ "backend": "fake-per-run" })),
        Some((1000 + per_run, 0))
    );
    assert_eq!(embed(with_four_runs()), Some((1000 + 4 * per_run, 0)));
    // A model that generates text is loaded once, also when its package
    // names no task and the model type tells.
    for (model_type, task) in [("fake-echo", Some("generate")), ("causal-lm", None)] {
        assert_eq!(
            demand(model_type, task, with_four_runs()),
            Some((1000 + per_run, 0)),
            "{model_type} {task:?}"
        );
    }
    // A pack that declares no runs is planned once, whatever its settings say.
    assert_eq!(
        embed(json!({ "backend": "fake-governed", "fake-governed": four_runs })),
        Some((1000 + per_run, 0))
    );
}

/// The pool has room for the weights an ONNX graph keeps in files beside it,
/// and not only for the graph.
#[cfg(feature = "gpu-device-pool")]
#[test]
fn the_startup_pool_is_made_for_the_weights_beside_an_onnx_graph() {
    use crate::runtime::model::load_plan::device_memory_bootstrap_plan;
    use crate::runtime::model::ONNX_WITH_EXTERNAL_DATA;

    let dir = tempfile::tempdir().unwrap();
    let device_info = host(1);
    let catalog = ScriptedCatalog::new(vec![pack("fake-governed", "native", "cuda", |_| {})]);
    let planner = planner(&device_info, Some((catalog, "linux-x86_64-cuda")));
    let mut manifest = fake_model(json!({ "backend": "fake-governed" }));
    manifest["model_file"] = json!("model.onnx");
    manifest["hardware_requirements"] = json!({ "preferred_provider": "cuda", "strategy": "pool" });
    let graph = std::fs::read(ONNX_WITH_EXTERNAL_DATA).unwrap();
    let model = dir.path().join("model.aimod");
    write_package(&model, manifest, &graph, flate2::Compression::fast());

    let plan = planner
        .prepare(MODEL_ID, MODEL_ID, 0, &model, None)
        .unwrap();
    let demand = device_memory_bootstrap_plan(std::iter::once(&plan), &device_info)
        .unwrap()
        .implicit_pool_demand(0, false);
    assert_eq!(demand, Some((graph.len() + 1536, 0)));
}

/// A model with elastic device memory needs no device pool: it maps its own.
/// That is the default where the device can hold elastic pools.
#[cfg(feature = "gpu-device-pool")]
#[test]
fn the_startup_pool_is_not_made_for_a_model_with_elastic_device_memory() {
    use crate::runtime::model::load_plan::device_memory_bootstrap_plan;

    let dir = tempfile::tempdir().unwrap();
    let device_info = host(1);
    let catalog = ScriptedCatalog::new(vec![pack("fake-governed", "native", "cuda", |manifest| {
        manifest["tasks"] = json!(["generate", "embed"]);
    })]);
    let planner = planner(&device_info, Some((catalog, "linux-x86_64-cuda")));
    let demand = |task: &str, live_resize: Value, device_can: bool| {
        let mut manifest = fake_model(json!({
            "backend": "fake-governed",
            "kv": live_resize,
        }));
        manifest["task"] = json!(task);
        manifest["hardware_requirements"] =
            json!({ "preferred_provider": "cuda", "strategy": "pool" });
        let model = package(dir.path(), manifest);
        let plan = planner
            .prepare(MODEL_ID, MODEL_ID, 0, &model, None)
            .unwrap();
        device_memory_bootstrap_plan(std::iter::once(&plan), &device_info)
            .unwrap()
            .implicit_pool_demand(0, device_can)
    };
    let model_bytes = b"{\"kapsl_fake_model\": 1}".len();
    let pooled = Some((model_bytes, 0));
    let unset = || json!({});
    let set = |on: bool| json!({ "live_resize": on });

    assert_eq!(demand("embed", unset(), true), None);
    assert_eq!(demand("embed", unset(), false), pooled);
    // The package decides, whatever the device can do. A load that asks for
    // elastic memory fails where the device cannot give it.
    for device_can in [true, false] {
        assert_eq!(demand("embed", set(true), device_can), None);
        assert_eq!(demand("embed", set(false), device_can), pooled);
        // Text generation stays on the pool.
        assert_eq!(demand("generate", unset(), device_can), pooled);
        assert_eq!(demand("generate", set(true), device_can), pooled);
    }
}

#[test]
fn a_pack_without_the_setting_has_one_run_for_each_core_up_to_its_maximum() {
    use crate::runtime::config::logical_cpu_cores;
    use crate::runtime::model::load_plan::concurrent_runs;

    let runs = |declared: Value, values: Value| {
        let pack = pack("fake-native", "native", "cpu", |manifest| {
            if !declared.is_null() {
                manifest["concurrent_runs"] = declared;
            }
        });
        let settings = PackSettings::resolved(&pack, values.as_object().unwrap().clone()).unwrap();
        concurrent_runs(&pack, &settings)
    };
    let cores = logical_cpu_cores() as u64;
    let declared = json!({ "setting": "tuning.sessions", "default_maximum": 4 });
    assert_eq!(runs(declared.clone(), json!({})), Some(cores.min(4)));
    // Only the whole path names the setting.
    for unset in [
        json!({ "tuning": {} }),
        json!({ "sessions": 9 }),
        json!({ "tuning": 9 }),
    ] {
        assert_eq!(runs(declared.clone(), unset), Some(cores.min(4)));
    }
    // The setting may go past the default's maximum.
    let nine = json!({ "tuning": { "sessions": 9 } });
    assert_eq!(runs(declared, nine.clone()), Some(9));
    assert_eq!(
        runs(json!({ "default_maximum": 1_000_000 }), nine.clone()),
        Some(cores)
    );
    assert_eq!(runs(Value::Null, nine), None);
}

#[cfg(unix)]
#[test]
fn a_rewritten_archive_is_planned_from_a_fresh_unpack() {
    use crate::runtime::model::PackageRead;
    let dir = tempfile::tempdir().unwrap();
    let archive = dir.path().join("model.aimod");
    let manifest = fake_model(json!({ "backend": "fake-managed" }));
    let none = flate2::Compression::none();
    write_package(
        &archive,
        manifest.clone(),
        b"{\"kapsl_fake_model\": 1}",
        none,
    );
    let device_info = host(0);
    let planner = planner(&device_info, Some((two_cpu_packs(), "linux-x86_64-cpu")));

    let first = planner
        .prepare(MODEL_ID, MODEL_ID, 0, &archive, None)
        .unwrap();
    assert_eq!(first.package_read(), PackageRead::Unpacked);
    let kept = first
        .unpacked_package()
        .cloned()
        .expect("the package is kept");
    drop(first);
    let again = planner
        .prepare_reusing(MODEL_ID, MODEL_ID, 0, &archive, None, Some(&kept))
        .unwrap();
    assert_eq!(again.package_read(), PackageRead::Reused);
    drop(again);

    let modified = std::fs::metadata(&archive).unwrap().modified().unwrap();
    let length = std::fs::metadata(&archive).unwrap().len();
    write_package(&archive, manifest, b"{\"kapsl_fake_model\": 2}", none);
    std::fs::OpenOptions::new()
        .write(true)
        .open(&archive)
        .unwrap()
        .set_modified(modified)
        .unwrap();
    let metadata = std::fs::metadata(&archive).unwrap();
    assert_eq!(
        (metadata.len(), metadata.modified().unwrap()),
        (length, modified)
    );

    let rewritten = planner
        .prepare_reusing(MODEL_ID, MODEL_ID, 0, &archive, None, Some(&kept))
        .unwrap();
    assert_eq!(rewritten.package_read(), PackageRead::Unpacked);
}
