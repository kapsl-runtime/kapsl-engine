//! The model runtime on a managed pack: the load planner chooses the pack
//! from its manifest, the runtime loads the model through this host, and the
//! lifecycle stops the adapter.

use super::*;
use kapsl_core::{EngineKind, ModelRegistry};
use kapsl_engine_core::runtime::model::load_plan::{
    BackendLoadTuning, BackendTuningProvider, ModelLoadDefaults, ModelLoadOptions, ModelLoadPlanner,
};
use kapsl_engine_core::runtime::model::{
    current_platform, BackendSelector, BackendTarget, ModelManager, ModelRuntime, PackCatalog,
    PackRouting, PackSelection,
};

struct NoTuning;

impl BackendTuningProvider for NoTuning {
    fn resolve(&self, _model_id: u32, _engine_kind: EngineKind) -> BackendLoadTuning {
        BackendLoadTuning::None
    }
}

/// A catalog of one pack that is already installed.
struct OnePack(InstalledPack);

impl PackCatalog for OnePack {
    fn candidates(&self) -> Result<Vec<PackManifest>, String> {
        Ok(vec![self.0.manifest.clone()])
    }

    fn ensure(&self, selection: &PackSelection) -> Result<InstalledPack, String> {
        assert_eq!(selection.manifest, self.0.manifest);
        Ok(self.0.clone())
    }
}

fn device_info() -> DeviceInfo {
    DeviceInfo {
        cpu_cores: 1,
        total_memory: 64 * 1024 * 1024,
        os_type: "test".to_string(),
        os_release: "test".to_string(),
        has_cuda: false,
        has_metal: false,
        has_rocm: false,
        has_directml: false,
        devices: Vec::new(),
    }
}

/// A model directory whose package names the pack by its alias and holds
/// settings for it.
fn model_directory(root: &Path) -> PathBuf {
    let directory = root.join("model");
    std::fs::create_dir_all(&directory).unwrap();
    std::fs::write(
        directory.join("model.onnx"),
        b"not read by the test adapter",
    )
    .unwrap();
    let package = json!({
        "project_name": "demo",
        "framework": "onnx",
        "version": "1.0",
        "created_at": "2026-12-13",
        "model_file": "model.onnx",
        "format": "onnx",
        "task": "forward",
        "metadata": {
            "serving": {
                "backend": "fake",
                "fake-managed": { "planned_bytes": 4096 }
            }
        }
    });
    std::fs::write(
        directory.join("metadata.json"),
        serde_json::to_vec(&package).unwrap(),
    )
    .unwrap();
    directory
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_model_runtime_serves_a_model_on_a_pack_it_knows_only_by_its_manifest() {
    let fixture = Fixture::with(|manifest| manifest.platform = current_platform(), |_| {});
    fixture
        .resources
        .install_pack_host(fixture.host.clone())
        .unwrap();
    let device_info = device_info();
    let planner = ModelLoadPlanner::new(
        Arc::new(device_info.clone()),
        ModelLoadDefaults {
            batch_size: 3,
            scheduler_queue_size: 8,
            scheduler_max_micro_batch: 1,
            scheduler_queue_delay_ms: 0,
            options: ModelLoadOptions::new("data-parallel", 1),
        },
        Arc::new(NoTuning),
    )
    .with_pack_routing(PackRouting::new(
        Arc::new(OnePack(fixture.pack.clone())),
        BackendSelector::new(BackendTarget::current(&device_info), "0.3.3").unwrap(),
    ));
    let runtime = Arc::new(ModelRuntime::new(
        Arc::new(planner),
        fixture.resources.clone(),
        ModelManager::new(Arc::new(ModelRegistry::new())),
        fixture.metrics.clone(),
    ));
    let model = model_directory(fixture.directory.path());

    let (pool, handles) = runtime
        .load_model_with_reclaim(MODEL, &model, &ModelLoadOptions::new("data-parallel", 1))
        .await
        .expect("the loader task ends")
        .expect("the model loads on the pack");

    // The adapter was started for the model, with the package's settings
    // and on the CPU, and it serves.
    let [engine] = handles.as_slice() else {
        panic!("one engine serves the replica, not {}", handles.len());
    };
    let info = engine
        .model_info()
        .expect("a loaded model describes itself");
    let received: Value = serde_json::from_str(info.model_version.as_deref().unwrap()).unwrap();
    assert_eq!(received["options"], json!({ "planned_bytes": 4096 }));
    assert_eq!(
        received["devices"],
        json!([{ "kind": "cpu", "device_id": 0 }])
    );
    assert_eq!(received["manifest"]["project_name"], "demo");
    assert_eq!(received["kv_connection"], Value::Null);
    // The test adapter answers with the input reversed.
    let answer = engine.infer(&tensor(&[1, 2, 3])).unwrap();
    assert_eq!(answer.data, [3, 2, 1]);
    let listed = runtime
        .models()
        .registry()
        .get(MODEL)
        .expect("the model is listed");
    assert_eq!(listed.device, "cpu");

    // The lifecycle stops a model's adapters through the hosts it was given.
    let stopped: usize = fixture
        .resources
        .pack_hosts()
        .iter()
        .map(|host| host.shutdown_model(MODEL).unwrap())
        .sum();
    assert_eq!(stopped, 1);
    let error = engine.infer(&tensor(&[1])).unwrap_err();
    assert!(error.to_string().contains("was stopped"), "{error}");
    drop((pool, handles));
}
