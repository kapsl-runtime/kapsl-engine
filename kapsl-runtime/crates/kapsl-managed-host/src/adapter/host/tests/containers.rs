//! Packs whose adapter runs in a container, on the stand-in for `docker` of
//! the launcher's tests.

use super::super::super::container::cuda_device;
use super::super::super::container::tests::FakeDocker;
use super::*;

const IMAGE: &str = "registry.example.com/fake@sha256:\
                     4444444444444444444444444444444444444444444444444444444444444444";

/// The fixture's pack in a container, on a host that uses `docker`.
fn in_a_container(
    docker: &FakeDocker,
    supervision: Supervision,
    sign: impl FnOnce(&mut PackManifest),
) -> Fixture {
    container_fixture(docker, supervision, false, sign)
}

/// The same, on a host that is connected to a KV control plane or not.
fn container_fixture(
    docker: &FakeDocker,
    supervision: Supervision,
    kv: bool,
    sign: impl FnOnce(&mut PackManifest),
) -> Fixture {
    let mut fixture = Fixture::build(
        |manifest| {
            manifest.container = Some(Container {
                image: IMAGE.to_string(),
                image_bytes: 1,
                shm_bytes: None,
            });
            sign(manifest);
        },
        |_| {},
        supervision,
        kv,
        |_| None,
    );
    let host = Arc::get_mut(&mut fixture.host).unwrap();
    host.containers.docker = docker.docker();
    let package = fixture.directory.path().join("package");
    std::fs::create_dir(&package).unwrap();
    fixture.model_path = package.join("model.onnx");
    std::fs::write(&fixture.model_path, "model").unwrap();
    fixture
}

fn host_bytes(engine: &dyn Engine) -> usize {
    engine.actual_memory().bytes_for_domain(&MemoryDomain::Host)
}

#[tokio::test]
async fn a_model_is_served_from_the_packs_container() {
    let docker = FakeDocker::new();
    let fixture = in_a_container(&docker, Supervision::default(), |_| {});
    let engine = fixture.serving(json!({})).await;
    assert_eq!(engine.infer(&tensor(&[1, 2, 3])).unwrap().data, [3, 2, 1]);
    assert_eq!(docker.containers(), 1);

    let arguments = docker.created_with();
    let state_dir = fixture.directory.path().join("state");
    for value in [
        format!("ai.kapsl.state-dir={}", state_dir.display()),
        format!("ai.kapsl.engine-pid={}", std::process::id()),
        format!("ai.kapsl.model={MODEL}"),
        format!("ai.kapsl.replica={REPLICA}"),
        IMAGE.to_string(),
    ] {
        assert!(arguments.contains(&value), "{value}: {arguments:?}");
    }
    // The whole package is there, not only the model's file.
    let package = fixture.directory.path().join("package");
    let mount = format!(
        "type=bind,source={0},target={0},readonly",
        package.display()
    );
    assert!(arguments.contains(&mount), "{mount}: {arguments:?}");

    assert_eq!(tear_down_model(&fixture.host, MODEL), Ok(1));
    assert_eq!(docker.containers(), 0);
    assert!(engine.actual_memory().allocations.is_empty());
}

#[tokio::test]
async fn a_failed_adapter_is_replaced_by_one_in_a_new_container() {
    let docker = FakeDocker::new();
    let fixture = in_a_container(&docker, quick(), |_| {});
    let engine = fixture
        .serving(json!({ "first_start": { "exit_on_infer": true } }))
        .await;
    assert!(engine.infer(&tensor(&[1])).is_err());
    wait_until("the adapter is replaced", || {
        engine.infer(&tensor(&[1, 2])).is_ok()
    });
    assert_eq!(docker.containers(), 1);
}

#[tokio::test]
async fn the_memory_of_a_container_stays_charged_while_docker_lists_it() {
    let docker = FakeDocker::new();
    let fixture = in_a_container(&docker, Supervision::default(), |_| {});
    let engine = fixture.serving(json!({})).await;

    // For as long, the runtime knows the container as one of its own.
    let container = [format!("{:064x}", 1)];
    assert_eq!(fixture.host.container_ids(), container);
    docker.set("keeps", true);
    assert!(tear_down_model(&fixture.host, MODEL).is_err());
    assert_eq!(host_bytes(&*engine), 4096);
    assert_eq!(fixture.host.container_ids(), container);

    docker.set("keeps", false);
    assert_eq!(tear_down_model(&fixture.host, MODEL), Ok(1));
    assert_eq!(docker.containers(), 0);
    assert!(engine.actual_memory().allocations.is_empty());
    assert!(fixture.host.container_ids().is_empty());
}

#[test]
fn a_gpu_pack_does_not_start_on_a_gpu_without_a_known_uuid() {
    let docker = FakeDocker::new();
    let fixture = in_a_container(&docker, Supervision::default(), |manifest| {
        manifest.accelerator_profile = AcceleratorProfile::Cuda;
    });
    let error = Arc::clone(&fixture.host)
        .container_launcher(
            fixture.pack.manifest.container.as_ref().unwrap(),
            &PackReplicaRequest {
                pack: &fixture.pack,
                settings: &PackSettings::default(),
                kv: KvServing::default(),
                manifest: &package(),
                model_path: &fixture.model_path,
                model_id: MODEL,
                replica_id: REPLICA,
                device_ids: &[1],
                tensor_parallel_size: 1,
                target_concurrency: 1,
                metrics: &fixture.metrics,
            },
            None,
        )
        .err()
        .unwrap();
    assert!(error.contains("CUDA device 1"), "{error}");
    assert_eq!(docker.containers(), 0);
}

#[tokio::test]
async fn a_backend_in_a_container_can_take_its_kv_memory_from_the_engine() {
    let docker = FakeDocker::new();
    let mut fixture = container_fixture(&docker, Supervision::default(), true, |manifest| {
        manifest.capabilities.kv_participation = true;
        manifest.accelerator_profile = AcceleratorProfile::Cuda;
    });
    // The engine's GPUs 3 and 1 are the replica's, in that order.
    let host = Arc::get_mut(&mut fixture.host).unwrap();
    host.containers.devices = vec![cuda_device(1, "02"), cuda_device(3, "c1")];
    fixture.host.install_kv(kv_coordinator()).unwrap();

    let package = package();
    let mut engine = Arc::clone(&fixture.host)
        .spin_up(
            &fixture.resources,
            PackReplicaRequest {
                pack: &fixture.pack,
                settings: &PackSettings::default(),
                kv: KvServing::default(),
                manifest: &package,
                model_path: &fixture.model_path,
                model_id: MODEL,
                replica_id: REPLICA,
                device_ids: &[3, 1],
                tensor_parallel_size: 2,
                target_concurrency: 1,
                metrics: &fixture.metrics,
            },
        )
        .unwrap();
    engine.planned_memory(Path::new("model.onnx")).unwrap();
    engine.load(Path::new("model.onnx")).await.unwrap();

    // The container has the socket the connection names, and cannot write
    // to it.
    let socket = fixture.runtime_root().join("kv-control.sock");
    let mount = format!("type=bind,source={0},target={0},readonly", socket.display());
    let arguments = docker.created_with();
    assert!(arguments.contains(&mount), "{mount}: {arguments:?}");

    // The adapter numbers its GPUs from 0. The control plane knows only the
    // engine's ids, so the connection names the memory by those.
    let received = received_by(&*engine);
    assert_eq!(
        received["devices"],
        json!([
            { "kind": "cuda", "device_id": 0 },
            { "kind": "cuda", "device_id": 1 }
        ])
    );
    let connection = &received["kv_connection"];
    assert_eq!(
        connection["kapsl_control_endpoint"],
        format!("unix://{}", socket.display())
    );
    assert_eq!(
        connection["kapsl_memory_domains"],
        json!([
            { "kind": "cuda", "device_id": 3 },
            { "kind": "cuda", "device_id": 1 }
        ])
    );
    engine.unload();
}
