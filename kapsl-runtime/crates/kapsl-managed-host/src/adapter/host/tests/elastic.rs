//! A pack with elastic memory against the real test adapter: the engine
//! grows and shrinks the model's grant with what the adapter says about its
//! work.

use super::*;
use kapsl_engine_core::runtime::memory::{
    KvGrowthDemand, MemoryDomain as CoreMemoryDomain, MemoryOwner,
};

const KIB: usize = 1024;
const STEPS: [usize; 3] = [4 * KIB, 8 * KIB, 16 * KIB];
/// The model's weights in the test adapter.
const WEIGHTS: usize = 4096;
/// The name the reclaim planner knows the model's workspace by.
const TRIM_ID: &str = "kapsl-demo-7-2/memory/workspace";

/// An allocation shrinks only after a minute, so not within a test.
fn patient(_: &PackManifest) -> Option<ElasticPolicy> {
    Some(ElasticPolicy::default())
}

fn eager(_: &PackManifest) -> Option<ElasticPolicy> {
    Some(ElasticPolicy {
        shrink_idle: Duration::from_millis(200),
        ..ElasticPolicy::default()
    })
}

/// The elastic workspace of the fixture's model. The adapter reports the
/// demand that the test writes down.
struct Workspace {
    demand_file: PathBuf,
}

impl Workspace {
    fn new(fixture: &Fixture) -> Self {
        Self {
            demand_file: fixture.directory.path().join("workspace-demand.json"),
        }
    }

    fn settings(&self) -> Value {
        json!({
            "workspace_steps": STEPS,
            "workspace_demand_file": self.demand_file,
        })
    }

    /// Work arrives: what waits needs `required`, and the recent work could
    /// have used `wanted`.
    fn work(&self, required: usize, wanted: usize) {
        let written = self.demand_file.with_extension("new");
        let demand = json!({ "required": required, "wanted": wanted }).to_string();
        // Renamed into place, so the adapter never reads half of it.
        for _ in 0..100 {
            std::fs::write(&written, &demand).unwrap();
            if std::fs::rename(&written, &self.demand_file).is_ok() {
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        panic!("the demand could not be written");
    }
}

/// What the memory authority has charged for the replica. No test here
/// admits the model's plan, so this is what its elastic memory holds above
/// the plan.
fn charged(fixture: &Fixture) -> usize {
    let owner = MemoryOwner::new(MODEL, REPLICA);
    fixture
        .resources
        .memory()
        .snapshot()
        .rows
        .iter()
        .filter(|row| row.owner == owner)
        .map(|row| row.used_bytes())
        .sum()
}

fn host_bytes(report: &kapsl_engine_api::MemoryReport) -> usize {
    report.bytes_for_domain(&MemoryDomain::Host)
}

#[tokio::test]
async fn elastic_memory_grows_for_the_models_work_and_shrinks_when_it_is_idle() {
    let fixture = Fixture::elastic(eager);
    let workspace = Workspace::new(&fixture);
    let engine = fixture.serving(workspace.settings()).await;
    // The model is planned and loaded at the smallest step.
    let planned = engine.planned_memory(Path::new("model.onnx")).unwrap();
    assert_eq!(host_bytes(&planned), WEIGHTS + STEPS[0]);
    wait_until("the supervisor read the model's demand", || {
        fixture.host.model_has_live_resize_headroom(MODEL)
    });
    assert_eq!(charged(&fixture), 0);

    workspace.work(STEPS[1], STEPS[2]);
    wait_until("the workspace grew to its largest step", || {
        charged(&fixture) == STEPS[2] - STEPS[0]
    });
    wait_until("the model has no room to grow in place", || {
        !fixture.host.model_has_live_resize_headroom(MODEL)
    });
    // The runtime still sees the model's plan: the rest is charged above.
    assert_eq!(host_bytes(&engine.actual_memory()), WEIGHTS + STEPS[0]);

    workspace.work(STEPS[0], STEPS[0]);
    wait_until("the workspace shrank to its smallest step", || {
        charged(&fixture) == 0
    });
    assert_eq!(host_bytes(&engine.actual_memory()), WEIGHTS + STEPS[0]);
    // All of it on one adapter.
    assert_eq!(start_of(&*engine), 1);
    assert_eq!(fixture.restart_generation(), Some(0));
}

#[tokio::test]
async fn spare_elastic_memory_is_trimmed_through_the_adapter() {
    let fixture = Fixture::elastic(patient);
    let workspace = Workspace::new(&fixture);
    let engine = fixture.serving(workspace.settings()).await;
    assert!(fixture.host.kv_trim_candidates(MODEL).is_empty());

    workspace.work(STEPS[0], STEPS[2]);
    wait_until("the workspace grew", || {
        charged(&fixture) == STEPS[2] - STEPS[0]
    });
    // The work is over, and the workspace keeps its size for a while.
    workspace.work(STEPS[0], STEPS[0]);
    let candidate = loop {
        // None while the supervisor reads the demand.
        if let Some((replica_id, candidate)) = fixture.host.kv_trim_candidates(MODEL).pop() {
            assert_eq!(replica_id, REPLICA);
            break candidate;
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    assert_eq!(candidate.participant_id, TRIM_ID);
    assert_eq!(
        candidate.bytes,
        [(CoreMemoryDomain::Host, STEPS[2] - STEPS[0])]
    );
    assert!(fixture.host.has_kv_participant(TRIM_ID));
    assert!(!fixture.host.has_kv_participant("kapsl-demo-7-2"));

    let reached = fixture
        .host
        .trim_kv(
            TRIM_ID,
            candidate.target_block_count,
            Duration::from_secs(5),
        )
        .await;
    assert_eq!(reached, Ok(candidate.target_block_count));
    assert_eq!(charged(&fixture), 0);
    assert!(fixture.host.kv_trim_candidates(MODEL).is_empty());
    assert_eq!(host_bytes(&engine.actual_memory()), WEIGHTS + STEPS[0]);

    // A replica that is gone offers nothing.
    drop(engine);
    assert!(!fixture.host.has_kv_participant(TRIM_ID));
}

#[tokio::test]
async fn an_adapter_that_dies_over_a_grant_is_replaced_and_the_model_grows_again() {
    let fixture = Fixture::elastic(patient);
    let workspace = Workspace::new(&fixture);
    let mut settings = workspace.settings();
    settings["first_start"] = json!({ "exit_on_resize": true });
    workspace.work(STEPS[1], STEPS[1]);
    let mut engine = fixture.serving(settings).await;

    // The first adapter exits when it is sent the larger grant. What was
    // reserved for it is free once it is gone, and its successor loads the
    // model at the smallest step and is granted the growth.
    wait_until("the adapter was replaced", || {
        fixture.restart_generation() == Some(1)
    });
    wait_until("the model grew on its new adapter", || {
        engine.health_check().is_ok() && charged(&fixture) == STEPS[1] - STEPS[0]
    });
    assert_eq!(start_of(&*engine), 2);

    engine.unload();
    assert_eq!(charged(&fixture), 0);
}

#[tokio::test]
async fn an_adapter_that_refuses_a_grant_keeps_serving_and_nothing_stays_charged() {
    let fixture = Fixture::elastic(patient);
    let workspace = Workspace::new(&fixture);
    let mut settings = workspace.settings();
    settings["refuse_resize"] = json!(true);
    workspace.work(STEPS[1], STEPS[1]);
    let engine = fixture.serving(settings).await;

    wait_until("the supervisor read the model's demand", || {
        fixture.host.model_has_live_resize_headroom(MODEL)
    });
    // Several looks later the adapter still serves at its smallest step.
    std::thread::sleep(Duration::from_millis(200));
    assert!(engine.health_check().is_ok());
    assert_eq!(charged(&fixture), 0);
    assert_eq!(fixture.restart_generation(), Some(0));
    assert_eq!(engine.infer(&tensor(&[1, 2])).unwrap().data, [2, 1]);
}

#[tokio::test]
async fn a_growth_without_room_is_reported_to_the_runtime() {
    let fixture = Fixture::elastic(patient);
    let (sender, mut receiver) = tokio::sync::mpsc::channel(8);
    fixture.host.install_kv_growth_demand(sender);
    // A step no machine of the tests has room for.
    let huge = 1_usize << 40;
    let workspace = Workspace::new(&fixture);
    let mut settings = workspace.settings();
    settings["workspace_steps"] = json!([STEPS[0], huge]);
    workspace.work(huge, huge);
    let engine = fixture.serving(settings).await;

    let demand = tokio::time::timeout(Duration::from_secs(20), receiver.recv())
        .await
        .expect("the refused growth is reported")
        .unwrap();
    assert_eq!(
        demand,
        KvGrowthDemand {
            model_id: MODEL,
            bytes: vec![(CoreMemoryDomain::Host, huge - STEPS[0])],
        }
    );
    // The adapter heard of nothing and serves on.
    assert_eq!(charged(&fixture), 0);
    assert!(engine.health_check().is_ok());
}

#[tokio::test]
async fn a_pack_with_elastic_memory_has_to_declare_it() {
    // The host knows the pack as one with elastic memory, and its adapter
    // does not say so.
    let fixture = Fixture::build(|_| {}, |_| {}, quick(), false, patient);
    assert_eq!(
        create_error(&fixture, json!({})),
        "the adapter of fake-managed/cpu model 7 replica 2 does not match its signed manifest: \
         capability `elastic_memory` is false, the manifest says true"
    );
}
