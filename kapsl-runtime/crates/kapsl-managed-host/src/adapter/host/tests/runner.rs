//! The runner against the host. `runner::serve` answers on a thread, over
//! pipes, what the host asks of an adapter process. The backend is an engine
//! in the test, as the engine of a library pack is one in the runner's
//! process.

use super::*;
use crate::runner::{serve, RunnerBackend, RunnerEnd};
use kapsl_engine_api::{
    EngineMetrics, EngineModelInfo, EngineStream, MemoryAllocationClass, MemoryReport,
};
use kapsl_managed_abi::InstanceIdentity;
use parking_lot::Mutex;
use std::io::BufReader;

/// What the model of the reversing engine takes.
const MODEL_BYTES: usize = 4096;

/// What the backend of a test saw.
#[derive(Default)]
struct Seen {
    initialized: Mutex<Vec<(InstanceIdentity, Initialize)>>,
    served: AtomicUsize,
    /// The requests the engine ended because they were cancelled.
    cancelled: AtomicUsize,
    unloads: AtomicUsize,
}

/// A backend whose engine reverses the bytes of a tensor. The pack's
/// settings slow it down or make it refuse.
#[derive(Clone)]
struct Reversing {
    descriptor: Descriptor,
    seen: Arc<Seen>,
}

impl RunnerBackend for Reversing {
    fn descriptor(&self) -> Descriptor {
        self.descriptor.clone()
    }

    fn initialize(
        &self,
        owner: &InstanceIdentity,
        config: Initialize,
    ) -> Result<Box<dyn Engine>, String> {
        let text = |name: &str| {
            config
                .options
                .get(name)
                .and_then(Value::as_str)
                .map(str::to_owned)
        };
        let milliseconds = |name: &str| {
            Duration::from_millis(
                config
                    .options
                    .get(name)
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
            )
        };
        if let Some(reason) = text("refuse") {
            return Err(reason);
        }
        let engine = ReversingEngine {
            seen: Arc::clone(&self.seen),
            loaded: false,
            load_error: text("load_error"),
            infer_delay: milliseconds("infer_delay_ms"),
            chunk_delay: milliseconds("chunk_delay_ms"),
        };
        self.seen.initialized.lock().push((owner.clone(), config));
        Ok(Box::new(engine))
    }
}

struct ReversingEngine {
    seen: Arc<Seen>,
    loaded: bool,
    load_error: Option<String>,
    /// How long a request takes. A request that is cancelled ends sooner.
    infer_delay: Duration,
    /// The pause before every chunk of a stream. A stream does not watch
    /// its request's cancellation.
    chunk_delay: Duration,
}

fn host_memory(allocation_id: &str, class: MemoryAllocationClass, bytes: usize) -> MemoryReport {
    MemoryReport::single(allocation_id, MemoryDomain::Host, class, bytes)
}

fn packet(bytes: &[u8]) -> BinaryTensorPacket {
    tensor(bytes).input
}

#[async_trait::async_trait]
impl Engine for ReversingEngine {
    fn planned_memory(&self, _model_path: &Path) -> Result<MemoryReport, EngineError> {
        Ok(host_memory(
            "weights",
            MemoryAllocationClass::PersistentWeights,
            MODEL_BYTES,
        ))
    }

    async fn load(&mut self, _model_path: &Path) -> Result<(), EngineError> {
        if let Some(reason) = &self.load_error {
            return Err(EngineError::backend(reason.clone()));
        }
        self.loaded = true;
        Ok(())
    }

    fn actual_memory(&self) -> MemoryReport {
        if self.loaded {
            host_memory(
                "weights",
                MemoryAllocationClass::PersistentWeights,
                MODEL_BYTES,
            )
        } else {
            MemoryReport::default()
        }
    }

    fn planned_request_memory(&self, request: &InferenceRequest) -> MemoryReport {
        host_memory(
            "request",
            MemoryAllocationClass::RequestTransient,
            request.input.data.len(),
        )
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        if !self.loaded {
            return Err(EngineError::ModelNotLoaded);
        }
        if request.input.data.first() == Some(&255) {
            return Err(EngineError::invalid_input("255 has no reverse"));
        }
        let started = Instant::now();
        while started.elapsed() < self.infer_delay {
            let cancelled = request
                .cancellation
                .as_ref()
                .is_some_and(CancellationToken::is_cancelled);
            if cancelled {
                self.seen.cancelled.fetch_add(1, Ordering::SeqCst);
                return Err(EngineError::cancelled("the reversal was cancelled"));
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        self.seen.served.fetch_add(1, Ordering::SeqCst);
        let mut bytes = request.input.data.clone();
        bytes.reverse();
        Ok(packet(&bytes))
    }

    fn max_batch(&self) -> usize {
        4
    }

    fn infer_stream(&self, request: &InferenceRequest) -> EngineStream {
        let delay = self.chunk_delay;
        Box::pin(
            futures::stream::iter(request.input.data.clone()).then(move |byte| async move {
                tokio::time::sleep(delay).await;
                Ok::<_, EngineError>(packet(&[byte]))
            }),
        )
    }

    fn unload(&mut self) {
        self.loaded = false;
        self.seen.unloads.fetch_add(1, Ordering::SeqCst);
    }

    fn metrics(&self) -> EngineMetrics {
        EngineMetrics {
            generated_tokens_total: self.seen.served.load(Ordering::SeqCst) as u64,
            ..EngineMetrics::default()
        }
    }

    fn model_info(&self) -> Option<EngineModelInfo> {
        Some(EngineModelInfo {
            input_names: vec!["input".to_string()],
            output_names: vec!["output".to_string()],
            input_shapes: vec![vec![-1]],
            output_shapes: vec![vec![-1]],
            input_dtypes: Vec::new(),
            output_dtypes: Vec::new(),
            framework: Some("reversing".to_string()),
            model_version: None,
            peak_concurrency: None,
        })
    }

    fn health_check(&self) -> Result<(), EngineError> {
        Ok(())
    }
}

/// Starts the runner on a thread for every adapter the host asks for, where
/// the engine would start itself as a process.
struct RunnerThreads {
    backend: Reversing,
    runtime: tokio::runtime::Handle,
    /// Why each runner returned, in the order they ended.
    ends: Arc<Mutex<Vec<RunnerEnd>>>,
}

struct RunnerThread {
    ended: Arc<AtomicBool>,
}

impl AdapterLauncher for RunnerThreads {
    fn launch(&self, _spec: &AdapterProcessSpec) -> io::Result<LaunchedAdapter> {
        let (runner_input, commands) = io::pipe()?;
        let (answers, runner_output) = io::pipe()?;
        let ended = Arc::new(AtomicBool::new(false));
        let (backend, runtime) = (self.backend.clone(), self.runtime.clone());
        let (ends, runner_ended) = (Arc::clone(&self.ends), Arc::clone(&ended));
        std::thread::Builder::new()
            .name("runner-under-test".to_string())
            .spawn(move || {
                let end = serve(
                    backend,
                    runtime,
                    BufReader::new(runner_input),
                    runner_output,
                );
                ends.lock().push(end);
                runner_ended.store(true, Ordering::SeqCst);
            })?;
        Ok(LaunchedAdapter {
            adapter: Box::new(RunnerThread { ended }),
            answers: Box::new(answers),
            commands: Box::new(commands),
        })
    }
}

impl RunningAdapter for RunnerThread {
    fn try_wait(&self) -> io::Result<Option<ExitStatus>> {
        Ok(self.ended.load(Ordering::SeqCst).then(ExitStatus::default))
    }

    /// A runner the host shut down returns by itself. One that has not
    /// within five seconds is not proven gone.
    fn stop(&self) -> bool {
        let started = Instant::now();
        while !self.ended.load(Ordering::SeqCst) && started.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(5));
        }
        self.ended.load(Ordering::SeqCst)
    }
}

/// The default pack, served by the runner around the reversing engine.
struct OnRunner {
    fixture: Fixture,
    seen: Arc<Seen>,
    ends: Arc<Mutex<Vec<RunnerEnd>>>,
}

impl OnRunner {
    /// The runner works on the runtime of the test that calls this.
    fn new() -> Self {
        // An engine in the runner's process takes tensors only.
        let mut fixture =
            Fixture::with(|manifest| manifest.capabilities.openai_wire = false, |_| {});
        let seen = Arc::new(Seen::default());
        let ends = Arc::new(Mutex::new(Vec::new()));
        Arc::get_mut(&mut fixture.host).unwrap().launcher = Arc::new(RunnerThreads {
            backend: Reversing {
                descriptor: descriptor_of(&fixture.pack.manifest),
                seen: Arc::clone(&seen),
            },
            runtime: tokio::runtime::Handle::current(),
            ends: Arc::clone(&ends),
        });
        Self {
            fixture,
            seen,
            ends,
        }
    }

    /// Wait until the runner of an adapter the host no longer wants has
    /// returned.
    fn wait_for_an_end(&self) {
        wait_until("the runner has returned", || !self.ends.lock().is_empty());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_engine_behind_the_runner_serves_like_an_adapter() {
    let on_runner = OnRunner::new();
    let fixture = &on_runner.fixture;
    let mut engine = fixture.create(json!({ "chunk_delay_ms": 0 })).unwrap();
    let model = Path::new("model.onnx");

    // The backend was given the replica it runs for and what the host gives
    // every adapter.
    {
        let initialized = on_runner.seen.initialized.lock();
        assert_eq!(initialized.len(), 1);
        let (owner, config) = &initialized[0];
        assert_eq!((owner.model_id, owner.replica_id), (MODEL, REPLICA));
        assert_eq!(config.backend, "fake-managed");
        assert_eq!(config.profile, "cpu");
        assert_eq!(config.options["chunk_delay_ms"], json!(0));
        assert_eq!(config.manifest["project_name"], "demo");
        assert_eq!(config.devices.len(), 1);
        assert_eq!(config.devices[0].kind, "cpu");
    }

    // The plan, the load and the reports are the engine's own.
    let planned = engine.planned_memory(model).unwrap();
    assert_eq!(planned.bytes_for_domain(&MemoryDomain::Host), MODEL_BYTES);
    assert!(engine.actual_memory().allocations.is_empty());
    engine.load(model).await.unwrap();
    assert_eq!(
        engine.actual_memory().bytes_for_domain(&MemoryDomain::Host),
        MODEL_BYTES
    );
    assert_eq!(
        engine.batching_policy().mode,
        BatchingMode::RequestCoalescing
    );
    assert_eq!(engine.max_batch(), 4);
    assert_eq!(
        engine.model_info().unwrap().framework.as_deref(),
        Some("reversing")
    );
    assert!(!engine.supports_openai_wire());
    engine.health_check().unwrap();

    // Requests: alone, under the runtime's admission, and as a batch.
    assert_eq!(engine.infer(&tensor(&[1, 2, 3])).unwrap().data, [3, 2, 1]);
    let admissions = Admissions::default();
    let request = tensor(&[4, 5, 6, 7]);
    let plan = engine.planned_request_memory(&request);
    assert_eq!(plan.bytes_for_domain(&MemoryDomain::Host), 4);
    let output = engine
        .infer_with_memory_admission(&request, admissions.admission())
        .unwrap();
    assert_eq!(output.data, [7, 6, 5, 4]);
    assert_eq!(admissions.counts(), (1, 1));
    let batch = engine
        .infer_batch(&[tensor(&[1, 2]), tensor(&[3, 4, 5])])
        .unwrap();
    assert_eq!(batch[0].data, [2, 1]);
    assert_eq!(batch[1].data, [5, 4, 3]);
    assert_eq!(engine.metrics().generated_tokens_total, 4);

    // What the engine refuses reaches the caller as the same kind of error.
    let error = engine.infer(&tensor(&[255])).unwrap_err();
    assert!(
        matches!(
            &error,
            EngineError::InvalidInput { message, .. } if message.contains("255 has no reverse")
        ),
        "{error:?}"
    );

    // The replica has the lifecycle of any adapter the host started. Torn
    // down, its model is unloaded and its runner has returned.
    let lifecycles = fixture.host.replica_lifecycles(MODEL);
    assert_eq!(lifecycles.len(), 1);
    assert_eq!(lifecycles[0].placement(), Placement::Process);
    assert_eq!(lifecycles[0].stage(), LifecycleStage::Ready);
    assert_eq!(tear_down_model(&fixture.host, MODEL), Ok(1));
    assert_eq!(lifecycles[0].stage(), LifecycleStage::Gone);
    assert_eq!(*on_runner.ends.lock(), [RunnerEnd::Shutdown]);
    assert!(on_runner.seen.unloads.load(Ordering::SeqCst) >= 1);
    assert!(engine.health_check().is_err());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_stream_behind_the_runner_ends_when_its_caller_leaves() {
    let on_runner = OnRunner::new();
    let engine = on_runner
        .fixture
        .serving(json!({ "chunk_delay_ms": 20 }))
        .await;

    let chunks: Vec<_> = engine.infer_stream(&tensor(&[1, 2, 3])).collect().await;
    let chunks: Vec<_> = chunks
        .into_iter()
        .map(|chunk| chunk.unwrap().data)
        .collect();
    assert_eq!(chunks, [[1], [2], [3]]);

    // Two hundred chunks would take four seconds, and the engine does not
    // watch the request's cancellation. The caller leaves after the first
    // chunk; the runner drops the engine's stream as a caller in the
    // engine's own process would, and the request's memory is free again.
    let admissions = Admissions::default();
    let mut stream =
        engine.infer_stream_with_memory_admission(&tensor(&[9; 200]), admissions.admission());
    assert_eq!(stream.next().await.unwrap().unwrap().data, [9]);
    assert_eq!(admissions.counts(), (1, 0));
    drop(stream);
    assert!(admissions.wait_released(Duration::from_secs(10)) < Duration::from_secs(3));

    // A request that is cancelled ends as a cancelled one.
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

    // The model still serves.
    assert_eq!(engine.infer(&tensor(&[1, 2])).unwrap().data, [2, 1]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_cancel_reaches_the_engine_behind_the_runner() {
    let on_runner = OnRunner::new();
    let engine = on_runner
        .fixture
        .serving(json!({ "infer_delay_ms": 30_000 }))
        .await;

    // The engine watches the token the runner gave the request, and ends
    // the request when the caller's cancel has crossed to it.
    let cancellation = CancellationToken::new();
    let mut request = tensor(&[1]);
    request.cancellation = Some(cancellation.clone());
    let started = Instant::now();
    let outcome = std::thread::scope(|scope| {
        scope.spawn(|| {
            std::thread::sleep(Duration::from_millis(100));
            cancellation.cancel();
        });
        engine.infer(&request)
    });
    assert!(
        matches!(outcome, Err(EngineError::Cancelled { .. })),
        "{outcome:?}"
    );
    assert!(started.elapsed() < Duration::from_secs(10));
    wait_until("the engine has ended the request", || {
        on_runner.seen.cancelled.load(Ordering::SeqCst) == 1
    });
    assert_eq!(on_runner.seen.served.load(Ordering::SeqCst), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn what_the_backend_refuses_is_the_reason_the_replica_does_not_start() {
    // No engine for the replica: the host has no adapter, and the runner
    // it started has returned.
    let on_runner = OnRunner::new();
    let error = create_error(&on_runner.fixture, json!({ "refuse": "no such device" }));
    assert!(
        error.contains("refused to initialize") && error.contains("no such device"),
        "{error}"
    );
    on_runner.wait_for_an_end();
    assert!(on_runner.seen.initialized.lock().is_empty());

    // A model the engine cannot load.
    let on_runner = OnRunner::new();
    let mut engine = on_runner
        .fixture
        .create(json!({ "load_error": "the weights are damaged" }))
        .unwrap();
    engine.planned_memory(Path::new("model.onnx")).unwrap();
    let error = engine
        .load(Path::new("model.onnx"))
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("the weights are damaged"), "{error}");
    assert!(engine.actual_memory().allocations.is_empty());
    drop(engine);
    on_runner.wait_for_an_end();
}
