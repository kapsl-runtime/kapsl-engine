//! A managed adapter for the tests of the managed pack host.
//!
//! It speaks `kapsl-managed-v1` like a real pack's adapter and has no
//! backend behind it: a tensor comes back with its bytes reversed, a stream
//! sends one chunk per input byte, an OpenAI request is echoed. It describes
//! itself with the `descriptor.json` next to the path it was started by, so
//! a test decides what the pack claims, and takes its behavior from the
//! settings it is initialized with. It counts its starts in the directory it
//! runs in, so a test can give the first start of a replica other settings
//! than the starts after it.

use kapsl_engine_api::{
    BinaryTensorPacket, EngineMetrics, EngineModelInfo, KvBackendCapabilities,
    MemoryAllocationClass, MemoryDomain, MemoryReport, OpenAiWireResponse, OpenAiWireResponseHead,
};
use kapsl_managed_abi::{
    read_frame, write_frame, Admission, BatchingMode, BatchingPolicy, Command, Descriptor,
    ElasticAllocation, Envelope, ErrorCode, Failure, Initialize, Input, InstanceIdentity, Output,
    Request, Response, ResultItem,
};
use serde::Deserialize;
use std::collections::HashSet;
use std::io::{self, Write as _};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const PROTOCOL_ARGUMENT: &str = "--kapsl-managed-protocol=1";

/// The pack's settings. An unknown one is refused, as the contract asks.
#[derive(Clone, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct Settings {
    /// Host bytes the model needs. 4096 when unset.
    planned_bytes: Option<usize>,
    /// Makes `load` fail with this message.
    load_error: Option<String>,
    /// How long one inference takes.
    infer_delay_ms: u64,
    /// The pause before each chunk of a stream.
    chunk_delay_ms: u64,
    /// Makes `health` report this problem.
    unhealthy: Option<String>,
    /// Makes the process exit, without an answer, when asked to infer.
    exit_on_infer: bool,
    /// Makes `cancel` succeed without stopping anything.
    ignore_cancel: bool,
    /// The sizes the model's elastic workspace can have, ascending. The
    /// model has the workspace when the engine turned elastic memory on.
    workspace_steps: Vec<usize>,
    /// A JSON file with the steps `required` and `wanted` of the memory
    /// demand. Without the file both are the smallest step.
    workspace_demand_file: Option<PathBuf>,
    /// Makes `resize_memory` answer that it cannot follow the grant.
    refuse_resize: bool,
    /// Makes the process exit, without an answer, when asked to resize.
    exit_on_resize: bool,
}

/// The allocation id of the model's elastic workspace.
const WORKSPACE: &str = "workspace";

/// What a test wrote into `workspace_demand_file`.
#[derive(Deserialize)]
struct WorkspaceDemand {
    required: usize,
    wanted: usize,
}

/// The steps the waiting work needs and the recent work could have used, if
/// a test wrote them down.
fn workspace_demand(settings: &Settings) -> Option<WorkspaceDemand> {
    let written = std::fs::read(settings.workspace_demand_file.as_ref()?).ok()?;
    serde_json::from_slice(&written).ok()
}

/// The settings of this start: the pack's settings, with those under
/// `first_start` or `later_starts` on top.
fn settings_of_start(
    mut options: serde_json::Map<String, serde_json::Value>,
    start: u64,
) -> Result<Settings, String> {
    let mut only = |key: &str| match options.remove(key) {
        None => Ok(serde_json::Map::new()),
        Some(serde_json::Value::Object(settings)) => Ok(settings),
        Some(_) => Err(format!("`{key}` holds settings")),
    };
    let (first, later) = (only("first_start")?, only("later_starts")?);
    options.extend(if start == 1 { first } else { later });
    serde_json::from_value(serde_json::Value::Object(options)).map_err(|error| error.to_string())
}

/// Count this start in the directory the adapter runs in, which a replica
/// keeps for all its starts.
fn count_start() -> u64 {
    let counted = std::fs::read_to_string("starts")
        .ok()
        .and_then(|text| text.trim().parse::<u64>().ok())
        .unwrap_or(0);
    let start = counted + 1;
    if let Err(error) = std::fs::write("starts", start.to_string()) {
        eprintln!("managed test adapter: cannot count its start: {error}");
    }
    start
}

#[derive(Default)]
struct State {
    initialized: Option<(Settings, Initialize)>,
    loaded: bool,
    /// The step the model's elastic workspace has. Zero without one.
    workspace: usize,
    active: HashSet<u64>,
    cancelled: HashSet<u64>,
    peak_active: usize,
    served: u64,
}

/// Writes whole frames for one owner. Clones share standard output.
#[derive(Clone)]
struct Out {
    owner: InstanceIdentity,
    stdout: Arc<Mutex<io::Stdout>>,
}

impl Out {
    fn send(&self, id: u64, response: Response) {
        let mut stdout = self.stdout.lock().unwrap();
        if let Err(error) = write_frame(
            &mut *stdout,
            &Envelope::new(self.owner.clone(), id, response),
        ) {
            eprintln!("managed test adapter: cannot write an answer: {error}");
            std::process::exit(3);
        }
    }

    fn reply(&self, id: u64, outcome: Result<Response, Failure>) {
        self.send(
            id,
            outcome.unwrap_or_else(|error| Response::Error { error }),
        );
    }
}

fn failure(code: ErrorCode, message: impl Into<String>) -> Failure {
    Failure {
        code,
        message: message.into(),
    }
}

fn input_bytes(request: &Request) -> usize {
    match &request.input {
        Input::Tensors(request) => request.input.data.len(),
        Input::OpenaiWire(request) => request.body.len(),
    }
}

fn host_report(allocation_id: &str, class: MemoryAllocationClass, bytes: usize) -> MemoryReport {
    MemoryReport::single(allocation_id, MemoryDomain::Host, class, bytes)
}

/// What the model holds: its weights, and its elastic workspace of
/// `workspace` bytes if it has one.
fn model_report(settings: &Settings, workspace: usize) -> MemoryReport {
    let mut report = host_report(
        "weights",
        MemoryAllocationClass::PersistentWeights,
        Adapter::planned_bytes(settings),
    );
    if workspace != 0 {
        let row = host_report(
            WORKSPACE,
            MemoryAllocationClass::TransientWorkspace,
            workspace,
        );
        report.allocations.extend(row.allocations);
    }
    report
}

fn reversed(tensor: &BinaryTensorPacket) -> BinaryTensorPacket {
    let mut tensor = tensor.clone();
    tensor.data.reverse();
    tensor
}

/// Refuses a request whose grant does not cover what it needs.
fn check_grant(requests: &[&Request], admission: &Admission) -> Result<(), Failure> {
    let needed: usize = requests.iter().map(|request| input_bytes(request)).sum();
    let admitted = admission.limits.bytes_for_domain(&MemoryDomain::Host);
    if needed > admitted {
        return Err(failure(
            ErrorCode::ResourceExhausted,
            format!("the request needs {needed} bytes and its grant admits {admitted}"),
        ));
    }
    Ok(())
}

struct Adapter {
    descriptor: Descriptor,
    /// The first start of the replica is start 1.
    start: u64,
    state: Arc<Mutex<State>>,
}

impl Adapter {
    fn settings(&self) -> Result<Settings, Failure> {
        self.state
            .lock()
            .unwrap()
            .initialized
            .as_ref()
            .map(|(settings, _)| settings.clone())
            .ok_or_else(|| failure(ErrorCode::NotReady, "initialize the adapter first"))
    }

    fn loaded(&self) -> Result<Settings, Failure> {
        let settings = self.settings()?;
        if self.state.lock().unwrap().loaded {
            Ok(settings)
        } else {
            Err(failure(ErrorCode::NotReady, "no model is loaded"))
        }
    }

    fn planned_bytes(settings: &Settings) -> usize {
        settings.planned_bytes.unwrap_or(4096)
    }

    /// The smallest step of the model's elastic workspace. Zero for a model
    /// without one.
    fn smallest_workspace(settings: &Settings) -> usize {
        settings.workspace_steps.first().copied().unwrap_or(0)
    }

    /// Work on a request in a thread of its own, so the command reader stays
    /// free for a cancel. `work` gets a function that waits and says whether
    /// the request was cancelled meanwhile, and returns the last answer to
    /// command `id`, which is sent when the request is no longer active.
    fn start(
        &self,
        out: &Out,
        id: u64,
        request_id: u64,
        work: impl FnOnce(&dyn Fn(u64, Duration) -> bool) -> Response + Send + 'static,
    ) {
        let state = Arc::clone(&self.state);
        let out = out.clone();
        {
            let mut state = state.lock().unwrap();
            state.active.insert(request_id);
            state.peak_active = state.peak_active.max(state.active.len());
            state.served += 1;
        }
        std::thread::spawn(move || {
            let cancelled_after = |request_id: u64, delay: Duration| {
                let until = Instant::now() + delay;
                loop {
                    if state.lock().unwrap().cancelled.contains(&request_id) {
                        return true;
                    }
                    if Instant::now() >= until {
                        return false;
                    }
                    std::thread::sleep(Duration::from_millis(2));
                }
            };
            let last = work(&cancelled_after);
            state.lock().unwrap().active.remove(&request_id);
            out.send(id, last);
        });
    }

    fn handle(&self, out: &Out, id: u64, command: Command) {
        match command {
            Command::Describe => out.send(
                id,
                Response::Descriptor {
                    descriptor: self.descriptor.clone(),
                },
            ),
            Command::Initialize { config } => {
                let mut state = self.state.lock().unwrap();
                let outcome = if state.initialized.is_some() {
                    Err(failure(ErrorCode::NotReady, "already initialized"))
                } else {
                    settings_of_start(config.options.clone().into_iter().collect(), self.start)
                        .map_err(|error| {
                            failure(
                                ErrorCode::InvalidArgument,
                                format!("this pack does not have that setting: {error}"),
                            )
                        })
                        .map(|mut settings| {
                            if !config.elastic_memory {
                                // The model then has no elastic workspace.
                                settings.workspace_steps.clear();
                            }
                            state.initialized = Some((settings, config));
                            Response::Ack
                        })
                };
                drop(state);
                out.reply(id, outcome);
            }
            Command::PlannedMemory { .. } => out.reply(
                id,
                self.settings().map(|settings| Response::Memory {
                    report: model_report(&settings, Self::smallest_workspace(&settings)),
                }),
            ),
            Command::Load { admission, .. } => {
                let outcome = self.settings().and_then(|settings| {
                    if let Some(message) = settings.load_error {
                        return Err(failure(ErrorCode::BackendError, message));
                    }
                    let workspace = Self::smallest_workspace(&settings);
                    let needed = Self::planned_bytes(&settings) + workspace;
                    let admitted = admission.limits.bytes_for_domain(&MemoryDomain::Host);
                    if needed > admitted {
                        return Err(failure(
                            ErrorCode::ResourceExhausted,
                            format!(
                                "the model needs {needed} bytes and its grant admits {admitted}"
                            ),
                        ));
                    }
                    let mut state = self.state.lock().unwrap();
                    state.loaded = true;
                    state.workspace = workspace;
                    Ok(Response::Ack)
                });
                out.reply(id, outcome);
            }
            Command::PlannedRequestMemory { request } => out.reply(
                id,
                self.settings().map(|_| Response::Memory {
                    report: host_report(
                        "request",
                        MemoryAllocationClass::RequestTransient,
                        input_bytes(&request),
                    ),
                }),
            ),
            Command::Infer { request, admission } => {
                let settings = match self
                    .loaded()
                    .and_then(|settings| check_grant(&[&request], &admission).map(|()| settings))
                {
                    Ok(settings) => settings,
                    Err(error) => return out.reply(id, Err(error)),
                };
                if settings.exit_on_infer {
                    std::process::exit(9);
                }
                self.start(out, id, request.request_id, move |cancelled_after| {
                    let request_id = request.request_id;
                    let delay = Duration::from_millis(settings.infer_delay_ms);
                    if cancelled_after(request_id, delay) {
                        return Response::Error {
                            error: failure(ErrorCode::Cancelled, "the request was cancelled"),
                        };
                    }
                    let output = match &request.input {
                        Input::Tensors(request) => Output::Tensor(reversed(&request.input)),
                        Input::OpenaiWire(request) => Output::OpenaiWire(OpenAiWireResponse {
                            head: OpenAiWireResponseHead::new(200, Vec::new()).unwrap(),
                            body: request.body.clone(),
                        }),
                    };
                    Response::Result {
                        result: ResultItem { request_id, output },
                    }
                });
            }
            Command::InferBatch {
                requests,
                admission,
            } => {
                let all: Vec<&Request> = requests.iter().collect();
                if let Err(error) = self.loaded().and_then(|_| check_grant(&all, &admission)) {
                    return out.reply(id, Err(error));
                }
                let results = requests
                    .iter()
                    .map(|request| match &request.input {
                        Input::Tensors(tensors) => Ok(ResultItem {
                            request_id: request.request_id,
                            output: Output::Tensor(reversed(&tensors.input)),
                        }),
                        Input::OpenaiWire(_) => Err(failure(
                            ErrorCode::Unsupported,
                            "a batch holds tensor requests",
                        )),
                    })
                    .collect::<Result<Vec<_>, _>>();
                out.reply(id, results.map(|results| Response::BatchResult { results }));
            }
            Command::InferStream { request, admission } => {
                let settings = match self
                    .loaded()
                    .and_then(|settings| check_grant(&[&request], &admission).map(|()| settings))
                {
                    Ok(settings) => settings,
                    Err(error) => return out.reply(id, Err(error)),
                };
                let chunks = out.clone();
                self.start(out, id, request.request_id, move |cancelled_after| {
                    let request_id = request.request_id;
                    let outputs: Vec<Output> = match &request.input {
                        Input::Tensors(request) => request
                            .input
                            .data
                            .iter()
                            .map(|byte| {
                                let mut chunk = request.input.clone();
                                chunk.shape = vec![1];
                                chunk.data = vec![*byte];
                                Output::Tensor(chunk)
                            })
                            .collect(),
                        Input::OpenaiWire(request) => {
                            let (first, second) = request.body.split_at(request.body.len() / 2);
                            vec![
                                Output::OpenaiHead(
                                    OpenAiWireResponseHead::new(200, Vec::new()).unwrap(),
                                ),
                                Output::OpenaiChunk(first.to_vec()),
                                Output::OpenaiChunk(second.to_vec()),
                            ]
                        }
                    };
                    let delay = Duration::from_millis(settings.chunk_delay_ms);
                    let mut next_sequence = 0;
                    let mut error = None;
                    for output in outputs {
                        if cancelled_after(request_id, delay) {
                            error = Some(failure(ErrorCode::Cancelled, "the stream was cancelled"));
                            break;
                        }
                        chunks.send(
                            id,
                            Response::StreamChunk {
                                request_id,
                                sequence: next_sequence,
                                output,
                            },
                        );
                        next_sequence += 1;
                    }
                    Response::StreamEnd {
                        request_id,
                        next_sequence,
                        error,
                    }
                });
            }
            Command::Cancel { request_ids } => {
                let outcome = self.settings().map(|settings| {
                    if !settings.ignore_cancel {
                        self.state
                            .lock()
                            .unwrap()
                            .cancelled
                            .extend(request_ids.iter().copied());
                    }
                    Response::Cancelled { request_ids }
                });
                out.reply(id, outcome);
            }
            Command::ActualMemory => out.reply(
                id,
                self.settings().map(|settings| {
                    let state = self.state.lock().unwrap();
                    Response::Memory {
                        report: if state.loaded {
                            model_report(&settings, state.workspace)
                        } else {
                            MemoryReport::default()
                        },
                    }
                }),
            ),
            Command::Metrics => out.reply(
                id,
                self.settings().map(|_| {
                    let state = self.state.lock().unwrap();
                    Response::Metrics {
                        metrics: EngineMetrics {
                            batch_size: 1,
                            // The most requests that were ever worked on at
                            // the same time.
                            queue_depth: state.peak_active,
                            generated_tokens_total: state.served,
                            ..EngineMetrics::default()
                        },
                    }
                }),
            ),
            Command::ModelInfo => {
                let state = self.state.lock().unwrap();
                let outcome = match &state.initialized {
                    None => Err(failure(ErrorCode::NotReady, "initialize the adapter first")),
                    // The tests read what the engine initialized the adapter
                    // with out of the model's version.
                    Some((_, config)) => Ok(Response::ModelInfo {
                        model_info: EngineModelInfo {
                            input_names: vec!["input".to_string()],
                            output_names: vec!["output".to_string()],
                            input_shapes: vec![vec![-1]],
                            output_shapes: vec![vec![-1]],
                            input_dtypes: Vec::new(),
                            output_dtypes: Vec::new(),
                            framework: Some("managed-test".to_string()),
                            model_version: Some(
                                serde_json::json!({
                                    "devices": config.devices,
                                    "options": config.options,
                                    "manifest": config.manifest,
                                    "kv_connection": config.kv_connection,
                                    "working_directory": std::env::current_dir().ok(),
                                    "start": self.start,
                                })
                                .to_string(),
                            ),
                            peak_concurrency: None,
                        },
                    }),
                };
                drop(state);
                out.reply(id, outcome);
            }
            Command::BatchingPolicy => out.send(
                id,
                Response::BatchingPolicy {
                    policy: BatchingPolicy {
                        mode: BatchingMode::RequestCoalescing,
                        max_requests: 4,
                        queue_delay_ms: None,
                        max_batched_tokens: None,
                        supports_priority: false,
                    },
                },
            ),
            // A pack that says it takes part in the engine's KV memory runs
            // a pool of its own and keeps its layout to itself.
            Command::KvCapabilities if self.descriptor.capabilities.kv_participation => out.send(
                id,
                Response::KvCapabilities {
                    capabilities: KvBackendCapabilities::opaque_connected(),
                },
            ),
            Command::KvCapabilities | Command::KvTopology => out.reply(
                id,
                Err(failure(
                    ErrorCode::Unsupported,
                    "this pack has no KV report of that kind",
                )),
            ),
            Command::MemoryDemand => out.reply(
                id,
                self.settings().map(|settings| {
                    let state = self.state.lock().unwrap();
                    let smallest = Self::smallest_workspace(&settings);
                    let allocations = if state.loaded && smallest != 0 {
                        let demand = workspace_demand(&settings).unwrap_or(WorkspaceDemand {
                            required: smallest,
                            wanted: smallest,
                        });
                        vec![ElasticAllocation {
                            allocation_id: WORKSPACE.to_string(),
                            domain: MemoryDomain::Host,
                            steps: settings.workspace_steps.clone(),
                            held: state.workspace,
                            required: demand.required,
                            wanted: demand.wanted,
                        }]
                    } else {
                        Vec::new()
                    };
                    Response::MemoryDemand { allocations }
                }),
            ),
            Command::ResizeMemory { admission } => {
                let outcome = self.loaded().and_then(|settings| {
                    if settings.exit_on_resize {
                        std::process::exit(3);
                    }
                    if settings.refuse_resize {
                        return Err(failure(
                            ErrorCode::ResourceExhausted,
                            "the model cannot follow the grant",
                        ));
                    }
                    let granted = admission
                        .limits
                        .allocations
                        .iter()
                        .find(|row| row.allocation_id == WORKSPACE)
                        .map_or(0, |row| row.bytes);
                    // The model takes all its grant allows.
                    let held = settings
                        .workspace_steps
                        .iter()
                        .copied()
                        .filter(|step| *step <= granted)
                        .next_back();
                    let Some(held) = held else {
                        return Err(failure(
                            ErrorCode::ResourceExhausted,
                            format!("no step of the workspace fits into {granted} bytes"),
                        ));
                    };
                    self.state.lock().unwrap().workspace = held;
                    Ok(Response::Memory {
                        report: model_report(&settings, held),
                    })
                });
                out.reply(id, outcome);
            }
            Command::Health => out.reply(
                id,
                self.settings().map(|settings| Response::Health {
                    healthy: settings.unhealthy.is_none(),
                    details: settings.unhealthy.unwrap_or_else(|| "ok".to_string()),
                }),
            ),
            Command::Unload => {
                let outcome = self.loaded().map(|_| {
                    self.state.lock().unwrap().loaded = false;
                    Response::Ack
                });
                out.reply(id, outcome);
            }
            Command::Shutdown => out.send(id, Response::Ack),
        }
    }
}

fn main() -> ExitCode {
    let mut arguments = std::env::args_os();
    // The path the engine started the adapter by: the pack's entrypoint,
    // which a test may link to this executable.
    let entrypoint = arguments.next().map(std::path::PathBuf::from);
    if arguments.collect::<Vec<_>>() != [PROTOCOL_ARGUMENT] {
        eprintln!("usage: managed_test_adapter {PROTOCOL_ARGUMENT}");
        return ExitCode::from(2);
    }
    let descriptor = entrypoint
        .and_then(|entrypoint| Some(entrypoint.parent()?.join("descriptor.json")))
        .ok_or_else(|| "the adapter cannot find its pack".to_string())
        .and_then(|path| {
            let bytes = std::fs::read(&path)
                .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
            serde_json::from_slice::<Descriptor>(&bytes)
                .map_err(|error| format!("{} is not a descriptor: {error}", path.display()))
        });
    let descriptor = match descriptor {
        Ok(descriptor) => descriptor,
        Err(error) => {
            eprintln!("managed test adapter: {error}");
            return ExitCode::from(2);
        }
    };
    let start = count_start();
    eprintln!(
        "managed test adapter: started as {}/{}, start {start}",
        descriptor.backend, descriptor.profile
    );
    let adapter = Adapter {
        descriptor,
        start,
        state: Arc::default(),
    };
    let stdout = Arc::new(Mutex::new(io::stdout()));
    let mut owner: Option<InstanceIdentity> = None;
    let stdin = io::stdin();
    let mut reader = stdin.lock();
    loop {
        let message = match read_frame::<Command>(&mut reader) {
            Ok(Some(message)) => message,
            // The engine went away.
            Ok(None) => return ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("managed test adapter: protocol error: {error}");
                return ExitCode::from(4);
            }
        };
        // The first message binds the process to its owner.
        let out = Out {
            owner: message.owner.clone(),
            stdout: Arc::clone(&stdout),
        };
        if *owner.get_or_insert_with(|| message.owner.clone()) != message.owner {
            out.reply(
                message.id,
                Err(failure(
                    ErrorCode::InvalidArgument,
                    "this process belongs to another model, replica or instance",
                )),
            );
            continue;
        }
        if let Err(error) = message.body.validate() {
            out.reply(message.id, Err(failure(ErrorCode::InvalidArgument, error)));
            continue;
        }
        let shutdown = matches!(message.body, Command::Shutdown);
        adapter.handle(&out, message.id, message.body);
        if shutdown {
            let _ = io::stdout().flush();
            return ExitCode::SUCCESS;
        }
    }
}
