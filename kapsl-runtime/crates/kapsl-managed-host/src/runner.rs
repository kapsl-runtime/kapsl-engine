//! The adapter side of `kapsl-managed-v1` for a backend that is an engine in
//! this process.
//!
//! A managed pack brings a program that speaks the protocol. A pack whose
//! backend is a library brings none, so the engine is that program itself:
//! started as a process or in a container like any adapter, it builds the
//! library's engine and answers each command with the engine method of the
//! same name. The methods of the two transports are the same, so nothing is
//! translated but the transport.
//!
//! Every command but `describe`, `cancel` and `shutdown` is answered on a
//! thread of its own, so the command reader stays free for a cancel while a
//! request runs. Logs belong on standard error: standard output carries the
//! protocol.
//!
//! The host starts the runner with [`runner_arguments`] and leaves the
//! pack's signed manifest where they say. The runner describes the pack
//! with [`library_pack_descriptor`], which is also how the host knows
//! beforehand that a pack cannot leave the engine process.

use futures::StreamExt;
use kapsl_engine_api::{
    CancellationToken, Engine, EngineError, EngineModelInfo, InferenceRequest, MemoryReport,
};
use kapsl_managed_abi::{
    read_frame, write_frame, Admission, Capabilities, Command, Envelope, ErrorCode, Failure, Input,
    Method, Output, Request, Response, ResultItem,
};
use kapsl_pack_manifest::{AdapterAbi, ExecutionMode, KvMode, PackManifest};
use parking_lot::{Mutex, RwLock};
use std::collections::HashMap;
use std::ffi::OsString;
use std::io::{BufRead, Write};
use std::path::Path;
use std::sync::Arc;

/// What a [`RunnerBackend`] and the program around it are written with.
pub use kapsl_managed_abi::{
    Descriptor, Initialize, InstanceIdentity, MANAGED_BACKEND_PROTOCOL_VERSION,
};

/// The first argument of the engine's executable when it is started as the
/// runner of a library pack.
pub const RUNNER_COMMAND: &str = "pack-runner";
/// The argument that names the directory the pack is installed in.
pub const PACK_ROOT_ARGUMENT: &str = "--pack-root";
/// The argument that names the file with the pack's signed manifest.
pub const PACK_MANIFEST_ARGUMENT: &str = "--pack-manifest";
/// The name of that file in the directory of a replica.
pub const PACK_MANIFEST_FILE: &str = "pack-manifest.json";

/// What the engine's executable is given to run as the runner of the pack
/// installed at `pack_root`, whose signed manifest is the file
/// `pack_manifest`. The host adds the argument that names the protocol.
pub fn runner_arguments(pack_root: &Path, pack_manifest: &Path) -> Vec<OsString> {
    vec![
        RUNNER_COMMAND.into(),
        PACK_ROOT_ARGUMENT.into(),
        pack_root.into(),
        PACK_MANIFEST_ARGUMENT.into(),
        pack_manifest.into(),
    ]
}

/// Leave the signed manifest of a pack where its runner reads it.
pub fn write_pack_manifest(path: &Path, manifest: &PackManifest) -> Result<(), String> {
    let written = serde_json::to_vec(manifest)
        .map_err(|error| error.to_string())
        .and_then(|bytes| std::fs::write(path, bytes).map_err(|error| error.to_string()));
    written.map_err(|error| format!("write the pack's manifest to {}: {error}", path.display()))
}

/// The manifest the engine that started this runner left for it: the pack's
/// entry in the signed index, which that engine verified.
pub fn read_pack_manifest(path: &Path) -> Result<PackManifest, String> {
    let failed = |error: String| format!("read the pack's manifest {}: {error}", path.display());
    let bytes = std::fs::read(path).map_err(|error| failed(error.to_string()))?;
    let value = serde_json::from_slice(&bytes).map_err(|error| failed(error.to_string()))?;
    PackManifest::from_value(value).map_err(|error| failed(error.to_string()))
}

/// The standard output of this process, kept for the protocol alone. From
/// here on, what anything else in the process prints to standard output,
/// the pack's library included, goes to standard error, which the engine
/// that started the runner keeps as the replica's log.
///
/// On a system without file descriptors standard output stays shared, and a
/// library that prints to it breaks the connection.
pub fn protocol_output() -> std::io::Result<Box<dyn Write + Send>> {
    #[cfg(unix)]
    {
        use std::os::fd::FromRawFd;
        // SAFETY: descriptors 1 and 2 are the standard streams of this
        // process. `dup` returns a descriptor nothing else owns, which the
        // file takes over; `dup2` only repoints descriptor 1.
        unsafe {
            let kept = libc::dup(1);
            if kept < 0 {
                return Err(std::io::Error::last_os_error());
            }
            let output = std::fs::File::from_raw_fd(kept);
            if libc::dup2(2, 1) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(Box::new(output))
        }
    }
    #[cfg(not(unix))]
    {
        Ok(Box::new(std::io::stdout()))
    }
}

/// What the runner of a library pack says the pack is: the claims of its
/// signed manifest, in the words of an adapter.
///
/// An error says what keeps the pack inside the engine process. The
/// engine's KV pools cross the process boundary on Linux, through its KV
/// control plane; the device memory it lends through its allocator does
/// not.
pub fn library_pack_descriptor(manifest: &PackManifest) -> Result<Descriptor, String> {
    if manifest.execution_mode != ExecutionMode::Native
        || manifest.adapter_abi != AdapterAbi::KapslBackendV1
    {
        return Err("it does not bring a library".to_string());
    }
    let signed = &manifest.capabilities;
    let engine_kv = manifest.kv_mode == Some(KvMode::SharedPool);
    if engine_kv != signed.kv_participation {
        return Err(if engine_kv {
            "it takes its KV memory from the engine without taking part in the engine's KV \
             control plane, which hands that memory to another process"
        } else {
            "it takes part in the engine's KV control plane but keeps its own KV memory"
        }
        .to_string());
    }
    if engine_kv && !cfg!(target_os = "linux") {
        return Err(
            "it takes its KV memory from the engine, which hands it to another process only \
             on Linux"
                .to_string(),
        );
    }
    if signed.governed_device_allocator || signed.scoped_device_allocator {
        return Err(
            "it takes its device memory from the engine's allocator, which reaches a pack \
             only inside the engine process"
                .to_string(),
        );
    }
    if signed.openai_wire {
        return Err("it takes OpenAI requests unchanged, which the runner does not pass on".into());
    }
    let capabilities = Capabilities {
        batching: signed.batching,
        streaming: signed.streaming,
        cancellation: signed.cancellation,
        memory_reporting: signed.memory_reporting,
        concurrent_inference: signed.concurrent_inference,
        openai_wire: false,
        kv_participation: signed.kv_participation,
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
    let descriptor = Descriptor {
        schema_version: 1,
        protocol_version: MANAGED_BACKEND_PROTOCOL_VERSION,
        execution_mode: "managed".to_string(),
        backend: manifest.backend.clone(),
        profile: manifest.profile.clone(),
        pack_version: manifest.pack_version.clone(),
        formats: manifest.formats.clone(),
        model_types: manifest.model_types.clone(),
        tasks: manifest.tasks.clone(),
        capabilities,
        methods: methods.into_iter().collect(),
    };
    descriptor.validate()?;
    Ok(descriptor)
}

/// The backend a runner serves: what it says it is, and how its engine is
/// built.
pub trait RunnerBackend: Send + Sync + 'static {
    /// What the pack says about itself. The engine that started the runner
    /// checks it against the pack's signed manifest.
    fn descriptor(&self) -> Descriptor;

    /// Build the engine of the replica this process was started for, bound
    /// to its devices, the model package and the pack's settings. The model
    /// is not loaded.
    fn initialize(
        &self,
        owner: &InstanceIdentity,
        config: Initialize,
    ) -> Result<Box<dyn Engine>, String>;
}

/// Why [`serve`] returned.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RunnerEnd {
    /// The engine sent `shutdown`.
    Shutdown,
    /// The engine closed the runner's input.
    HostClosed,
    /// A frame could not be read.
    ProtocolError(String),
}

/// Serve the protocol on `reader` and `writer` until the engine shuts the
/// runner down or closes its input. Blocks the calling thread, which must
/// not be a worker of `runtime`.
///
/// `runtime` drives what the backend's engine does asynchronously: its
/// streams, and the watches of its cancellation tokens.
pub fn serve(
    backend: impl RunnerBackend,
    runtime: tokio::runtime::Handle,
    mut reader: impl BufRead,
    writer: impl Write + Send + 'static,
) -> RunnerEnd {
    let runner = Arc::new(Runner {
        backend: Box::new(backend),
        runtime,
        out: Mutex::new(Box::new(writer)),
        engine: RwLock::new(None),
        requests: Mutex::new(HashMap::new()),
    });
    // Freeing an engine may need the runtime as much as serving with it.
    let _runtime = runner.runtime.enter();
    let mut bound: Option<InstanceIdentity> = None;
    loop {
        let message = match read_frame::<Command>(&mut reader) {
            Ok(Some(message)) => message,
            Ok(None) => {
                runner.release();
                return RunnerEnd::HostClosed;
            }
            Err(error) => {
                runner.release();
                return RunnerEnd::ProtocolError(error.to_string());
            }
        };
        let Envelope {
            owner, id, body, ..
        } = message;
        // The first command binds the process to its replica.
        if *bound.get_or_insert_with(|| owner.clone()) != owner {
            runner.send(
                &owner,
                id,
                refused(
                    ErrorCode::InvalidArgument,
                    "this process belongs to another model, replica or instance",
                ),
            );
            continue;
        }
        if let Err(reason) = body.validate() {
            runner.send(&owner, id, refused(ErrorCode::InvalidArgument, reason));
            continue;
        }
        match body {
            Command::Describe => runner.send(
                &owner,
                id,
                Response::Descriptor {
                    descriptor: runner.backend.descriptor(),
                },
            ),
            Command::Cancel { request_ids } => {
                runner.cancel(&request_ids);
                runner.send(&owner, id, Response::Cancelled { request_ids });
            }
            Command::Shutdown => {
                runner.release();
                runner.send(&owner, id, Response::Ack);
                return RunnerEnd::Shutdown;
            }
            command => {
                let worker = Arc::clone(&runner);
                let spawned = std::thread::Builder::new()
                    .name(format!("kapsl-runner-{id}"))
                    .spawn({
                        let owner = owner.clone();
                        move || worker.answer(&owner, id, command)
                    });
                if let Err(error) = spawned {
                    runner.send(
                        &owner,
                        id,
                        refused(
                            ErrorCode::ResourceExhausted,
                            format!("the runner could not start a thread for the command: {error}"),
                        ),
                    );
                }
            }
        }
    }
}

fn failure(code: ErrorCode, message: impl Into<String>) -> Failure {
    Failure {
        code,
        message: message.into(),
    }
}

fn refused(code: ErrorCode, message: impl Into<String>) -> Response {
    Response::Error {
        error: failure(code, message),
    }
}

/// The protocol's failure for an engine error, with the engine's own words.
fn failure_of(error: EngineError) -> Failure {
    match error {
        EngineError::InvalidInput { message, .. } => failure(ErrorCode::InvalidArgument, message),
        EngineError::ResourceExhausted { message, .. }
        | EngineError::Overloaded { message, .. } => failure(ErrorCode::ResourceExhausted, message),
        EngineError::Cancelled { message } => failure(ErrorCode::Cancelled, message),
        EngineError::Backend { message, .. } => failure(ErrorCode::BackendError, message),
        EngineError::ModelNotLoaded => failure(ErrorCode::NotReady, "no model is loaded"),
        other => failure(ErrorCode::BackendError, other.to_string()),
    }
}

/// The tensor request of `request`. A backend that is an engine in this
/// process takes tensors only.
fn tensors(request: Request) -> Result<(u64, InferenceRequest), Failure> {
    match request.input {
        Input::Tensors(tensors) => Ok((request.request_id, tensors)),
        Input::OpenaiWire(_) => Err(failure(
            ErrorCode::Unsupported,
            "this pack takes tensor requests, not OpenAI wire requests",
        )),
    }
}

/// Refuse a model whose plan does not fit the grant it is loaded with.
fn check_grant(planned: &MemoryReport, admission: &Admission) -> Result<(), Failure> {
    for row in &planned.allocations {
        let needed = planned.bytes_for_domain(&row.domain);
        let admitted = admission.limits.bytes_for_domain(&row.domain);
        if needed > admitted {
            return Err(failure(
                ErrorCode::ResourceExhausted,
                format!(
                    "the model needs {needed} bytes of {:?} memory and its grant admits {admitted}",
                    row.domain
                ),
            ));
        }
    }
    Ok(())
}

struct Runner {
    backend: Box<dyn RunnerBackend>,
    runtime: tokio::runtime::Handle,
    /// Where whole frames are written, one at a time.
    out: Mutex<Box<dyn Write + Send>>,
    /// The engine of the replica, once the process is initialized. Requests
    /// and reports read it; loading and unloading wait for them.
    engine: RwLock<Option<Box<dyn Engine>>>,
    /// The requests being worked on, and how each is cancelled.
    requests: Mutex<HashMap<u64, CancellationToken>>,
}

/// A request that is being worked on. It leaves the runner's table when the
/// work ends, however it ends.
struct Working<'a> {
    runner: &'a Runner,
    request_ids: Vec<u64>,
}

impl Drop for Working<'_> {
    fn drop(&mut self) {
        let mut requests = self.runner.requests.lock();
        for request_id in &self.request_ids {
            requests.remove(request_id);
        }
    }
}

impl Runner {
    fn send(&self, owner: &InstanceIdentity, id: u64, response: Response) {
        let mut out = self.out.lock();
        let Err(error) = write_frame(&mut *out, &Envelope::new(owner.clone(), id, response)) else {
            return;
        };
        // An answer that does not fit a frame was not written. The engine
        // still gets an answer, so the command does not wait for its
        // deadline.
        log::error!("the runner could not write the answer to command {id}: {error}");
        let too_large = refused(
            ErrorCode::BackendError,
            format!("the answer could not be sent: {error}"),
        );
        if let Err(error) = write_frame(&mut *out, &Envelope::new(owner.clone(), id, too_large)) {
            log::error!("the runner could not report that to the engine: {error}");
        }
    }

    fn reply(&self, owner: &InstanceIdentity, id: u64, outcome: Result<Response, Failure>) {
        self.send(
            owner,
            id,
            outcome.unwrap_or_else(|error| Response::Error { error }),
        );
    }

    /// Start working on requests: each gets a token a `cancel` can reach.
    fn begin<'a>(&'a self, requests: &mut [(u64, InferenceRequest)]) -> Working<'a> {
        let mut table = self.requests.lock();
        for (request_id, request) in requests.iter_mut() {
            let token = CancellationToken::new();
            request.cancellation = Some(token.clone());
            table.insert(*request_id, token);
        }
        Working {
            runner: self,
            request_ids: requests.iter().map(|(request_id, _)| *request_id).collect(),
        }
    }

    /// Tell the engine to stop working on these requests. Each still ends
    /// with its own answer.
    fn cancel(&self, request_ids: &[u64]) {
        let requests = self.requests.lock();
        for request_id in request_ids {
            if let Some(token) = requests.get(request_id) {
                token.cancel();
            }
        }
    }

    /// Stop every request, wait for them and free the model and the engine.
    fn release(&self) {
        for token in self.requests.lock().values() {
            token.cancel();
        }
        if let Some(mut engine) = self.engine.write().take() {
            engine.unload();
        }
    }

    fn with_engine<T>(
        &self,
        call: impl FnOnce(&dyn Engine) -> Result<T, Failure>,
    ) -> Result<T, Failure> {
        match self.engine.read().as_deref() {
            Some(engine) => call(engine),
            None => Err(failure(ErrorCode::NotReady, "initialize the runner first")),
        }
    }

    fn with_engine_mut<T>(
        &self,
        call: impl FnOnce(&mut Box<dyn Engine>) -> Result<T, Failure>,
    ) -> Result<T, Failure> {
        match self.engine.write().as_mut() {
            Some(engine) => call(engine),
            None => Err(failure(ErrorCode::NotReady, "initialize the runner first")),
        }
    }

    /// Answer one command with the engine method of the same name.
    fn answer(&self, owner: &InstanceIdentity, id: u64, command: Command) {
        // What the engine spawns, such as the watch of a cancellation
        // token, runs on the runner's runtime.
        let _runtime = self.runtime.enter();
        let outcome = match command {
            Command::Initialize { config } => self.initialize(owner, config),
            Command::PlannedMemory { model_path } => self.with_engine(|engine| {
                engine
                    .planned_memory(Path::new(&model_path))
                    .map(|report| Response::Memory { report })
                    .map_err(failure_of)
            }),
            Command::Load {
                model_path,
                admission,
            } => self.load(Path::new(&model_path), &admission),
            Command::PlannedRequestMemory { request } => {
                tensors(request).and_then(|(_, request)| {
                    self.with_engine(|engine| {
                        Ok(Response::Memory {
                            report: engine.planned_request_memory(&request),
                        })
                    })
                })
            }
            Command::Infer { request, .. } => self.infer(request),
            Command::InferBatch { requests, .. } => self.infer_batch(requests),
            Command::InferStream { request, .. } => {
                return self.stream(owner, id, request);
            }
            Command::ActualMemory => self.with_engine(|engine| {
                Ok(Response::Memory {
                    report: engine.actual_memory(),
                })
            }),
            Command::Metrics => self.with_engine(|engine| {
                Ok(Response::Metrics {
                    metrics: engine.metrics(),
                })
            }),
            Command::ModelInfo => self.with_engine(|engine| {
                Ok(Response::ModelInfo {
                    model_info: engine.model_info().unwrap_or_else(no_model_info),
                })
            }),
            Command::BatchingPolicy => self.with_engine(|engine| {
                Ok(Response::BatchingPolicy {
                    policy: engine.batching_policy().into(),
                })
            }),
            Command::KvCapabilities => self.with_engine(|engine| {
                Ok(Response::KvCapabilities {
                    capabilities: engine.kv_capabilities(),
                })
            }),
            Command::KvTopology => self.with_engine(|engine| {
                engine
                    .kv_topology()
                    .map(|topology| Response::KvTopology { topology })
                    .ok_or_else(|| {
                        failure(
                            ErrorCode::Unsupported,
                            "the backend keeps the layout of its cache to itself",
                        )
                    })
            }),
            Command::Health => self.with_engine(|engine| {
                Ok(match engine.health_check() {
                    Ok(()) => Response::Health {
                        healthy: true,
                        details: "ok".to_string(),
                    },
                    Err(error) => Response::Health {
                        healthy: false,
                        details: error.to_string(),
                    },
                })
            }),
            Command::Unload => self.with_engine_mut(|engine| {
                engine.unload();
                Ok(Response::Ack)
            }),
            Command::MemoryDemand | Command::ResizeMemory { .. } => Err(failure(
                ErrorCode::Unsupported,
                "this pack has no elastic memory",
            )),
            // The command reader answers these itself.
            Command::Describe | Command::Cancel { .. } | Command::Shutdown => Err(failure(
                ErrorCode::InvalidArgument,
                "the command was not expected here",
            )),
        };
        self.reply(owner, id, outcome);
    }

    fn initialize(
        &self,
        owner: &InstanceIdentity,
        config: Initialize,
    ) -> Result<Response, Failure> {
        let mut engine = self.engine.write();
        if engine.is_some() {
            return Err(failure(ErrorCode::NotReady, "already initialized"));
        }
        *engine = Some(
            self.backend
                .initialize(owner, config)
                .map_err(|reason| failure(ErrorCode::InvalidArgument, reason))?,
        );
        Ok(Response::Ack)
    }

    /// Load the model inside the memory of `admission`.
    fn load(&self, model_path: &Path, admission: &Admission) -> Result<Response, Failure> {
        self.with_engine_mut(|engine| {
            let planned = engine.planned_memory(model_path).map_err(failure_of)?;
            check_grant(&planned, admission)?;
            self.runtime
                .block_on(engine.load(model_path))
                .map_err(failure_of)?;
            Ok(Response::Ack)
        })
    }

    fn infer(&self, request: Request) -> Result<Response, Failure> {
        let mut requests = [tensors(request)?];
        let _working = self.begin(&mut requests);
        let [(request_id, request)] = requests;
        self.with_engine(|engine| {
            let output = engine.infer(&request).map_err(failure_of)?;
            Ok(Response::Result {
                result: ResultItem {
                    request_id,
                    output: Output::Tensor(output),
                },
            })
        })
    }

    fn infer_batch(&self, requests: Vec<Request>) -> Result<Response, Failure> {
        let mut requests = requests
            .into_iter()
            .map(tensors)
            .collect::<Result<Vec<_>, _>>()?;
        let _working = self.begin(&mut requests);
        let (request_ids, requests): (Vec<u64>, Vec<InferenceRequest>) =
            requests.into_iter().unzip();
        self.with_engine(|engine| {
            let outputs = engine.infer_batch(&requests).map_err(failure_of)?;
            if outputs.len() != request_ids.len() {
                return Err(failure(
                    ErrorCode::BackendError,
                    format!(
                        "the backend answered {} request(s) of a batch of {}",
                        outputs.len(),
                        request_ids.len()
                    ),
                ));
            }
            Ok(Response::BatchResult {
                results: request_ids
                    .into_iter()
                    .zip(outputs)
                    .map(|(request_id, output)| ResultItem {
                        request_id,
                        output: Output::Tensor(output),
                    })
                    .collect(),
            })
        })
    }

    /// Send the chunks of one streamed request, then the end of the stream.
    fn stream(&self, owner: &InstanceIdentity, id: u64, request: Request) {
        let (request_id, request) = match tensors(request) {
            Ok(request) => request,
            Err(error) => return self.reply(owner, id, Err(error)),
        };
        let mut requests = [(request_id, request)];
        let _working = self.begin(&mut requests);
        let [(_, request)] = requests;
        let cancellation = request.cancellation.clone().unwrap_or_default();
        // The engine's lock is held to start the stream only: a stream that
        // runs does not keep the next request waiting behind an unload.
        let stream = match self.with_engine(|engine| Ok(engine.infer_stream(&request))) {
            Ok(stream) => stream,
            Err(error) => return self.reply(owner, id, Err(error)),
        };
        let mut next_sequence = 0_u64;
        let error = self.runtime.block_on(async {
            let mut stream = stream;
            let cancelled = cancellation.cancelled();
            tokio::pin!(cancelled);
            loop {
                let chunk = tokio::select! {
                    biased;
                    // A caller in the engine's own process leaves a stream by
                    // dropping it. The cancel does the same here, for an
                    // engine that does not watch its token.
                    () = &mut cancelled => {
                        return Some(failure(
                            ErrorCode::Cancelled,
                            "the request was cancelled",
                        ));
                    }
                    chunk = stream.next() => chunk,
                };
                match chunk {
                    Some(Ok(output)) => {
                        self.send(
                            owner,
                            id,
                            Response::StreamChunk {
                                request_id,
                                sequence: next_sequence,
                                output: Output::Tensor(output),
                            },
                        );
                        next_sequence += 1;
                    }
                    Some(Err(error)) => return Some(failure_of(error)),
                    None => return None,
                }
            }
        });
        self.send(
            owner,
            id,
            Response::StreamEnd {
                request_id,
                next_sequence,
                error,
            },
        );
    }
}

/// What a backend that says nothing about its model is described with.
fn no_model_info() -> EngineModelInfo {
    EngineModelInfo {
        input_names: Vec::new(),
        output_names: Vec::new(),
        input_shapes: Vec::new(),
        output_shapes: Vec::new(),
        input_dtypes: Vec::new(),
        output_dtypes: Vec::new(),
        framework: None,
        model_version: None,
        peak_concurrency: None,
    }
}
