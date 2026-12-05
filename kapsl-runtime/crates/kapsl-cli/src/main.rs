use base64::engine::general_purpose::URL_SAFE_NO_PAD as BASE64_URL_SAFE_NO_PAD;
use base64::Engine as _;
use clap::Parser;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use futures::StreamExt;
use infer_adapter::{default_request_adapter_registry, parse_inference_request_with_registry};
use kapsl_backends::BackendFactory;
use kapsl_communication::ipc::{IpcServer, TcpServer};
use kapsl_communication::shm::memory::ShmManager;
use kapsl_communication::shm::{SchedulerSnapshot, ShmServer};
use kapsl_communication::transport::TransportServer;
use kapsl_core::loader::Manifest;
use kapsl_core::{
    AutoScaler, EngineKind, ModelInfo, ModelRegistry, ModelStatus, PackageLoader, ScalingPolicy,
};
use kapsl_engine_api::{
    BatchingPolicy, BinaryTensorPacket, Engine, EngineError, EngineHandle, EngineMetrics,
    EngineModelInfo, InferenceRequest, TensorDtype,
};
use kapsl_hal::device::DeviceInfo;
use kapsl_llm::block_manager::{new_shared_allocator, SharedBlockAllocator};
use kapsl_llm::global_scheduler::{EngineHandle as KvEngineHandle, GlobalKvScheduler};
use kapsl_llm::llm_backend::LLMBackend;
use kapsl_monitor::middleware::MonitoringMiddleware;
use kapsl_rag::extension::{
    ConnectorRuntimeHandle, ExtensionManager, ExtensionRegistry, InstalledExtension,
};
use kapsl_rag::vector::SqliteVectorStore;
use kapsl_rag::{ConnectorClient, FsDocStore};
use kapsl_rag_sdk::protocol::{ConnectorRequestKind, ConnectorResponseKind, ConnectorResult};
use kapsl_rag_sdk::types::{DeltaOp, DocumentDelta};
use kapsl_scheduler::{
    determine_priority, CpuPool, PoolStrategy, ReplicaPool, ReplicaScheduler,
    RequestMetadata as SchedulerRequestMetadata, Scheduler,
};
use parking_lot::{Mutex, RwLock};
use prometheus::Registry;
use rand::rngs::OsRng;
use rand::RngCore;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufWriter, Read, Write};
use std::net::{IpAddr, TcpListener};
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use sysinfo::{Pid, System};
use tar::{Archive, Builder};
use tokio::sync::Mutex as AsyncMutex;
#[cfg(test)]
use warp::Filter;

mod app;
mod backend;
mod features;
mod http;
mod observability;
mod runtime;

use app::*;
use backend::*;
use features::*;
use http::*;
use runtime::*;

type DynError = Box<dyn std::error::Error + Send + Sync>;
#[cfg(test)]
mod tests;

#[tokio::main]
async fn main() -> Result<(), DynError> {
    let raw_argv: Vec<String> = std::env::args().collect();
    let Cli {
        command,
        run: _legacy_run_args,
    } = Cli::parse_from(&raw_argv);
    if !matches!(command, Some(KapslCommand::Run(_)) | None) {
        observability::init()?;
    }
    match command {
        Some(KapslCommand::Build(args)) => return execute_build_command(args),
        Some(KapslCommand::Bundle(args)) => return execute_bundle_command(args),
        Some(KapslCommand::BackendPlan(args)) => return execute_backend_plan_command(args),
        Some(KapslCommand::Backend(args)) => return execute_backend_command(args),
        Some(KapslCommand::Push(args)) => return execute_push_command(args),
        Some(KapslCommand::Pull(args)) => return execute_pull_command(args),
        Some(KapslCommand::Login(args)) => return execute_login_command(args),
        Some(KapslCommand::Extension(args)) => return execute_extension_command(args),
        Some(KapslCommand::Provider(args)) => return execute_provider_command(args),
        Some(KapslCommand::AddModel(args)) => return execute_add_model_command(args),
        Some(KapslCommand::List(args)) => return execute_list_command(args),
        Some(KapslCommand::RemoveModel(args)) => return execute_remove_model_command(args),
        Some(KapslCommand::Run(_)) | None => {}
    }

    let runtime_argv = runtime_argv_from_invocation(&raw_argv);
    let (args, matches) = parse_runtime_args_and_matches(&runtime_argv)?;
    let startup_started_at = Instant::now();
    let config = resolve_runtime_config(args, &matches)?;
    observability::init()?;
    config.validate_and_log()?;

    let mut device_info = DeviceInfo::probe();
    // kapsl-hal reads the CUDA version from `nvidia-smi`, which can exceed its
    // probe timeout (Cloud Run L4: 1.4 s). Without a version, manifests with
    // `min_cuda_version` reject the device, so fill it from NVML.
    fill_cuda_versions(
        device_info
            .devices
            .iter_mut()
            .filter(|device| matches!(device.backend, kapsl_hal::device::DeviceBackend::Cuda))
            .map(|device| &mut device.cuda_version),
        nvml_cuda_version,
    );
    let device_info = Arc::new(device_info);
    RuntimeBootstrap::new(config, device_info)
        .prepare()
        .await?
        .run(startup_started_at)
        .await
}
