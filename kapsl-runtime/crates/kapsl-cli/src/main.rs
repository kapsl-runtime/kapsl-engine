use crate::app::cli::{
    parse_runtime_args_and_matches, runtime_argv_from_invocation, Cli, KapslCommand,
};
use crate::app::config::resolve_runtime_config;
use crate::app::startup::RuntimeBootstrap;
use crate::backend::{
    execute_backend_command, execute_backend_plan_command, execute_bundle_command,
};
use crate::features::extensions::execute_extension_command;
use crate::features::packaging::{
    execute_build_command, execute_login_command, execute_pull_command, execute_push_command,
};
use crate::features::providers::execute_provider_command;
use crate::runtime::resources::{fill_cuda_versions, nvml_cuda_version};
use crate::runtime::serving::{
    execute_add_model_command, execute_list_command, execute_remove_model_command,
};
use clap::Parser;
use kapsl_hal::device::DeviceInfo;
use std::sync::Arc;
use std::time::Instant;

mod app;
mod backend;
mod features;
mod http;
mod observability;
mod runtime;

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
