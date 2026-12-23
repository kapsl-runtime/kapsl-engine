//! The engine as the adapter of a backend pack that brings a library.
//!
//! An engine that runs such a pack in a process of its own starts this
//! executable with `pack-runner`. The runner loads the pack's library as the
//! engine itself would and serves it over `kapsl-managed-v1` on standard
//! input and output, so the engine runs it like a pack that brings its own
//! adapter. Nothing here is for a person to run.

use crate::DynError;
use kapsl_backend_host::{NativePackHost, SignedBackendPacks};
use kapsl_core::Manifest;
use kapsl_engine_api::Engine;
#[cfg(feature = "gpu-device-pool")]
use kapsl_engine_core::runtime::config::without_cuda_when_none_usable;
#[cfg(unix)]
use kapsl_engine_core::runtime::kv::EngineKvConnection;
#[cfg(feature = "gpu-device-pool")]
use kapsl_engine_core::runtime::memory::install_cuda_ordinal_map;
use kapsl_engine_core::runtime::memory::KvServing;
use kapsl_engine_core::runtime::model::{InstalledPack, PackSettings};
use kapsl_engine_core::runtime::resources::{
    probe_devices, PackHost, PackReplicaRequest, RuntimeResources,
};
use kapsl_hal::device::DeviceInfo;
use kapsl_managed_host::runner::{
    library_pack_descriptor, protocol_output, read_pack_manifest, serve, Descriptor, Initialize,
    InstanceIdentity, RunnerBackend, RunnerEnd, MANAGED_BACKEND_PROTOCOL_VERSION,
};
use kapsl_monitor::metrics::KapslMetrics;
use prometheus::Registry;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(clap::Args, Debug)]
pub(crate) struct PackRunnerCommandArgs {
    /// The directory the pack is installed in.
    #[arg(long, value_name = "DIR")]
    pub(crate) pack_root: PathBuf,

    /// The pack's signed manifest, as the engine that starts the runner
    /// verified it.
    #[arg(long, value_name = "FILE")]
    pub(crate) pack_manifest: PathBuf,

    /// The version of `kapsl-managed-v1` to speak.
    #[arg(long = "kapsl-managed-protocol", value_name = "VERSION")]
    pub(crate) protocol: u32,
}

/// Serve the pack until the engine that started this process shuts it down
/// or closes its input.
///
/// Call it from the thread that entered the runtime, not from a task: it
/// blocks.
pub(crate) fn execute_pack_runner_command(args: PackRunnerCommandArgs) -> Result<(), DynError> {
    if args.protocol != MANAGED_BACKEND_PROTOCOL_VERSION {
        return Err(format!(
            "this Kapsl speaks version {MANAGED_BACKEND_PROTOCOL_VERSION} of kapsl-managed, not version {}",
            args.protocol
        )
        .into());
    }
    // Before the pack's library is loaded: standard output is the
    // protocol's, and what the library prints there must not reach it.
    let output = protocol_output()
        .map_err(|error| format!("keep standard output for the protocol: {error}"))?;
    let manifest = read_pack_manifest(&args.pack_manifest)?;
    let name = format!("{}/{}", manifest.backend, manifest.profile);
    let descriptor = library_pack_descriptor(&manifest).map_err(|reason| {
        format!("backend pack {name} cannot run in a process of its own: {reason}")
    })?;
    let resources = RuntimeResources::new(&devices(), SignedBackendPacks::shared())?;
    let backend = LibraryPack {
        pack: InstalledPack {
            manifest,
            root: args.pack_root,
        },
        descriptor,
        resources,
        metrics: KapslMetrics::new(&Arc::new(Registry::new())),
    };
    let end = serve(
        backend,
        tokio::runtime::Handle::current(),
        std::io::stdin().lock(),
        output,
    );
    match end {
        RunnerEnd::Shutdown | RunnerEnd::HostClosed => Ok(()),
        RunnerEnd::ProtocolError(reason) => Err(format!(
            "the runner of backend pack {name} was sent what is not a command: {reason}"
        )
        .into()),
    }
}

/// The devices of this machine as the engine that started the runner sees
/// them, so that a device id means the same device here.
fn devices() -> DeviceInfo {
    #[cfg_attr(not(feature = "gpu-device-pool"), allow(unused_mut))]
    let mut device_info = probe_devices();
    #[cfg(feature = "gpu-device-pool")]
    {
        let map = install_cuda_ordinal_map(&device_info);
        if let Some(cpu_only) = without_cuda_when_none_usable(&device_info, map.as_deref()) {
            device_info = cpu_only;
        }
    }
    device_info
}

/// An installed pack whose library this process loads for one replica.
struct LibraryPack {
    pack: InstalledPack,
    descriptor: Descriptor,
    resources: Arc<RuntimeResources>,
    metrics: KapslMetrics,
}

impl RunnerBackend for LibraryPack {
    fn descriptor(&self) -> Descriptor {
        self.descriptor.clone()
    }

    /// Build the replica's engine as the engine process would for a pack it
    /// loads itself: on the same pack, device, package and settings.
    fn initialize(
        &self,
        owner: &InstanceIdentity,
        config: Initialize,
    ) -> Result<Box<dyn Engine>, String> {
        let Initialize {
            devices,
            manifest,
            options,
            kv_connection,
            ..
        } = config;
        let package: Manifest = serde_json::from_value(manifest)
            .map_err(|error| format!("the model package's manifest cannot be read: {error}"))?;
        // The engine that started the runner resolved the settings. Here
        // they are only checked against the pack's schema again.
        let settings = PackSettings::resolved(&self.pack.manifest, options.into_iter().collect())?;
        let device_ids: Vec<usize> = devices
            .iter()
            .map(|device| device.device_id as usize)
            .collect();
        let replica = PackReplicaRequest {
            pack: &self.pack,
            settings: &settings,
            // What the package says about elastic KV reaches this process
            // with the engine's KV connection.
            kv: KvServing::default(),
            manifest: &package,
            // The model's path comes with the plan and the load.
            model_path: Path::new(""),
            model_id: owner.model_id,
            replica_id: owner.replica_id,
            device_ids: &device_ids,
            tensor_parallel_size: device_ids.len(),
            target_concurrency: 1,
            metrics: &self.metrics,
        };
        match kv_connection {
            None => NativePackHost::shared().spin_up(&self.resources, replica),
            Some(connection) => on_engine_kv(&self.resources, replica, &connection),
        }
    }
}

/// Spin up a replica whose KV memory the engine that started this process
/// owns: `connection` says where its KV control plane listens.
#[cfg(unix)]
fn on_engine_kv(
    resources: &RuntimeResources,
    replica: PackReplicaRequest<'_>,
    connection: &serde_json::Value,
) -> Result<Box<dyn Engine>, String> {
    let connection = EngineKvConnection::parse(connection)
        .map_err(|error| format!("the engine's KV connection cannot be read: {error}"))?;
    let replica = PackReplicaRequest {
        kv: KvServing {
            live_resize: connection.live_resize,
        },
        ..replica
    };
    NativePackHost::shared().spin_up_on_engine_kv(resources, replica, connection)
}

#[cfg(not(unix))]
fn on_engine_kv(
    _resources: &RuntimeResources,
    replica: PackReplicaRequest<'_>,
    _connection: &serde_json::Value,
) -> Result<Box<dyn Engine>, String> {
    Err(format!(
        "backend pack {}/{} takes its KV memory from the engine, which hands it to another process only on Linux",
        replica.pack.manifest.backend, replica.pack.manifest.profile
    ))
}

#[cfg(test)]
mod tests {
    use crate::app::cli::{Cli, KapslCommand};
    use clap::Parser;
    use kapsl_managed_host::runner::runner_arguments;
    use std::ffi::OsString;
    use std::path::Path;

    /// The host of managed packs builds the command line, and this
    /// executable reads it.
    #[test]
    fn the_command_line_an_engine_starts_its_runner_with_is_understood() {
        let mut command_line = vec![OsString::from("kapsl")];
        command_line.extend(runner_arguments(
            Path::new("/packs/onnx"),
            Path::new("/run/pack-manifest.json"),
        ));
        command_line.push("--kapsl-managed-protocol=1".into());

        let cli = Cli::try_parse_from(command_line).unwrap();
        let Some(KapslCommand::PackRunner(args)) = cli.command else {
            panic!("the runner's command line was read as another command");
        };
        assert_eq!(args.pack_root, Path::new("/packs/onnx"));
        assert_eq!(args.pack_manifest, Path::new("/run/pack-manifest.json"));
        assert_eq!(args.protocol, 1);
    }
}
