use super::installer::ProviderInstaller;
use super::pack::{configured_download_base_url, release_version, ProviderPack};
use super::transfer::NativeProviderPackTransfer;
use kapsl_engine_core::DynError;
use std::path::PathBuf;

/// What `kapsl provider` asks for. The command line's own argument types are
/// in `app/cli`, which converts them into this.
#[derive(Debug)]
pub enum ProviderCommand {
    /// Download and install a provider pack matching this Kapsl release.
    Install(ProviderInstallRequest),
}

#[derive(Debug)]
pub struct ProviderInstallRequest {
    /// Accelerator runtime to install.
    pub provider: ProviderPackage,
    /// Reinstall the pack even when a complete matching pack is present.
    pub force: bool,
    /// The directory containing kapsl.exe, when it is not this executable's.
    pub install_dir: Option<PathBuf>,
}

/// The accelerator runtime a person asks for. TensorRT runs on CUDA, so
/// asking for it installs both packs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderPackage {
    Cuda12,
    TensorRt10,
}

/// Dispatches provider subcommands while leaving room for future operations.
pub fn execute_provider_command(command: ProviderCommand) -> Result<(), DynError> {
    match command {
        ProviderCommand::Install(request) => execute_provider_install_command(request),
    }
}

fn execute_provider_install_command(request: ProviderInstallRequest) -> Result<(), DynError> {
    if !cfg!(all(target_os = "windows", target_arch = "x86_64")) {
        return Err(
            "`kapsl provider install` currently supports Windows x86_64. On Linux, install the matching provider .deb or tar.gz package from the release."
                .into(),
        );
    }

    let ProviderInstallRequest {
        provider,
        force,
        install_dir,
    } = request;
    let install_dir = match install_dir {
        Some(path) => path,
        None => std::env::current_exe()?
            .parent()
            .ok_or("Could not determine the directory containing kapsl.exe")?
            .to_path_buf(),
    };
    if !install_dir.is_dir() {
        return Err(format!(
            "The Kapsl installation directory does not exist: {}",
            install_dir.display()
        )
        .into());
    }

    let requested: &[ProviderPack] = match provider {
        ProviderPackage::Cuda12 => &[ProviderPack::Cuda12],
        ProviderPackage::TensorRt10 => &[ProviderPack::Cuda12, ProviderPack::TensorRt10],
    };
    let version = release_version();
    let base_url = configured_download_base_url();
    let transfer = NativeProviderPackTransfer;
    let installer = ProviderInstaller::new(&version, &base_url, &install_dir, force, &transfer);

    for &pack in requested {
        installer.install(pack)?;
    }

    println!();
    println!("Provider installation complete.");
    match provider {
        ProviderPackage::Cuda12 => {
            println!("CUDA 12 is now available to Kapsl's automatic provider selection.");
        }
        ProviderPackage::TensorRt10 => {
            println!(
                "TensorRT 10 is now available to packages that declare `preferred_provider: tensorrt`."
            );
            println!(
                "Set KAPSL_PROVIDER_POLICY=manifest to require the package-declared provider."
            );
        }
    }
    Ok(())
}
