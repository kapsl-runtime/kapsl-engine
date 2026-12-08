use super::installer::ProviderInstaller;
use super::pack::{configured_download_base_url, release_version, ProviderPack};
use super::transfer::NativeProviderPackTransfer;
use kapsl_engine_core::DynError;
use std::path::PathBuf;

/// What `kapsl provider install` asks for: download and install a provider
/// pack matching this Kapsl release. The command line's own argument types
/// are in `app/cli`, which converts them into this.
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

/// What `install_provider` is doing, reported as it happens. `pack` is a
/// display name such as `CUDA 12`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProviderInstallEvent {
    /// A complete matching pack is there; nothing is downloaded.
    AlreadyInstalled { pack: &'static str },
    /// The download of the pack for this Kapsl release starts.
    Downloading { pack: &'static str, version: String },
    /// The pack was verified and activated in `install_dir`.
    Installed {
        pack: &'static str,
        install_dir: PathBuf,
    },
}

/// Downloads, verifies and activates the requested provider packs in order
/// (TensorRT needs CUDA first).
///
/// `report` is called synchronously, pack by pack: `AlreadyInstalled` when a
/// complete matching pack is found (nothing is downloaded), `Downloading`
/// just before the pack's download starts, and `Installed` once it is
/// verified and activated. The first pack that fails stops the install and
/// its error is returned; a failed activation is rolled back.
pub fn install_provider(
    request: ProviderInstallRequest,
    mut report: impl FnMut(ProviderInstallEvent),
) -> Result<(), DynError> {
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
        installer.install(pack, &mut report)?;
    }
    Ok(())
}
