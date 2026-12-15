//! Extension-management command options.

use super::runtime_client::RuntimeConnectionArgs;
use clap::Subcommand;

#[derive(clap::Args, Debug)]
pub(crate) struct ExtensionCommandArgs {
    #[command(subcommand)]
    pub(crate) command: ExtensionSubcommand,
}

#[derive(Subcommand, Debug)]
pub(crate) enum ExtensionSubcommand {
    /// Download and install an extension from Kapsl Hub
    Install(ExtensionInstallCommandArgs),
}

#[derive(clap::Args, Debug)]
#[command(next_help_heading = "Extension Install Options")]
pub(crate) struct ExtensionInstallCommandArgs {
    /// Marketplace extension ID (for example connector.s3)
    #[arg(value_name = "EXTENSION_ID")]
    pub(crate) extension_id: String,

    #[command(flatten)]
    pub(crate) connection: RuntimeConnectionArgs,

    /// Override the Kapsl Hub marketplace endpoint
    #[arg(long, value_name = "URL")]
    pub(crate) marketplace_url: Option<String>,

    /// HTTP request timeout (ms)
    #[arg(long, default_value_t = 30000, value_name = "MS")]
    pub(crate) timeout_ms: u64,
}
