//! Client side of `kapsl extension`. The command calls the HTTP API of a
//! running engine, which does the marketplace download and the install.

use super::runtime_client::{ApiError, RuntimeClient};
use crate::app::cli::{ExtensionCommandArgs, ExtensionInstallCommandArgs, ExtensionSubcommand};
use crate::app::error::dyn_error_from_message;
use crate::DynError;
use kapsl_auth::ApiRole;
use kapsl_http::extension_service::{
    is_valid_extension_id, ExtensionInstallRequest, ExtensionInstallResponse,
};
use kapsl_terminal::Ansi;
use std::time::Duration;

/// Dispatches extension subcommands while leaving room for future operations.
pub(crate) fn execute_extension_command(args: ExtensionCommandArgs) -> Result<(), DynError> {
    match args.command {
        ExtensionSubcommand::Install(args) => request_extension_install(args),
    }
}

/// Requests installation from a running engine. Marketplace download and
/// registry mutation deliberately remain server-side.
fn request_extension_install(args: ExtensionInstallCommandArgs) -> Result<(), DynError> {
    let extension_id = args.extension_id.trim();
    if !is_valid_extension_id(extension_id) {
        return Err(dyn_error_from_message(format!(
            "Invalid extension ID `{}`. Use letters, numbers, dots, underscores, or hyphens.",
            args.extension_id
        )));
    }

    let timeout = Duration::from_millis(args.timeout_ms.max(1));
    let client = args.connection.client(ApiRole::Writer, timeout)?;
    let payload = ExtensionInstallRequest {
        path: None,
        extension_id: Some(extension_id.to_string()),
        marketplace_url: args
            .marketplace_url
            .as_deref()
            .map(str::trim)
            .filter(|url| !url.is_empty())
            .map(str::to_owned),
    };
    let payload = serde_json::to_string(&payload)
        .map_err(|error| dyn_error_from_message(format!("Failed to serialize request: {error}")))?;

    let installed = installed_extension(&client, &payload).map_err(|error| {
        dyn_error_from_message(format!(
            "Failed to install extension `{extension_id}`: {error}"
        ))
    })?;

    let display_name = installed.display_name();
    let version = installed.version().trim();
    let a = Ansi::new();
    eprintln!();
    eprintln!(
        "  {}  {}{}",
        a.green("✓"),
        a.bold(display_name),
        if version.is_empty() {
            String::new()
        } else {
            format!(" {}", a.dim(&format!("v{version}")))
        }
    );
    eprintln!("     {}", a.dim("Installed in the running Kapsl Engine"));
    eprintln!();
    Ok(())
}

/// The extension the runtime reports as installed for the request
/// `payload`, or why it did not install it.
fn installed_extension(
    client: &RuntimeClient,
    payload: &str,
) -> Result<ExtensionInstallResponse, ApiError> {
    let body = client
        .post_json("/api/extensions/install", payload)?
        .body_mut()
        .read_to_string()
        .map_err(|error| ApiError::InvalidResponse(error.to_string()))?;
    parse_installation(&body)
}

fn parse_installation(body: &str) -> Result<ExtensionInstallResponse, ApiError> {
    let installed: ExtensionInstallResponse = serde_json::from_str(body)
        .map_err(|error| ApiError::InvalidResponse(format!("installation result: {error}")))?;
    if !installed.is_success() {
        return Err(ApiError::InvalidResponse(
            "the installation status is not \"ok\"".to_string(),
        ));
    }
    Ok(installed)
}

#[cfg(test)]
mod tests {
    use super::parse_installation;
    use crate::app::cli::commands::runtime_client::{ApiError, RuntimeConnectionArgs};
    use crate::app::cli::{
        Cli, ExtensionCommandArgs, ExtensionInstallCommandArgs, ExtensionSubcommand, KapslCommand,
    };
    use clap::Parser;

    #[test]
    fn extension_install_command_parses_hub_extension_id() {
        let cli = Cli::try_parse_from([
            "kapsl",
            "extension",
            "install",
            "connector.s3",
            "--http-port",
            "9195",
        ])
        .expect("parse extension install command");

        assert!(matches!(
            cli.command,
            Some(KapslCommand::Extension(ExtensionCommandArgs {
                command: ExtensionSubcommand::Install(ExtensionInstallCommandArgs {
                    extension_id,
                    connection: RuntimeConnectionArgs {
                        http_port: 9195,
                        ..
                    },
                    ..
                })
            })) if extension_id == "connector.s3"
        ));
    }

    #[test]
    fn an_unreadable_or_unsuccessful_result_is_an_unexpected_response() {
        for body in ["", "{}", "not json"] {
            assert!(
                matches!(parse_installation(body), Err(ApiError::InvalidResponse(_))),
                "{body:?}"
            );
        }
    }
}
