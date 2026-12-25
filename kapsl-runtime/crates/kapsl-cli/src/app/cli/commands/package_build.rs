//! `kapsl build`: at a terminal, the guided build asks what the options and
//! the context's metadata.json leave open (`package_build_flow`); then the
//! package is built.

use super::guided::may_ask;
use super::package_build_flow::{guide_build, BuildSource};
use super::package_output::print_build_summary;
use crate::app::cli::BuildCommandArgs;
use crate::app::error::dyn_error_from_message;
use crate::DynError;
use kapsl_packaging::{
    create_kapsl_package, create_kapsl_package_from_context, AxisOverrides, ContextPackageRequest,
    PackageKapslRequest,
};
use kapsl_terminal::run_with_loading;
use std::path::Path;

fn context_package_request<'a>(
    context_path: &'a Path,
    args: &'a BuildCommandArgs,
    metadata: Option<&'a serde_json::Value>,
) -> ContextPackageRequest<'a> {
    ContextPackageRequest {
        model_override: args.model.as_deref(),
        output_override: args.output.as_deref(),
        project_name_override: args.project_name.as_deref(),
        framework_override: args.framework.as_deref(),
        version_override: args.version.as_deref(),
        metadata_override: metadata,
        serving_backend_override: args.serving_backend.as_ref(),
        placement_override: args.placement,
        axes: AxisOverrides {
            format: args.format.as_deref(),
            model_type: args.model_type.as_deref(),
            task: args.task.as_deref(),
        },
        ..ContextPackageRequest::new(context_path)
    }
}

fn file_package_request(
    model_path: &Path,
    args: &BuildCommandArgs,
    metadata: Option<&serde_json::Value>,
) -> PackageKapslRequest {
    PackageKapslRequest {
        model_path: model_path.to_string_lossy().to_string(),
        output_path: args
            .output
            .as_ref()
            .map(|path| path.to_string_lossy().to_string()),
        project_name: args.project_name.clone(),
        framework: args.framework.clone(),
        format: args.format.clone(),
        model_type: args.model_type.clone(),
        task: args.task.clone(),
        serving_backend: args.serving_backend.clone(),
        placement: args.placement,
        version: args.version.clone(),
        metadata: metadata.cloned(),
    }
}

pub(crate) fn execute_build_command(mut args: BuildCommandArgs) -> Result<(), DynError> {
    let metadata = match args.metadata_json.as_deref() {
        Some(raw) => Some(
            serde_json::from_str::<serde_json::Value>(raw).map_err(|error| {
                dyn_error_from_message(format!("Invalid --metadata-json: {error}"))
            })?,
        ),
        None => None,
    };
    // In a pipe, on CI or with --yes, the build takes what it would take
    // anyway and asks nothing.
    if may_ask(args.yes) {
        guide_build(&mut args, metadata.as_ref())?;
    }

    let response = match BuildSource::of(&args)? {
        BuildSource::Context(context) => run_with_loading("Building package", || {
            create_kapsl_package_from_context(context_package_request(
                &context,
                &args,
                metadata.as_ref(),
            ))
            .map_err(dyn_error_from_message)
        })?,
        BuildSource::ModelFile(model) => {
            let request = file_package_request(&model, &args, metadata.as_ref());
            run_with_loading("Building package", || {
                create_kapsl_package(&request).map_err(dyn_error_from_message)
            })?
        }
    };
    print_build_summary(&response.kapsl_path, response.metadata_path.as_deref());
    Ok(())
}
