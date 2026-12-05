mod axes;
mod builder;
mod files;
mod manifest;
mod prompts;

pub(crate) use axes::{
    default_model_type_for_format, infer_format_from_model_path, legacy_framework_for,
    resolve_axis_triple, AxisOverrides, FORMAT_OPTIONS, MODEL_TYPE_OPTIONS,
};
pub(crate) use builder::{create_kapsl_package_from_context, ContextPackageRequest};
pub(crate) use manifest::create_source_metadata_if_missing;
#[cfg(test)]
pub(crate) use prompts::{prompt_model_file_with_default, prompt_with_default};
pub(crate) use prompts::{
    prompt_non_empty_with_default, prompt_provider_with_default, prompt_select_with_default,
    prompt_task_for_model_type,
};
