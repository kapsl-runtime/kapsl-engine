mod axes;
mod builder;
mod files;
mod manifest;

pub(crate) use axes::infer_format_from_model_path;
pub use axes::{
    build_contract, default_task_for_model_type, resolve_axis_triple, task_options_for_model_type,
    AxisOverrides, FORMAT_OPTIONS, MODEL_TYPE_OPTIONS,
};
pub use builder::create_kapsl_package_from_context;
pub use builder::ContextPackageRequest;
pub(crate) use manifest::create_source_metadata_if_missing;
pub use manifest::{parse_context_manifest, ContextManifest};
