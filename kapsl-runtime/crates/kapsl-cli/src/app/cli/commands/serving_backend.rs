//! `--serving-backend`, shared by the commands that choose the engine that
//! serves a model: `kapsl build` stores it in the package, while `kapsl run`,
//! `kapsl add-model` and `kapsl backend ensure`/`plan` ask for it at load time
//! in place of the package's own.

use clap::ValueEnum;

use kapsl_engine_core::runtime::model::ServingBackendPolicy;

/// The values `--serving-backend` accepts. The backend's own
/// `ServingBackendPolicy` carries no command-line types; this is its
/// command-line form, with the same names and aliases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum ServingBackendArg {
    Auto,
    #[value(name = "llama_cpp", alias = "llama-cpp", alias = "llama.cpp")]
    LlamaCpp,
    Vllm,
    Sglang,
}

impl From<ServingBackendArg> for ServingBackendPolicy {
    fn from(value: ServingBackendArg) -> Self {
        match value {
            ServingBackendArg::Auto => Self::Auto,
            ServingBackendArg::LlamaCpp => Self::LlamaCpp,
            ServingBackendArg::Vllm => Self::Vllm,
            ServingBackendArg::Sglang => Self::Sglang,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The names the command line accepts are the names the runtime's start
    /// API and the package metadata use, so `add-model` and an isolated
    /// worker can pass a policy on as its `as_str()`.
    #[test]
    fn each_value_is_named_as_the_runtime_names_it() {
        for arg in ServingBackendArg::value_variants() {
            let policy = ServingBackendPolicy::from(*arg);
            let name = arg.to_possible_value().expect("a visible value");
            assert_eq!(name.get_name(), policy.as_str());
            assert_eq!(
                ServingBackendArg::from_str(policy.as_str(), false),
                Ok(*arg)
            );
        }
    }
}
