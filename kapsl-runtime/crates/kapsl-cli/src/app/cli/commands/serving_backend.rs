//! `--serving-backend` and `--pack-setting`, shared by the commands that
//! choose the backend that serves a model: `kapsl build` stores the backend
//! in the package, while `kapsl run`, `kapsl add-model` and
//! `kapsl backend ensure`/`plan` ask for it at load time in place of the
//! package's own.

use kapsl_engine_core::runtime::model::{BackendRequest, ServingBackendPolicy};

/// The value `--serving-backend` takes: `auto`, or a backend by the id or an
/// alias of its pack.
pub(crate) type ServingBackendArg = BackendRequest;

/// Read one `--serving-backend` value. A backend of the serving policy is
/// kept under the policy's own name whichever alias was typed, so the
/// package metadata and the start API carry one spelling of it.
pub(crate) fn parse_serving_backend(value: &str) -> Result<ServingBackendArg, String> {
    let request = BackendRequest::parse(value)?;
    Ok(ServingBackendPolicy::of_request(&request).map_or(request, Into::into))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The serving policy's backends reach the runtime's start API and the
    /// package metadata as the policy names them, so `add-model` and an
    /// isolated worker can pass one on as text.
    #[test]
    fn a_policy_backend_is_named_as_the_runtime_names_it() {
        for policy in [ServingBackendPolicy::Auto, ServingBackendPolicy::LlamaCpp] {
            let request = parse_serving_backend(policy.as_str()).expect("a policy name");
            assert_eq!(request.as_str(), policy.as_str());
            assert_eq!(ServingBackendPolicy::of_request(&request), Some(policy));
        }
        for alias in ["llama-cpp", "llama.cpp", "LLAMA_CPP"] {
            let request = parse_serving_backend(alias).expect("an alias");
            assert_eq!(request.as_str(), "llama_cpp", "{alias}");
        }
    }

    #[test]
    fn any_other_backend_is_named_by_its_pack_id() {
        assert_eq!(parse_serving_backend("auto"), Ok(BackendRequest::Auto));
        for (value, pack) in [
            ("Fake-Native", "fake-native"),
            ("vllm", "vllm"),
            ("SGLang", "sglang"),
        ] {
            assert_eq!(
                parse_serving_backend(value),
                Ok(BackendRequest::Pack(pack.to_string()))
            );
        }
        for value in ["", "not a backend!", "-leading"] {
            assert!(parse_serving_backend(value).is_err(), "{value:?}");
        }
    }
}
