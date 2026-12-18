//! `--serving-backend` and `--pack-setting`, shared by the commands that
//! choose the backend that serves a model: `kapsl build` stores the backend
//! in the package, while `kapsl run`, `kapsl add-model` and
//! `kapsl backend ensure`/`plan` ask for it at load time in place of the
//! package's own.

use kapsl_engine_core::runtime::model::BackendRequest;

/// The value `--serving-backend` takes: `auto`, or a backend by the id or an
/// alias of its pack. It is read with [`BackendRequest::parse`]; which ids
/// and aliases exist is the signed backend index's to say, at load time.
pub(crate) type ServingBackendArg = BackendRequest;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_backend_is_named_by_the_id_or_alias_typed() {
        assert_eq!(ServingBackendArg::parse("auto"), Ok(BackendRequest::Auto));
        for (value, pack) in [
            ("Fake-Native", "fake-native"),
            ("vllm", "vllm"),
            ("SGLang", "sglang"),
            ("llama-cpp", "llama-cpp"),
            ("LLAMA_CPP", "llama_cpp"),
            ("llama.cpp", "llama.cpp"),
        ] {
            assert_eq!(
                ServingBackendArg::parse(value),
                Ok(BackendRequest::Pack(pack.to_string()))
            );
        }
        for value in ["", "not a backend!", "-leading"] {
            assert!(ServingBackendArg::parse(value).is_err(), "{value:?}");
        }
    }
}
