#[path = "security_tests.rs"]
mod security_tests;

#[cfg(feature = "grpc-server")]
#[path = "grpc_tests.rs"]
mod grpc_tests;

#[path = "packaging_tests.rs"]
mod packaging_tests;

#[path = "state_layout_tests.rs"]
mod state_layout_tests;

#[path = "release_version_tests.rs"]
mod release_version_tests;
