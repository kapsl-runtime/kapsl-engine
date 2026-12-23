//! Out-of-process KV participant control plane.
//!
//! The transport is deliberately small: one newline-delimited JSON request per
//! Unix connection. Policy and byte accounting live in `ExternalKvCoordinator`;
//! framing only decodes the versioned `kapsl-kv-abi` envelopes.

use std::time::Duration;

const DEFAULT_MAX_FRAME_BYTES: usize = 1024 * 1024;
const MAX_CONNECTIONS: usize = 64;
const RESIZE_ACK_TIMEOUT: Duration = Duration::from_secs(30);
/// Longest a shrink may wait for its tail to drain before Kapsl cancels it.
/// A connector that drains its tail admits a shrink while requests still use
/// part of it, and those requests may run for minutes. Cancelling gives the
/// tail back to the backend; nothing physical has changed yet at that point.
const RESIZE_DRAIN_TIMEOUT: Duration = Duration::from_secs(120);
/// How long a reservation that did not fit keeps asking for growth. A
/// connector repeats a waiting reservation many times a second, so demand
/// that is still real is always fresher than this.
const UNMET_KV_DEMAND_TTL: Duration = Duration::from_secs(5);

mod coordinator;
mod managed_opaque;
mod managed_participants;
mod managed_resize;
mod protocol;
mod provisional;
mod provisional_launcher;
mod readiness_fence;
mod records;
mod registration;
mod shared_pool;
mod shared_pool_blocks;
mod shared_pool_resize;
pub use coordinator::*;
pub use managed_opaque::ManagedOpaqueKvSnapshot;
use protocol::*;
pub use provisional::*;
pub use provisional_launcher::*;
pub use readiness_fence::*;
use records::*;
#[cfg(any(test, all(feature = "gpu-device-pool", target_os = "linux")))]
pub(crate) use registration::parse_shared_pool_profiles;
use registration::*;
pub use shared_pool::*;

#[cfg(unix)]
mod client;
#[cfg(unix)]
mod participant;
#[cfg(unix)]
mod unix;

#[cfg(unix)]
pub use client::KvControlClient;
#[cfg(unix)]
pub use participant::{
    EngineKvConnection, ImportedKvPool, ImportedKvPoolRequest, ImportedKvRoom, KvRoomRefusal,
    KvSegmentMapper,
};

#[cfg(unix)]
pub(crate) use unix::Server as KvControlServer;

#[cfg(test)]
mod tests;
