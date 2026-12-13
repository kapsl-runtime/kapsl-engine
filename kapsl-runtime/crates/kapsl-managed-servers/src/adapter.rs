//! The engine side of a managed backend pack.
//!
//! A managed pack is an executable, the adapter, that the engine starts and
//! talks to over `kapsl-managed-v1`. The adapter owns everything about its
//! backend: finding its runtime, building the backend's command line and
//! starting the backend's own processes. The engine owns the adapter's
//! process group, its deadlines and its memory admission.
//!
//! This module holds the two parts that know no backend: the adapter process
//! and the connection to it.

// The managed pack host is the caller of this module. It comes with the next
// change; until then only the tests here use it.
#![allow(dead_code)]

mod channel;
mod process;
