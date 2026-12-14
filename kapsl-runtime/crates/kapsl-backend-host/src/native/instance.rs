//! One loaded pack instance: the adapter handle, its call guards and
//! its load and unload lifecycle.

use crate::native::allocator::NativeBackendHost;
use crate::native::kv_native::NativeKvHost;
use crate::native::{
    native_bridge_runtime, read_ffi_error, status_engine_error, take_owned_buffer,
    ActiveNativePack, NativeCancelTarget, NativeCancellationWatches,
};
use kapsl_backend_abi::*;
use kapsl_core::Manifest;
use kapsl_engine_api::{CancellationToken, EngineError};
use kapsl_engine_core::runtime::model::request_profile::RequestProfile;
use kapsl_engine_core::runtime::resources::RuntimeResources;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

/// What a pack is given as `options_json` when it is initialized.
#[derive(Clone, Copy)]
pub(super) enum NativeOptions<'a> {
    /// A pack of a backend-specific route: the engine's own keys, with the
    /// route's options next to them.
    Route(&'a serde_json::Map<String, serde_json::Value>),
    /// A backend contract v1 pack: its settings and nothing else. Such a
    /// pack refuses a setting it does not declare, so the engine adds none
    /// of its own. What the engine has to tell the pack is in the fields of
    /// the configuration: the profile, the device, the model's manifest.
    Settings(&'a serde_json::Map<String, serde_json::Value>),
}

impl NativeOptions<'_> {
    /// The JSON object the pack receives.
    fn encode(self, pack: &ActiveNativePack, provider: &str) -> Result<Vec<u8>, String> {
        let options = match self {
            Self::Settings(settings) => serde_json::to_vec(settings),
            Self::Route(adapter_options) => {
                let mut options = serde_json::json!({
                    "provider": provider,
                    "accelerator_profile": pack.manifest.accelerator_profile,
                    "pack_version": pack.manifest.pack_version,
                    "descriptor": pack.descriptor,
                    "pack_root": pack.root,
                    "entrypoint": pack.entrypoint,
                });
                let options_object = options.as_object_mut().expect("host options are an object");
                for (key, value) in adapter_options {
                    if options_object.contains_key(key) {
                        return Err(format!(
                            "adapter option `{key}` conflicts with engine-owned native configuration"
                        ));
                    }
                    options_object.insert(key.clone(), value.clone());
                }
                serde_json::to_vec(&options)
            }
        };
        options.map_err(|error| format!("encode native backend options: {error}"))
    }
}

pub(super) struct NativePackInstance {
    pub(super) pack: Arc<ActiveNativePack>,
    pub(super) handle: *mut c_void,
    pub(super) host: NativeBackendHost,
    cancellation_runtime: Option<tokio::runtime::Handle>,
    pub(super) cancel_target: Arc<NativeCancelTarget>,
    next_request_id: AtomicU64,
    pub(super) loaded: AtomicBool,
    pub(super) cleanup_required: AtomicBool,
    call_lock: RwLock<()>,
    pub(super) request_profile: RequestProfile,
}

// The adapter owns its handle. Concurrent inference tables take shared call
// guards; every control/lifecycle call and every non-concurrent inference takes
// the exclusive guard. Shutdown happens only after the engine lifecycle has
// drained outstanding calls.
unsafe impl Send for NativePackInstance {}
unsafe impl Sync for NativePackInstance {}

pub(super) struct NativeCallGuard<'a> {
    _read: Option<RwLockReadGuard<'a, ()>>,
    _write: Option<RwLockWriteGuard<'a, ()>>,
}

impl Drop for NativePackInstance {
    fn drop(&mut self) {
        // Prevent an already-woken cancellation task from reaching the handle
        // once terminal lifecycle teardown begins. Any call already in flight
        // completes before this write lock is acquired.
        self.cancel_target.deactivate();
        self.host.stop_allocating();
        if self.loaded.load(Ordering::Acquire) || self.cleanup_required.load(Ordering::Acquire) {
            if let Err(error) = self.unload() {
                log::error!("native backend unload during shutdown failed: {error}");
            }
        }
        if !self.handle.is_null() {
            // SAFETY: the adapter handle remains valid until its one shutdown call.
            unsafe {
                self.pack.api.shutdown.expect("validated shutdown function")(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
        if let Err(error) = self.host.reclaim() {
            log::error!("native allocator cleanup after shutdown failed: {error}");
        }
        if self.host.live_allocations() != 0 {
            log::error!(
                "native backend returned from shutdown with {} governed allocations live",
                self.host.live_allocations()
            );
        }
    }
}

impl NativePackInstance {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn initialize(
        pack: Arc<ActiveNativePack>,
        manifest: &Manifest,
        provider: &str,
        resources: &RuntimeResources,
        device_id: usize,
        model_id: u32,
        replica_id: u32,
        options: NativeOptions<'_>,
        kv: Option<NativeKvHost>,
    ) -> Result<Arc<Self>, String> {
        let requires_governed_memory =
            pack.api.capabilities & KAPSL_BACKEND_CAP_GOVERNED_DEVICE_ALLOCATOR != 0;
        // A backend contract v1 pack's device-pool allocations carry its pack
        // id, under which the engine admits its model. A route's pack keeps
        // the label of its backend's group.
        let labelled_by_pack_id = matches!(options, NativeOptions::Settings(_));
        let host = NativeBackendHost::new(
            resources,
            &pack.manifest.backend,
            provider,
            device_id,
            model_id,
            replica_id,
            requires_governed_memory,
            pack.api.capabilities & KAPSL_BACKEND_CAP_SCOPED_DEVICE_ALLOCATOR != 0,
            labelled_by_pack_id,
        )?
        .with_native_kv(kv);
        Self::initialize_with_host(
            pack, manifest, provider, host, device_id, model_id, replica_id, options,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn initialize_with_host(
        pack: Arc<ActiveNativePack>,
        manifest: &Manifest,
        provider: &str,
        host: NativeBackendHost,
        device_id: usize,
        model_id: u32,
        replica_id: u32,
        options: NativeOptions<'_>,
    ) -> Result<Arc<Self>, String> {
        let requires_governed_memory =
            pack.api.capabilities & KAPSL_BACKEND_CAP_GOVERNED_DEVICE_ALLOCATOR != 0;
        let supports_cancellation = pack.api.capabilities & KAPSL_BACKEND_CAP_CANCELLATION != 0;
        let cancellation_runtime = supports_cancellation
            .then(native_bridge_runtime)
            .transpose()?;
        let profile = pack.manifest.profile.as_bytes();
        let manifest_json = serde_json::to_vec(manifest)
            .map_err(|error| format!("encode model manifest for native backend: {error}"))?;
        let options_json = options.encode(&pack, provider)?;
        let config = KapslBackendConfigV1 {
            struct_size: std::mem::size_of::<KapslBackendConfigV1>() as u32,
            device_id: u32::try_from(device_id)
                .map_err(|_| format!("device id {device_id} exceeds backend ABI v1"))?,
            model_id,
            replica_id,
            require_governed_device_memory: u32::from(requires_governed_memory),
            reserved: 0,
            profile: KapslSlice::from_bytes(profile),
            manifest_json: KapslSlice::from_bytes(&manifest_json),
            options_json: KapslSlice::from_bytes(&options_json),
            host: host.table(),
        };
        let mut handle = std::ptr::null_mut();
        let mut error = KapslOwnedBuffer::empty();
        // SAFETY: the table was validated and all borrowed config storage lives
        // through this synchronous call. The host table itself is boxed and is
        // retained until adapter shutdown.
        let allocation_call = host.begin_model_call()?;
        let status = unsafe {
            pack.api.initialize.expect("validated initialize function")(
                &config,
                &mut handle,
                &mut error,
            )
        };
        drop(allocation_call);
        if status != KAPSL_STATUS_OK || handle.is_null() {
            host.stop_allocating();
            let message = read_ffi_error(&pack.api, status, error);
            if !handle.is_null() {
                // SAFETY: an adapter that published a handle transferred it
                // to the host even though initialization failed. Shutdown is
                // the ABI's one terminal cleanup operation for that handle.
                unsafe {
                    pack.api.shutdown.expect("validated shutdown function")(handle);
                }
            }
            return Err(message);
        }
        if !error.ptr.is_null() {
            let _ = take_owned_buffer(&pack.api, error, "unexpected initialize error");
        }
        let cancel_function = if supports_cancellation {
            Some(
                pack.api
                    .cancel
                    .expect("cancellation capability validated cancel function"),
            )
        } else {
            None
        };
        let mut cancel_target = NativeCancelTarget::new(handle, cancel_function);
        cancel_target.allocator = host.allocator.clone();
        Ok(Arc::new(Self {
            pack,
            handle,
            host,
            cancellation_runtime,
            cancel_target: Arc::new(cancel_target),
            next_request_id: AtomicU64::new(1),
            loaded: AtomicBool::new(false),
            cleanup_required: AtomicBool::new(false),
            call_lock: RwLock::new(()),
            request_profile: RequestProfile::new("engine.native", model_id, replica_id),
        }))
    }

    pub(super) fn next_request_id(&self) -> Result<u64, EngineError> {
        self.next_request_id
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
                next.checked_add(1)
            })
            .map_err(|_| EngineError::backend("native backend request ID space exhausted"))
    }

    pub(super) fn watch_cancellations(
        &self,
        cancellations: impl IntoIterator<Item = (u64, CancellationToken)>,
    ) -> NativeCancellationWatches {
        NativeCancellationWatches::spawn(
            self.cancellation_runtime.as_ref(),
            &self.cancel_target,
            cancellations,
        )
    }

    pub(super) fn inference_guard(&self) -> NativeCallGuard<'_> {
        if self.pack.api.capabilities & KAPSL_BACKEND_CAP_CONCURRENT_INFERENCE != 0 {
            NativeCallGuard {
                _read: Some(
                    self.call_lock
                        .read()
                        .unwrap_or_else(|poisoned| poisoned.into_inner()),
                ),
                _write: None,
            }
        } else {
            self.exclusive_guard()
        }
    }

    pub(super) fn exclusive_guard(&self) -> NativeCallGuard<'_> {
        NativeCallGuard {
            _read: None,
            _write: Some(
                self.call_lock
                    .write()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()),
            ),
        }
    }

    pub(super) fn require_loaded(&self) -> Result<(), EngineError> {
        if self.loaded.load(Ordering::Acquire) && !self.cleanup_required.load(Ordering::Acquire) {
            Ok(())
        } else {
            Err(EngineError::backend(
                "native backend model is not loaded or requires cleanup",
            ))
        }
    }

    pub(super) fn unload(&self) -> Result<(), EngineError> {
        let _guard = self.exclusive_guard();
        let _cancel_pause = self.cancel_target.pause();
        let result = self.unload_locked();
        self.request_profile.flush(|line| log::info!("{line}"));
        self.host.flush_profile();
        result
    }

    pub(super) fn unload_locked(&self) -> Result<(), EngineError> {
        self.host.stop_allocating();
        if !self.loaded.load(Ordering::Acquire)
            && !self.cleanup_required.load(Ordering::Acquire)
            && self.host.live_allocations() == 0
        {
            return self.host.reclaim().map_err(EngineError::backend);
        }
        self.cleanup_required.store(true, Ordering::Release);
        let mut error = KapslOwnedBuffer::empty();
        // SAFETY: the exclusive call guard has drained every native request.
        let status = unsafe {
            self.pack.api.unload.expect("validated unload function")(self.handle, &mut error)
        };
        if status != KAPSL_STATUS_OK {
            // A failed unload may still retain pointers. Reclaim only after a
            // successful retry or terminal adapter shutdown.
            return Err(status_engine_error(
                status,
                read_ffi_error(&self.pack.api, status, error),
            ));
        }
        if !error.ptr.is_null() {
            let _ = take_owned_buffer(&self.pack.api, error, "unexpected unload error");
        }
        self.loaded.store(false, Ordering::Release);
        self.host.reclaim().map_err(EngineError::backend)?;
        self.cleanup_required.store(false, Ordering::Release);
        Ok(())
    }
}
