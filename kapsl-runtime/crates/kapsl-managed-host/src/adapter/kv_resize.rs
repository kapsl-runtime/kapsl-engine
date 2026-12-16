//! Live resize of the KV pool that the backend of a pack replica registered.
//!
//! A backend may register a pool the engine maps in segments: it starts at
//! a floor, and the engine grows and shrinks it while the backend runs. The
//! engine decides when. A step reads such a pool once and asks the KV
//! control plane for the resize the sizing policy wants: a growth when a
//! reservation was turned away or the pool is filling up, a shrink when the
//! pool stayed underused.
//!
//! The host knows no backend, so it sizes a pool with what the control plane
//! shows of it: its bounds, its leased blocks and the demand it turned away.

use crate::kv_pool::kv_block_bytes;
use crate::kv_sizing::PoolReading;
use crate::{
    DEFAULT_KV_GROW_UTILIZATION_PERCENT, DEFAULT_KV_SHRINK_IDLE_SECONDS,
    DEFAULT_KV_SHRINK_UTILIZATION_PERCENT,
};
use kapsl_engine_core::notice::RepeatingNotice;
use kapsl_engine_core::runtime::kv::{
    ExternalKvCoordinator, ManagedVllmKvDeviceSnapshot, ManagedVllmKvResizeSnapshot,
};
use kapsl_engine_core::runtime::memory::{KvLiveResize, MemoryDomain};
use std::time::{Duration, Instant};

/// What a resize step needs of the KV control plane.
pub(super) trait ResizeControl {
    /// The bounds of the pool registered under `participant_base` and its
    /// pending resize. `None` for a backend without a pool the engine can
    /// resize.
    fn resize_snapshot(
        &self,
        participant_base: &str,
    ) -> Result<Option<ManagedVllmKvResizeSnapshot>, String>;

    /// The pool's blocks on each of its devices.
    fn device_snapshots(
        &self,
        participant_base: &str,
    ) -> Result<Vec<ManagedVllmKvDeviceSnapshot>, String>;

    /// Start a resize to `target_block_count` and return its generation.
    fn request_resize(
        &self,
        participant_base: &str,
        target_block_count: u64,
    ) -> Result<u64, String>;
}

impl ResizeControl for ExternalKvCoordinator {
    fn resize_snapshot(
        &self,
        participant_base: &str,
    ) -> Result<Option<ManagedVllmKvResizeSnapshot>, String> {
        self.managed_vllm_resize_snapshot(participant_base)
    }

    fn device_snapshots(
        &self,
        participant_base: &str,
    ) -> Result<Vec<ManagedVllmKvDeviceSnapshot>, String> {
        self.managed_vllm_kv_snapshot(participant_base)
    }

    fn request_resize(
        &self,
        participant_base: &str,
        target_block_count: u64,
    ) -> Result<u64, String> {
        // Nothing tells the host that a pack's backend drains a tail its
        // sequences still use, so a shrink waits until it holds no lease.
        self.request_managed_vllm_resize(participant_base, target_block_count, false)
    }
}

/// When the engine resizes a pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ResizePolicy {
    /// The pool grows once this share of it is leased.
    pub(super) grow_utilization_percent: u64,
    /// The pool shrinks once no more than this share of it was leased for
    /// `shrink_idle`.
    pub(super) shrink_utilization_percent: u64,
    pub(super) shrink_idle: Duration,
}

impl Default for ResizePolicy {
    fn default() -> Self {
        Self {
            grow_utilization_percent: DEFAULT_KV_GROW_UTILIZATION_PERCENT as u64,
            shrink_utilization_percent: DEFAULT_KV_SHRINK_UTILIZATION_PERCENT as u64,
            shrink_idle: Duration::from_secs(DEFAULT_KV_SHRINK_IDLE_SECONDS),
        }
    }
}

impl From<&KvLiveResize> for ResizePolicy {
    fn from(live_resize: &KvLiveResize) -> Self {
        Self {
            grow_utilization_percent: live_resize.grow_utilization_percent,
            shrink_utilization_percent: live_resize.shrink_utilization_percent,
            shrink_idle: live_resize.shrink_idle,
        }
    }
}

/// What the supervisor of one replica remembers between resize steps.
#[derive(Default)]
pub(super) struct ResizeWatch {
    low_utilization_since: Option<Instant>,
    /// Which obstacle to a growth was logged last. A step runs each time a
    /// reservation is turned away, many times a second.
    pub(super) obstacle: RepeatingNotice<Obstacle>,
}

/// What keeps a pool that should grow from growing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Obstacle {
    Maximum,
    /// No room for a waiting reservation.
    NoRoom,
    /// No room for a pool that is filling up.
    NoSpareRoom,
}

/// What a resize step did.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Resize {
    /// There was nothing to do, or nothing that can be done now.
    Nothing,
    /// A resize to `target` blocks was started.
    Started { generation: u64, target: u64 },
    /// A reservation waits for `unmet` blocks and the pool already holds its
    /// maximum.
    AtMaximum { maximum: u64, unmet: u64 },
    /// The devices had no room for the pool to grow. `missing` is what a
    /// waiting reservation needs at least, by device. It is empty when none
    /// waits and the pool is only filling up.
    GrowthRefused {
        missing: Vec<(MemoryDomain, usize)>,
        reason: String,
    },
}

/// Read the pool registered under `participant_base` and start the resize
/// it needs, if any.
///
/// An error is a control plane that could not be read or a resize it
/// refused for another reason than a lack of room.
pub(super) fn step(
    control: &dyn ResizeControl,
    participant_base: &str,
    policy: &ResizePolicy,
    watch: &mut ResizeWatch,
) -> Result<Resize, String> {
    let Some(resize) = control.resize_snapshot(participant_base)? else {
        return Ok(Resize::Nothing);
    };
    if resize.failure.is_some() {
        // The control plane fenced the pool. Its adapter is replaced.
        return Ok(Resize::Nothing);
    }
    if resize.pending_generation.is_some() {
        watch.low_utilization_since = None;
        return Ok(Resize::Nothing);
    }
    let devices = control.device_snapshots(participant_base)?;
    if devices.is_empty() || devices.iter().any(|device| device.allocated_blocks == 0) {
        return Ok(Resize::Nothing);
    }
    let utilization_percent = devices
        .iter()
        .map(|device| {
            device
                .active_blocks
                .saturating_mul(100)
                .div_ceil(device.allocated_blocks)
        })
        .max()
        .unwrap_or_default();
    let reading = PoolReading {
        current: resize.current_block_count,
        floor: resize.minimum_block_count,
        maximum: resize.maximum_block_count,
        alignment: resize.resize_alignment_blocks,
        active: devices
            .iter()
            .map(|device| device.active_blocks)
            .max()
            .unwrap_or_default(),
        unmet: resize.unmet_demand_blocks,
        // How long a sequence of the backend can get is not the host's to
        // know. The policy then leaves a quarter of the pool as room.
        sequence_blocks: 0,
    };

    log::debug!(
        "KV pool of {participant_base}: {} of {} blocks leased ({utilization_percent}%), {} more \
         wanted, {} to {} allowed",
        reading.active,
        reading.current,
        reading.unmet,
        reading.floor,
        reading.maximum,
    );
    // A reservation the pool turned away is demand that leased blocks do not
    // show, so the pool grows for it without waiting for the threshold.
    let targets = if (utilization_percent >= policy.grow_utilization_percent
        || resize.unmet_demand_blocks != 0)
        && resize.current_block_count < resize.maximum_block_count
    {
        watch.low_utilization_since = None;
        reading.growth_targets()
    } else if utilization_percent <= policy.shrink_utilization_percent {
        let since = watch.low_utilization_since.get_or_insert_with(Instant::now);
        if since.elapsed() >= policy.shrink_idle
            && resize.current_block_count > resize.minimum_block_count
        {
            // A shrink the control plane does not admit is tried again at
            // every step: the timer is cleared only when one is started.
            let target = reading.shrink_target(
                policy.grow_utilization_percent,
                policy.shrink_utilization_percent,
            );
            if target.is_none() {
                // The pool holds no more than it should keep.
                watch.low_utilization_since = None;
            }
            target.into_iter().collect()
        } else {
            Vec::new()
        }
    } else {
        watch.low_utilization_since = None;
        Vec::new()
    };

    let mut refused = None;
    for target in targets {
        match control.request_resize(participant_base, target) {
            Ok(generation) => {
                watch.low_utilization_since = None;
                return Ok(Resize::Started { generation, target });
            }
            Err(error) if error.contains("resize was not admitted") => {
                refused = Some((target, error));
            }
            Err(error) => return Err(error),
        }
    }
    let Some((target, reason)) = refused.filter(|(target, _)| *target > reading.current) else {
        // No growth was asked for. A refused shrink is tried again at the
        // next step.
        return Ok(
            if reading.unmet != 0 && reading.current >= reading.maximum {
                Resize::AtMaximum {
                    maximum: reading.maximum,
                    unmet: reading.unmet,
                }
            } else {
                Resize::Nothing
            },
        );
    };
    // Every growth was refused. What the waiting reservation needs at least
    // is what reclaim is asked for.
    let missing = reading
        .reclaim_growth(Some(target))
        .map(|blocks| kv_block_bytes(&devices, blocks))
        .unwrap_or_default();
    Ok(Resize::GrowthRefused { missing, reason })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    const BASE: &str = "kapsl-demo-7-2";
    const BLOCK_BYTES: u64 = 4096;
    const FULL: &str = "managed KV resize was not admitted: the device is full";

    /// A control plane with one pool on one device. It admits a resize to
    /// at most `room` blocks.
    struct Pool {
        resize: Option<ManagedVllmKvResizeSnapshot>,
        active: u64,
        room: u64,
        asked: RefCell<Vec<u64>>,
    }

    impl Pool {
        /// A pool of `current` blocks between 288 and 9856, of which
        /// `active` are leased, that turned a reservation of `unmet`
        /// blocks away.
        fn new(current: u64, active: u64, unmet: u64) -> Self {
            Self {
                resize: Some(ManagedVllmKvResizeSnapshot {
                    minimum_block_count: 288,
                    current_block_count: current,
                    maximum_block_count: 9_856,
                    resize_alignment_blocks: 32,
                    unmet_demand_blocks: unmet,
                    ..Default::default()
                }),
                active,
                room: u64::MAX,
                asked: RefCell::default(),
            }
        }

        fn step(&self, policy: &ResizePolicy, watch: &mut ResizeWatch) -> Result<Resize, String> {
            step(self, BASE, policy, watch)
        }

        fn asked(&self) -> Vec<u64> {
            self.asked.borrow().clone()
        }
    }

    impl ResizeControl for Pool {
        fn resize_snapshot(
            &self,
            participant_base: &str,
        ) -> Result<Option<ManagedVllmKvResizeSnapshot>, String> {
            assert_eq!(participant_base, BASE);
            Ok(self.resize.clone())
        }

        fn device_snapshots(
            &self,
            _participant_base: &str,
        ) -> Result<Vec<ManagedVllmKvDeviceSnapshot>, String> {
            let current = self.resize.as_ref().unwrap().current_block_count;
            Ok(vec![ManagedVllmKvDeviceSnapshot {
                device_id: 3,
                total_blocks: 9_856,
                allocated_blocks: current,
                active_blocks: self.active,
                backing_bytes: current * BLOCK_BYTES,
                participant_active: true,
                ..Default::default()
            }])
        }

        fn request_resize(
            &self,
            _participant_base: &str,
            target_block_count: u64,
        ) -> Result<u64, String> {
            self.asked.borrow_mut().push(target_block_count);
            if target_block_count > self.room {
                return Err(FULL.to_string());
            }
            Ok(41)
        }
    }

    fn at_once() -> ResizePolicy {
        ResizePolicy {
            shrink_idle: Duration::ZERO,
            ..ResizePolicy::default()
        }
    }

    #[test]
    fn a_backend_without_a_resizable_pool_is_left_alone() {
        let mut pool = Pool::new(288, 0, 0);
        pool.resize = None;
        let mut watch = ResizeWatch::default();
        assert_eq!(pool.step(&at_once(), &mut watch), Ok(Resize::Nothing));

        // So is a pool the control plane fenced, and one that is resizing.
        let mut pool = Pool::new(1024, 0, 64);
        pool.resize.as_mut().unwrap().failure = Some("the worker did not answer".to_string());
        assert_eq!(pool.step(&at_once(), &mut watch), Ok(Resize::Nothing));
        let mut pool = Pool::new(1024, 0, 64);
        pool.resize.as_mut().unwrap().pending_generation = Some(7);
        assert_eq!(pool.step(&at_once(), &mut watch), Ok(Resize::Nothing));
        assert!(pool.asked().is_empty());
    }

    #[test]
    fn a_reservation_that_was_turned_away_grows_the_pool() {
        // 100 of 288 blocks are leased: far from full. The reservation of 64
        // blocks did not fit all the same, so the pool grows, with room.
        let pool = Pool::new(288, 100, 64);
        let mut watch = ResizeWatch::default();
        assert_eq!(
            pool.step(&ResizePolicy::default(), &mut watch),
            Ok(Resize::Started {
                generation: 41,
                target: 384
            })
        );

        // Without room for that much, the pool grows by what the
        // reservation needs.
        let mut pool = Pool::new(288, 100, 64);
        pool.room = 352;
        assert_eq!(
            pool.step(&ResizePolicy::default(), &mut watch),
            Ok(Resize::Started {
                generation: 41,
                target: 352
            })
        );
        assert_eq!(pool.asked(), [384, 352]);
    }

    #[test]
    fn a_growth_the_device_has_no_room_for_is_reported_for_reclaim() {
        let mut pool = Pool::new(288, 100, 64);
        pool.room = 288;
        let mut watch = ResizeWatch::default();
        assert_eq!(
            pool.step(&ResizePolicy::default(), &mut watch),
            Ok(Resize::GrowthRefused {
                missing: vec![(
                    MemoryDomain::Cuda { device_id: 3 },
                    64 * BLOCK_BYTES as usize
                )],
                reason: FULL.to_string(),
            })
        );
        assert_eq!(pool.asked(), [384, 352]);

        // A pool that is filling up grows too, but room for requests that
        // may come is not worth another model's memory.
        let mut pool = Pool::new(288, 240, 0);
        pool.room = 288;
        assert_eq!(
            pool.step(&ResizePolicy::default(), &mut watch),
            Ok(Resize::GrowthRefused {
                missing: Vec::new(),
                reason: FULL.to_string(),
            })
        );
        assert_eq!(pool.asked(), [384]);
    }

    #[test]
    fn a_reservation_that_waits_at_the_maximum_is_reported() {
        let pool = Pool::new(9_856, 9_800, 64);
        let mut watch = ResizeWatch::default();
        assert_eq!(
            pool.step(&ResizePolicy::default(), &mut watch),
            Ok(Resize::AtMaximum {
                maximum: 9_856,
                unmet: 64,
            })
        );
        // A full pool that turned nothing away is no news.
        let full = Pool::new(9_856, 9_856, 0);
        assert_eq!(
            full.step(&ResizePolicy::default(), &mut watch),
            Ok(Resize::Nothing)
        );
        assert!(pool.asked().is_empty() && full.asked().is_empty());

        // A reservation that never fits does not keep an unused pool large.
        let unused = Pool::new(9_856, 0, 9_900);
        assert_eq!(
            unused.step(&at_once(), &mut watch),
            Ok(Resize::Started {
                generation: 41,
                target: 288
            })
        );
    }

    #[test]
    fn a_pool_that_stays_underused_shrinks() {
        // The idle time runs from the first step that finds the pool
        // underused, and a busy pool in between starts it again.
        let policy = ResizePolicy {
            shrink_idle: Duration::from_millis(30),
            ..ResizePolicy::default()
        };
        let idle = Pool::new(1024, 0, 0);
        let mut watch = ResizeWatch::default();
        assert_eq!(idle.step(&policy, &mut watch), Ok(Resize::Nothing));
        let busy = Pool::new(1024, 512, 0);
        assert_eq!(busy.step(&policy, &mut watch), Ok(Resize::Nothing));
        std::thread::sleep(Duration::from_millis(40));
        assert_eq!(idle.step(&policy, &mut watch), Ok(Resize::Nothing));
        std::thread::sleep(Duration::from_millis(40));
        assert_eq!(
            idle.step(&policy, &mut watch),
            Ok(Resize::Started {
                generation: 41,
                target: 288
            })
        );
        assert_eq!(idle.asked(), [288]);
        assert!(busy.asked().is_empty());

        // A pool in use keeps what its sequences hold, with room.
        let used = Pool::new(1024, 100, 0);
        assert_eq!(
            used.step(&at_once(), &mut watch),
            Ok(Resize::Started {
                generation: 41,
                target: 288
            })
        );
        // A shrink that is refused waits, and is no growth to report.
        let mut held = Pool::new(1024, 0, 0);
        held.room = 0;
        assert_eq!(held.step(&at_once(), &mut watch), Ok(Resize::Nothing));
        assert_eq!(held.asked(), [288]);
        // A pool at its floor has nothing to give.
        let floor = Pool::new(288, 0, 0);
        assert_eq!(floor.step(&at_once(), &mut watch), Ok(Resize::Nothing));
        assert!(floor.asked().is_empty());
    }

    #[test]
    fn a_resize_refused_for_another_reason_is_an_error() {
        struct Broken;
        impl ResizeControl for Broken {
            fn resize_snapshot(
                &self,
                _participant_base: &str,
            ) -> Result<Option<ManagedVllmKvResizeSnapshot>, String> {
                Pool::new(288, 100, 64).resize_snapshot(BASE)
            }

            fn device_snapshots(
                &self,
                _participant_base: &str,
            ) -> Result<Vec<ManagedVllmKvDeviceSnapshot>, String> {
                Pool::new(288, 100, 64).device_snapshots(BASE)
            }

            fn request_resize(
                &self,
                _participant_base: &str,
                _target_block_count: u64,
            ) -> Result<u64, String> {
                Err("managed KV participant 'kapsl-demo-7-2:a' is not active".to_string())
            }
        }
        let mut watch = ResizeWatch::default();
        assert_eq!(
            step(&Broken, BASE, &ResizePolicy::default(), &mut watch),
            Err("managed KV participant 'kapsl-demo-7-2:a' is not active".to_string())
        );
    }
}
