//! How large a live-resize KV pool should be.
//!
//! The supervisor reads a pool on every tick and asks this module what to
//! resize it to. Nothing here touches a device, so the policy is tested
//! without one.
//!
//! A pool grows by what the reservation it turned away needs, or by a margin
//! when it is filling up, and shrinks to what its running sequences use plus
//! room for more. Every growth maps one segment and a shrink releases whole
//! segments, so the size of a growth is also the unit in which the pool can
//! later give memory back.

/// One reading of a live-resize pool. All counts are KV blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PoolReading {
    /// Blocks mapped now.
    pub(super) current: u64,
    /// Fewest blocks the pool may hold.
    pub(super) floor: u64,
    /// Most blocks the pool may hold.
    pub(super) maximum: u64,
    /// A resize target must be a multiple of this.
    pub(super) alignment: u64,
    /// Blocks leased to running sequences, on the fullest device.
    pub(super) active: u64,
    /// Blocks the last reservation the pool turned away needed. Zero when
    /// every recent reservation fitted.
    pub(super) unmet: u64,
    /// Blocks one sequence of `max_model_len` tokens takes.
    pub(super) sequence_blocks: u64,
}

impl PoolReading {
    fn aligned_up(&self, blocks: u64) -> u64 {
        let alignment = self.alignment.max(1);
        blocks.div_ceil(alignment).saturating_mul(alignment)
    }

    /// Room a growth adds beyond what is known to be needed: one full-length
    /// sequence, or a quarter of the pool once that is more. The quarter
    /// keeps the number of growths (and mapped segments) small on the way to
    /// a large pool.
    fn margin(&self) -> u64 {
        self.sequence_blocks.max(self.current / 4)
    }

    /// Block counts to try growing to, most wanted first. Empty when the
    /// pool is at its maximum.
    ///
    /// The first target adds the margin, or what the refused reservation
    /// needs when that is more. When a reservation is waiting and the first
    /// target is refused for memory, the second asks for no more than that
    /// reservation needs.
    pub(super) fn growth_targets(&self) -> Vec<u64> {
        let capped = |blocks: u64| self.aligned_up(blocks).min(self.maximum);
        let preferred = capped(self.current.saturating_add(self.unmet.max(self.margin())));
        let mut targets = vec![preferred];
        if self.unmet != 0 {
            let needed = capped(self.current.saturating_add(self.unmet));
            if needed < preferred {
                targets.push(needed);
            }
        }
        targets.retain(|target| *target > self.current);
        targets
    }

    /// Block count to shrink an underused pool to, or `None` when that would
    /// release nothing.
    ///
    /// An idle pool goes to its floor. A pool in use keeps what its running
    /// sequences hold plus room: enough that use sits halfway between the
    /// shrink and grow thresholds, and never less than one more full-length
    /// sequence. The coordinator rounds the target down to the end of a
    /// mapped segment and refuses it while the leases do not fit there.
    pub(super) fn shrink_target(
        &self,
        grow_utilization_percent: u64,
        shrink_utilization_percent: u64,
    ) -> Option<u64> {
        let floor = self.aligned_up(self.floor);
        let keep = if self.active == 0 {
            floor
        } else {
            let settle_percent = grow_utilization_percent
                .saturating_add(shrink_utilization_percent)
                .div_ceil(2)
                .clamp(1, 100);
            let for_utilization = self.active.saturating_mul(100).div_ceil(settle_percent);
            let for_next_sequence = self.active.saturating_add(self.sequence_blocks);
            self.aligned_up(for_utilization.max(for_next_sequence))
                .max(floor)
        };
        (keep < self.current).then_some(keep)
    }

    /// Blocks to ask reclaim for after the coordinator turned away every
    /// growth target, `refused` being the last one tried: the least a waiting
    /// reservation needs. `None` unless a reservation is in fact waiting:
    /// room for requests that may come is not worth another model's KV.
    pub(super) fn reclaim_growth(&self, refused: Option<u64>) -> Option<u64> {
        let target = refused.filter(|target| *target > self.current)?;
        (self.unmet != 0).then(|| target - self.current)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 1.5B pools of issues #326 and #327: 16-token blocks, a floor of
    /// 288 blocks, `max_model_len` 4096 (256 blocks), 32-block alignment.
    fn pool(current: u64, active: u64, unmet: u64) -> PoolReading {
        PoolReading {
            current,
            floor: 288,
            maximum: 9_856,
            alignment: 32,
            active,
            unmet,
            sequence_blocks: 256,
        }
    }

    /// What the supervisor does with a reading, without the waiting: grow to
    /// the first target while a reservation is refused or use is at the grow
    /// threshold.
    fn settle(mut current: u64, wanted: u64, per_request: u64) -> u64 {
        loop {
            let fitting = (current / per_request).min(wanted / per_request);
            let active = fitting * per_request;
            let unmet = if active < wanted { per_request } else { 0 };
            if unmet == 0 && active * 100 < current * 80 {
                return current;
            }
            let reading = pool(current, active, unmet);
            let Some(target) = reading.growth_targets().first().copied() else {
                return current;
            };
            current = target;
        }
    }

    #[test]
    fn a_refused_reservation_grows_the_pool_by_a_margin_not_a_full_step() {
        // Seven 640-token requests fill the floor; the eighth is refused.
        let reading = pool(288, 280, 40);
        // One full-length sequence more, then exactly what the request needs.
        assert_eq!(reading.growth_targets(), [544, 352]);
        // It used to be the floor plus 16 full-length sequences.
        assert!(544 < 288 + 16 * 256);
    }

    #[test]
    fn a_pool_that_is_filling_up_grows_by_the_margin_only() {
        // No reservation was refused, so there is no second, smaller target.
        assert_eq!(pool(288, 240, 0).growth_targets(), [544]);
        // A large pool grows by a quarter, so it gets there in few growths.
        assert_eq!(pool(2_048, 1_800, 0).growth_targets(), [2_560]);
    }

    #[test]
    fn a_reservation_larger_than_the_margin_gets_what_it_needs() {
        // 300 blocks refused: 288 + 300, rounded up to the alignment.
        assert_eq!(pool(288, 200, 300).growth_targets(), [608]);
    }

    #[test]
    fn growth_stops_at_the_maximum() {
        assert_eq!(pool(9_792, 9_700, 40).growth_targets(), [9_856]);
        assert!(pool(9_856, 9_856, 40).growth_targets().is_empty());
    }

    #[test]
    fn the_load_of_the_report_settles_far_below_the_old_step() {
        // Issue #327: eight concurrent 640-token requests (40 blocks each)
        // need 320 blocks, sixteen need 640. The pool went to 4,384 blocks.
        assert_eq!(settle(288, 8 * 40, 40), 544);
        assert_eq!(settle(288, 16 * 40, 40), 1_056);
    }

    #[test]
    fn an_idle_pool_shrinks_to_its_floor() {
        assert_eq!(pool(4_384, 0, 0).shrink_target(80, 25), Some(288));
        assert_eq!(pool(288, 0, 0).shrink_target(80, 25), None);
        // A floor off the alignment is rounded up, as the coordinator needs.
        let unaligned = PoolReading {
            floor: 300,
            ..pool(4_384, 0, 0)
        };
        assert_eq!(unaligned.shrink_target(80, 25), Some(320));
    }

    #[test]
    fn a_pool_in_use_keeps_what_it_uses_plus_room() {
        // 320 blocks in use. Halfway between 25% and 80% is 53%, which asks
        // for 604 blocks; that is more than one further sequence (576).
        assert_eq!(pool(2_048, 320, 0).shrink_target(80, 25), Some(608));
        // One request in use: room for one more full-length sequence.
        assert_eq!(pool(2_048, 40, 0).shrink_target(80, 25), Some(320));
        // Never below the floor.
        assert_eq!(pool(2_048, 8, 0).shrink_target(80, 25), Some(288));
    }

    #[test]
    fn a_pool_already_at_that_size_is_left_alone() {
        assert_eq!(pool(320, 40, 0).shrink_target(80, 25), None);
        assert_eq!(pool(608, 320, 0).shrink_target(80, 25), None);
    }

    #[test]
    fn a_shrink_never_leaves_the_pool_at_the_grow_threshold() {
        for active in [40u64, 320, 640, 1_500, 4_000] {
            let reading = pool(9_856, active, 0);
            let kept = reading.shrink_target(80, 25).expect("a shrink");
            let utilization = active * 100 / kept;
            assert!(utilization < 80, "{active} of {kept} would grow again");
        }
    }

    #[test]
    fn reclaim_is_asked_for_the_least_a_waiting_reservation_needs() {
        let reading = pool(320, 300, 40);
        let targets = reading.growth_targets();
        let least = *targets.last().expect("a growth target");
        assert_eq!(least, 384);
        assert_eq!(reading.reclaim_growth(Some(least)), Some(64));
    }

    #[test]
    fn reclaim_is_not_asked_without_a_waiting_reservation_or_a_growth() {
        // Use at the grow threshold alone is not worth another model's KV.
        assert_eq!(pool(320, 300, 0).reclaim_growth(Some(640)), None);
        // Nothing was refused, or the refused target was a shrink.
        assert_eq!(pool(320, 300, 40).reclaim_growth(None), None);
        assert_eq!(pool(640, 0, 40).reclaim_growth(Some(320)), None);
        assert_eq!(pool(320, 0, 40).reclaim_growth(Some(320)), None);
    }
}
