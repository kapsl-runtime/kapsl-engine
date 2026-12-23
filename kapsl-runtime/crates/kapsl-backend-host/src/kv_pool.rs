//! Engine-owned CUDA KV pools for in-process backend packs.
//!
//! A pack whose KV memory comes from the engine asks for a pool with the
//! geometry of its model. The engine allocates the blocks and the block table
//! and keeps every reservation's bookkeeping, attributed to the model and
//! replica in the process-wide device pool. The pack receives a device
//! pointer, the block-table geometry and the reservations it asks for.
//!
//! The KV blocks behind that pointer come from the device's fixed arena, or,
//! with elastic KV (`metadata.serving.kv.live_resize`), from the model's own
//! elastic pool, which maps and unmaps GPU memory as sequences come and go.
//! The pack sees no difference: block `n` is `n` block sizes above the base
//! either way. An elastic pool also holds the block table, in its first
//! blocks, so such a model takes nothing from the arena and loads on a device
//! that has none.

#[cfg(any(feature = "gpu-device-pool", test))]
use std::collections::HashMap;

/// The geometry a pack asks a pool for, checked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct KvPoolGeometry {
    pub(crate) device_id: usize,
    /// Physical blocks across layers: one block holds K and V of one layer.
    pub(crate) requested_blocks: usize,
    pub(crate) block_size_tokens: usize,
    pub(crate) num_layers: usize,
    pub(crate) num_kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) element_bytes: usize,
    pub(crate) max_blocks_per_sequence: usize,
    pub(crate) max_sequences: usize,
}

impl KvPoolGeometry {
    /// A geometry the engine's pools can serve: no zero dimension, equal K
    /// and V head dimensions and f16 elements.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn checked(
        device_id: u32,
        requested_blocks: u64,
        block_size_tokens: u32,
        num_layers: u32,
        num_kv_heads: u32,
        key_head_dim: u32,
        value_head_dim: u32,
        element_bytes: u32,
        max_blocks_per_sequence: u32,
        max_sequences: u32,
    ) -> Result<Self, String> {
        if requested_blocks == 0
            || block_size_tokens == 0
            || num_layers == 0
            || num_kv_heads == 0
            || key_head_dim == 0
            || max_blocks_per_sequence == 0
            || max_sequences == 0
        {
            return Err("shared KV geometry contains a zero dimension".to_string());
        }
        if key_head_dim != value_head_dim {
            return Err(format!(
                "shared KV requires equal K/V head dimensions, got {key_head_dim}/{value_head_dim}"
            ));
        }
        if element_bytes != 2 {
            return Err(format!(
                "shared KV requires f16 elements, got {element_bytes} bytes"
            ));
        }
        let size = |value: u64, what: &str| {
            usize::try_from(value).map_err(|_| format!("shared KV {what} exceed this platform"))
        };
        Ok(Self {
            device_id: size(u64::from(device_id), "device ids")?,
            requested_blocks: size(requested_blocks, "blocks")?,
            block_size_tokens: size(u64::from(block_size_tokens), "block sizes")?,
            num_layers: size(u64::from(num_layers), "layers")?,
            num_kv_heads: size(u64::from(num_kv_heads), "heads")?,
            head_dim: size(u64::from(key_head_dim), "head dimensions")?,
            element_bytes: size(u64::from(element_bytes), "elements")?,
            max_blocks_per_sequence: size(u64::from(max_blocks_per_sequence), "blocks")?,
            max_sequences: size(u64::from(max_sequences), "sequences")?,
        })
    }

    /// Entries of one sequence slot in the block table: every layer's
    /// blocks, one layer after the other.
    pub(crate) fn sequence_stride(&self) -> Option<usize> {
        self.num_layers.checked_mul(self.max_blocks_per_sequence)
    }
}

#[cfg(any(feature = "gpu-device-pool", test))]
#[derive(Debug, Default)]
struct SequenceReservation {
    layers: Vec<Vec<u32>>,
    logical_blocks: usize,
}

/// CPU-side ownership and block-table mirror. Kept independent of CUDA so the
/// grow/release invariants can be certified on every CI runner.
#[derive(Debug)]
#[cfg(any(feature = "gpu-device-pool", test))]
pub(crate) struct ReservationBook {
    num_layers: usize,
    max_blocks_per_sequence: usize,
    sequence_slots: usize,
    sequences: HashMap<u64, SequenceReservation>,
    slot_owners: Vec<Option<u64>>,
    combined_host: Vec<u32>,
    dirty: bool,
}

#[cfg(any(feature = "gpu-device-pool", test))]
impl ReservationBook {
    pub(crate) fn new(
        num_layers: usize,
        max_blocks_per_sequence: usize,
        sequence_slots: usize,
    ) -> Self {
        let sequence_slots = sequence_slots.max(1);
        let sequence_stride = num_layers.saturating_mul(max_blocks_per_sequence);
        Self {
            num_layers,
            max_blocks_per_sequence,
            sequence_slots,
            sequences: HashMap::new(),
            slot_owners: vec![None; sequence_slots],
            combined_host: vec![0; sequence_slots.saturating_mul(sequence_stride)],
            dirty: true,
        }
    }

    fn sequence_stride(&self) -> usize {
        self.num_layers.saturating_mul(self.max_blocks_per_sequence)
    }

    /// Fresh blocks a sequence needs to hold `logical_blocks`.
    pub(crate) fn growth_blocks(
        &self,
        sequence_id: u64,
        logical_blocks: usize,
    ) -> Result<usize, String> {
        if logical_blocks == 0 || logical_blocks > self.max_blocks_per_sequence {
            return Err(format!(
                "logical block request {logical_blocks} exceeds per-sequence limit {}",
                self.max_blocks_per_sequence
            ));
        }
        let current = self.logical_blocks(sequence_id);
        if logical_blocks < current {
            return Err(format!(
                "shared KV reservations are grow-only: sequence {sequence_id} owns {current} blocks, requested {logical_blocks}"
            ));
        }
        logical_blocks
            .saturating_sub(current)
            .checked_mul(self.num_layers)
            .ok_or_else(|| "shared KV growth size overflow".to_string())
    }

    pub(crate) fn logical_blocks(&self, sequence_id: u64) -> usize {
        self.sequences
            .get(&sequence_id)
            .map(|reservation| reservation.logical_blocks)
            .unwrap_or(0)
    }

    /// The slot `sequence_id` holds, if it holds one.
    pub(crate) fn slot_of(&self, sequence_id: u64) -> Option<usize> {
        self.slot_owners
            .iter()
            .position(|owner| *owner == Some(sequence_id))
    }

    pub(crate) fn commit_growth(
        &mut self,
        sequence_id: u64,
        slot: usize,
        logical_blocks: usize,
        fresh_blocks: Vec<u32>,
    ) -> Result<(), String> {
        if slot >= self.sequence_slots {
            return Err(format!(
                "sequence slot {slot} exceeds slot count {}",
                self.sequence_slots
            ));
        }
        if let Some(owner) = self.slot_owners[slot] {
            if owner != sequence_id {
                return Err(format!(
                    "sequence slot {slot} is still owned by sequence {owner}"
                ));
            }
        }
        if let Some(existing) = self.slot_of(sequence_id) {
            if existing != slot {
                return Err(format!(
                    "sequence {sequence_id} already owns slot {existing}, cannot move it to slot {slot}"
                ));
            }
        }
        let required = self.growth_blocks(sequence_id, logical_blocks)?;
        if fresh_blocks.len() != required {
            return Err(format!(
                "shared KV growth supplied {} blocks, expected {required}",
                fresh_blocks.len()
            ));
        }

        let sequence_stride = self.sequence_stride();
        let reservation =
            self.sequences
                .entry(sequence_id)
                .or_insert_with(|| SequenceReservation {
                    layers: vec![Vec::new(); self.num_layers],
                    logical_blocks: 0,
                });
        let previous = reservation.logical_blocks;
        let delta = logical_blocks.saturating_sub(previous);
        for layer in 0..self.num_layers {
            let start = layer.saturating_mul(delta);
            reservation.layers[layer]
                .extend_from_slice(&fresh_blocks[start..start.saturating_add(delta)]);
        }
        reservation.logical_blocks = logical_blocks;
        self.slot_owners[slot] = Some(sequence_id);

        let sequence_base = slot.saturating_mul(sequence_stride);
        for layer in 0..self.num_layers {
            let layer_base = sequence_base + layer.saturating_mul(self.max_blocks_per_sequence);
            self.combined_host[layer_base..layer_base + logical_blocks]
                .copy_from_slice(&reservation.layers[layer][..logical_blocks]);
        }
        self.dirty = true;
        Ok(())
    }

    pub(crate) fn rollback_growth(
        &mut self,
        sequence_id: u64,
        slot: usize,
        previous: usize,
    ) -> Vec<u32> {
        let Some(reservation) = self.sequences.get_mut(&sequence_id) else {
            return Vec::new();
        };
        let current = reservation.logical_blocks;
        if previous >= current {
            return Vec::new();
        }
        let mut released = Vec::new();
        for layer in &mut reservation.layers {
            released.extend(layer.drain(previous..));
        }
        reservation.logical_blocks = previous;

        let sequence_base =
            slot.saturating_mul(self.num_layers.saturating_mul(self.max_blocks_per_sequence));
        for layer in 0..self.num_layers {
            let layer_base = sequence_base + layer.saturating_mul(self.max_blocks_per_sequence);
            self.combined_host[layer_base + previous..layer_base + current].fill(0);
        }
        if previous == 0 {
            self.sequences.remove(&sequence_id);
            if self.slot_owners.get(slot) == Some(&Some(sequence_id)) {
                self.slot_owners[slot] = None;
            }
        }
        self.dirty = true;
        released
    }

    pub(crate) fn release(&mut self, sequence_id: u64) -> Vec<u32> {
        let Some(reservation) = self.sequences.remove(&sequence_id) else {
            return Vec::new();
        };
        if let Some(slot) = self.slot_of(sequence_id) {
            self.slot_owners[slot] = None;
            let start = slot.saturating_mul(self.sequence_stride());
            let end = start.saturating_add(self.sequence_stride());
            self.combined_host[start..end].fill(0);
            self.dirty = true;
        }
        reservation.layers.into_iter().flatten().collect()
    }

    pub(crate) fn contains(&self, sequence_id: u64) -> bool {
        self.sequences.contains_key(&sequence_id)
    }

    /// The table as the device should hold it.
    pub(crate) fn table(&self) -> &[u32] {
        &self.combined_host
    }

    pub(crate) fn is_dirty(&self) -> bool {
        self.dirty
    }

    pub(crate) fn mark_uploaded(&mut self) {
        self.dirty = false;
    }
}

/// Where the block table sits when it lives in the model's elastic pool.
/// Block 0 belongs to no sequence: table entries that are not reserved name
/// it, so it must stay mapped and no sequence may write to it. The table
/// takes the blocks after it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(any(feature = "gpu-device-pool", test))]
pub(crate) struct PoolTableLayout {
    table_blocks: usize,
}

#[cfg(any(feature = "gpu-device-pool", test))]
impl PoolTableLayout {
    pub(crate) fn new(table_bytes: usize, bytes_per_block: usize) -> Self {
        Self {
            table_blocks: table_bytes.div_ceil(bytes_per_block.max(1)),
        }
    }

    /// Blocks no sequence may own: block 0 and the table's.
    pub(crate) fn reserved_blocks(&self) -> usize {
        self.table_blocks.saturating_add(1)
    }

    /// The pool must have handed out exactly its lowest blocks, in order:
    /// the table is one run of memory that starts at block 1.
    pub(crate) fn check(&self, blocks: &[u32]) -> Result<(), String> {
        let lowest = blocks.len() == self.reserved_blocks()
            && blocks
                .iter()
                .enumerate()
                .all(|(index, block)| *block as usize == index);
        if lowest {
            Ok(())
        } else {
            Err(format!(
                "elastic KV pool did not hand out its first {} blocks for the block table",
                self.reserved_blocks()
            ))
        }
    }
}

#[cfg(feature = "gpu-device-pool")]
mod cuda;
#[cfg(feature = "gpu-device-pool")]
pub(crate) use cuda::{KvPoolHost, SharedKvPool};
#[cfg(all(feature = "gpu-device-pool", unix))]
mod imported;
#[cfg(all(feature = "gpu-device-pool", unix))]
pub(crate) use imported::ImportedKvSpec;

#[cfg(test)]
mod tests;
