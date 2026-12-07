//! Checks at registration: managed base ids, shared-pool profiles and
//! attachments.

use crate::runtime::kv::control::{CoordinatorState, ParticipantRecord};
#[cfg(any(all(feature = "gpu-device-pool", target_os = "linux"), test))]
use kapsl_kv_abi::KvAdapterProfile;
use kapsl_kv_abi::{KvContractError, KvFeature, KvSharedPoolAttachment};
use std::collections::BTreeSet;

pub(super) fn participant_matches_managed_base(
    participant_id: &str,
    participant_base: &str,
) -> bool {
    participant_id == participant_base
        || participant_id
            .strip_prefix(participant_base)
            .is_some_and(|suffix| suffix.starts_with(':'))
}

pub(super) fn managed_bases_overlap(left: &str, right: &str) -> bool {
    participant_matches_managed_base(left, right) || participant_matches_managed_base(right, left)
}

pub(super) fn managed_participant_id_locked(
    state: &CoordinatorState,
    participant_base: &str,
) -> Result<Option<String>, String> {
    let mut matches = state.participants.keys().filter(|participant_id| {
        participant_matches_managed_base(participant_id, participant_base)
    });
    let Some(participant_id) = matches.next().cloned() else {
        return Ok(None);
    };
    if matches.next().is_some() {
        return Err(format!(
            "multiple live KV participants match managed base '{participant_base}'"
        ));
    }
    Ok(Some(participant_id))
}

/// Parse exact adapter/backend tuples produced by the hardware conformance
/// suite. This is an operator allowlist, not remote attestation: the local
/// control socket remains the trust boundary for participant identity.
#[cfg(any(test, all(feature = "gpu-device-pool", target_os = "linux")))]
pub(crate) fn parse_shared_pool_profiles(
    values: &[String],
) -> Result<BTreeSet<KvAdapterProfile>, String> {
    values
        .iter()
        .map(|value| {
            let fields = value.split(',').map(str::trim).collect::<Vec<_>>();
            if fields.len() != 4 {
                return Err(format!(
                    "invalid --kv-shared-pool-profile '{value}': expected adapter_id,adapter_version,backend_version,profile_id"
                ));
            }
            let profile = KvAdapterProfile {
                adapter_id: fields[0].to_string(),
                adapter_version: fields[1].to_string(),
                backend_version: fields[2].to_string(),
                profile_id: fields[3].to_string(),
            };
            profile.validate().map_err(|error| {
                format!("invalid --kv-shared-pool-profile '{value}': {error}")
            })?;
            Ok(profile)
        })
        .collect()
}

pub(super) fn validate_shared_attachment(
    record: &ParticipantRecord,
    attachment: &KvSharedPoolAttachment,
) -> Result<(), KvContractError> {
    attachment.validate()?;
    if record.receipt.participant_epoch != attachment.participant_epoch {
        return Err(KvContractError::invalid_request(
            "shared-pool attachment epoch does not match the registration receipt",
        ));
    }
    if !record
        .registration
        .capabilities
        .features
        .contains(&KvFeature::ExternalPoolAttachment)
    {
        return Err(KvContractError::invalid_capabilities(
            "participant did not advertise external shared-pool attachment",
        ));
    }
    let binding = record
        .receipt
        .shared_pools
        .iter()
        .find(|binding| binding.binding_id == attachment.binding_id)
        .ok_or_else(|| {
            KvContractError::invalid_request(
                "attachment references a binding outside the registration receipt",
            )
        })?;
    let expected_bytes = binding
        .block_count
        .checked_mul(binding.bytes_per_block)
        .ok_or_else(|| KvContractError::Internal {
            message: "validated shared-pool byte size overflowed".to_string(),
        })?;
    if attachment.imported_bytes != expected_bytes {
        return Err(KvContractError::invalid_request(format!(
            "attachment imported {} bytes for binding '{}', expected {expected_bytes}",
            attachment.imported_bytes, binding.binding_id
        )));
    }
    let expected_mapped_bytes = binding.elastic.as_ref().map(|elastic| {
        elastic
            .mapped_block_count
            .checked_mul(binding.bytes_per_block)
            .expect("validated elastic binding byte size")
    });
    if attachment.mapped_bytes != expected_mapped_bytes {
        return Err(KvContractError::invalid_request(format!(
            "attachment mapped-byte evidence for binding '{}' does not match the provisioned physical prefix",
            binding.binding_id
        )));
    }

    let topology = record
        .registration
        .topology
        .as_ref()
        .expect("validated shared-pool registration has structured topology");
    if attachment.shard.tensor_parallel_world_size != topology.shard.tensor_parallel_world_size
        || attachment.shard.pipeline_parallel_world_size
            != topology.shard.pipeline_parallel_world_size
    {
        return Err(KvContractError::invalid_topology(
            "attachment shard world sizes do not match the registered topology",
        ));
    }

    let bound_groups = binding.group_ids.iter().collect::<BTreeSet<_>>();
    let expected_layers = topology
        .cache_groups
        .iter()
        .filter(|group| bound_groups.contains(&group.group_id))
        .flat_map(|group| {
            group
                .layers
                .iter()
                .map(|layer| (group.group_id.as_str(), layer.index, layer.name.as_deref()))
        })
        .collect::<BTreeSet<_>>();
    // A striped binding (KV ABI 1.6) imports one range per stripe; each view
    // names its stripe and must fit that stripe's share of the import. The
    // ABI leaves this check to the coordinator.
    let stripe_count = binding
        .elastic
        .as_ref()
        .and_then(|elastic| elastic.stripe_count);
    let view_limit_bytes = match stripe_count {
        Some(stripes) => attachment.imported_bytes / u64::from(stripes),
        None => attachment.imported_bytes,
    };
    let mut attached_layers = BTreeSet::new();
    for view in &attachment.views {
        let end = view
            .offset_bytes
            .checked_add(view.length_bytes)
            .expect("attachment validation checked view overflow");
        if view.stripe >= stripe_count.unwrap_or(1) {
            return Err(KvContractError::invalid_request(format!(
                "attachment view for group '{}' layer {} names stripe {} outside binding '{}'",
                view.group_id, view.layer.index, view.stripe, binding.binding_id
            )));
        }
        if end > view_limit_bytes {
            return Err(KvContractError::invalid_request(format!(
                "attachment view for group '{}' layer {} exceeds binding '{}'",
                view.group_id, view.layer.index, binding.binding_id
            )));
        }
        attached_layers.insert((
            view.group_id.as_str(),
            view.layer.index,
            view.layer.name.as_deref(),
        ));
    }
    if attached_layers != expected_layers {
        return Err(KvContractError::invalid_request(
            "attachment views do not cover the binding's registered cache layers",
        ));
    }

    let activation = record
        .shared_activation
        .as_ref()
        .expect("shared participant has activation state");
    if activation
        .attachments
        .values()
        .any(|existing| existing.profile != attachment.profile)
    {
        return Err(KvContractError::invalid_request(
            "all participant bindings must use the same certified adapter profile",
        ));
    }
    if record.registration.adapter_profile.as_ref() != Some(&attachment.profile) {
        return Err(KvContractError::invalid_request(
            "attachment profile does not match the profile declared before provisioning",
        ));
    }
    if activation.attachments.values().any(|existing| {
        existing.binding_id != attachment.binding_id
            && record
                .receipt
                .shared_pools
                .iter()
                .find(|binding| binding.binding_id == existing.binding_id)
                .is_some_and(|existing_binding| {
                    existing_binding.capacity_pool_id == binding.capacity_pool_id
                        && existing.shard.tensor_parallel_rank
                            == attachment.shard.tensor_parallel_rank
                        && existing.shard.pipeline_parallel_rank
                            == attachment.shard.pipeline_parallel_rank
                })
    }) {
        return Err(KvContractError::invalid_request(
            "replicas of one capacity pool must attach from distinct parallel ranks",
        ));
    }
    Ok(())
}
