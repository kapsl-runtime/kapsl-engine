//! The KV memory one request is planned to take when its backend states none.

use crate::runtime::memory::{MemoryClaim, MemoryPlan};
use kapsl_engine_api::InferenceRequest;

const KV_BYTES_PER_BLOCK: usize = 2 * 1024 * 1024;
const KV_BLOCK_SIZE: usize = 16;

/// A request-time KV reservation for a backend that reports where its KV cache
/// lives but not what one request takes: two mebibytes for every sixteen tokens
/// of prompt and output, on each of `templates`, the KV rows of the backend's
/// load report.
pub(crate) fn request_kv_plan(request: &InferenceRequest, templates: &[MemoryClaim]) -> MemoryPlan {
    let max_new_tokens = request
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.max_new_tokens)
        .map(|tokens| tokens as usize)
        .unwrap_or(512);
    // Integer-token packets contain one token per element; UTF-8/byte
    // prompts can tokenize to at most one token per input byte. Auxiliary
    // tensors (attention masks, media, etc.) do not create KV positions.
    let element_bytes = request.input.dtype.size_bytes().max(1);
    let input_tokens = request
        .input
        .data
        .len()
        .saturating_add(element_bytes - 1)
        .saturating_div(element_bytes);
    let tokens = input_tokens.saturating_add(max_new_tokens).max(1);
    let blocks = tokens
        .saturating_add(KV_BLOCK_SIZE - 1)
        .saturating_div(KV_BLOCK_SIZE);

    let mut plan = MemoryPlan::new();
    for template in templates {
        let mut claim = template.clone();
        claim.bytes = blocks.saturating_mul(KV_BYTES_PER_BLOCK);
        plan.push(claim);
    }
    plan
}

#[cfg(test)]
mod tests {
    use super::{request_kv_plan, KV_BYTES_PER_BLOCK};
    use crate::runtime::memory::{MemoryAllocationClass, MemoryClaim, MemoryDomain, MemoryOwner};
    use kapsl_engine_api::{BinaryTensorPacket, InferenceRequest, TensorDtype};

    fn four_byte_prompt() -> InferenceRequest {
        InferenceRequest {
            input: BinaryTensorPacket {
                shape: vec![1],
                dtype: TensorDtype::Uint8,
                data: vec![1, 2, 3, 4],
            },
            additional_inputs: Vec::new(),
            session_id: None,
            metadata: None,
            cancellation: None,
        }
    }

    #[test]
    fn a_cuda_kv_template_plans_the_request_on_its_device_only() {
        let device_id = 4252;
        let template = MemoryClaim::runtime_allocation(
            MemoryDomain::Cuda { device_id },
            MemoryOwner::new(77, 1),
            MemoryAllocationClass::KvCache,
            "legacy:cuda-kv",
            0,
        );
        let plan = request_kv_plan(&four_byte_prompt(), &[template]);

        // Four prompt bytes and 512 new tokens by default: 516 tokens, which
        // is 33 blocks of sixteen.
        assert_eq!(plan.claims().len(), 1);
        assert!(plan.claims().iter().all(|claim| {
            claim.domain == MemoryDomain::Cuda { device_id }
                && claim.bytes == 33 * KV_BYTES_PER_BLOCK
        }));
    }

    #[test]
    fn a_backend_without_a_kv_row_plans_nothing() {
        assert!(request_kv_plan(&four_byte_prompt(), &[])
            .claims()
            .is_empty());
    }
}
