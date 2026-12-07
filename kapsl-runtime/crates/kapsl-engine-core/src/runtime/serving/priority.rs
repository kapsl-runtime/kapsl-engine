//! Which scheduler queue a request goes to.
//!
//! Latency-critical requests are taken first, never wait behind throughput
//! work at admission, and are served under Emergency memory pressure.
//! Throughput requests wait while latency-critical ones are queued and are the
//! ones rejected under Emergency pressure. An explicit priority always wins;
//! otherwise the request's deadline and shape decide.

use kapsl_engine_api::{InferenceRequest, OpenAiWireMetadata, RequestMetadata};
use kapsl_scheduler::Priority;

/// A deadline shorter than this many milliseconds asks for the
/// latency-critical queue.
pub const LATENCY_DEADLINE_MS: u64 = 250;

/// A call with more independent items than this (embedding inputs, rerank
/// documents, batch rows) is bulk work for the throughput queue.
pub const BULK_ITEMS: usize = 4;

/// A non-streamed generation asking for more tokens than this is bulk work
/// for the throughput queue.
pub const LONG_GENERATION_TOKENS: u32 = 1024;

/// What a protocol adapter knows about the size of a call, for the queue
/// choice. Only the adapter knows whether its caller reads a stream and how
/// many items the whole call carries: one call can become several engine
/// requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RequestLoad {
    /// The caller reads the output as a stream while it is produced.
    pub streaming: bool,
    /// Independent items in the whole call; at least 1.
    pub items: usize,
    /// Tokens the caller asked to generate, when it said.
    pub max_new_tokens: Option<u32>,
}

impl RequestLoad {
    /// A call of `items` independent items, not streamed, generating nothing.
    pub fn items(items: usize) -> Self {
        Self {
            streaming: false,
            items: items.max(1),
            max_new_tokens: None,
        }
    }

    /// One generation request: one item and the requested length.
    pub fn generation(streaming: bool, max_new_tokens: Option<u32>) -> Self {
        Self {
            streaming,
            items: 1,
            max_new_tokens,
        }
    }

    /// An estimate for generic tensor requests (`/infer`, gRPC, MCP): the
    /// rows of a batched input (rank 2 or more) or the main input plus its
    /// numbered companions (`text.1`, `document.0`, ...), whichever is larger,
    /// and the generation length from the metadata.
    pub fn of_request(request: &InferenceRequest, streaming: bool) -> Self {
        let shape = &request.input.shape;
        let batch_rows = if shape.len() >= 2 {
            usize::try_from(shape[0]).ok().filter(|rows| *rows > 0)
        } else {
            None
        }
        .unwrap_or(1);
        let numbered = request
            .additional_inputs
            .iter()
            .filter(|named| is_numbered_input(&named.name))
            .count();
        Self {
            streaming,
            items: batch_rows.max(1 + numbered),
            max_new_tokens: request
                .metadata
                .as_ref()
                .and_then(|metadata| metadata.max_new_tokens),
        }
    }
}

/// `base.<index>`: one of several inputs of the same kind.
fn is_numbered_input(name: &str) -> bool {
    name.rsplit_once('.').is_some_and(|(base, index)| {
        !base.is_empty() && !index.is_empty() && index.bytes().all(|b| b.is_ascii_digit())
    })
}

/// The queue for a request with this metadata and load.
pub fn request_priority(metadata: Option<&RequestMetadata>, load: RequestLoad) -> Priority {
    classify(
        metadata.and_then(|metadata| metadata.priority),
        metadata.and_then(|metadata| metadata.timeout_ms),
        load,
    )
}

/// The queue for an OpenAI wire request with this metadata and load.
pub fn openai_wire_priority(metadata: Option<&OpenAiWireMetadata>, load: RequestLoad) -> Priority {
    classify(
        metadata.and_then(|metadata| metadata.priority),
        metadata.and_then(|metadata| metadata.timeout_ms),
        load,
    )
}

/// In order: an explicit priority (0 = latency-critical, anything else =
/// throughput); a deadline under [`LATENCY_DEADLINE_MS`] for latency-critical;
/// more than [`BULK_ITEMS`] items for throughput, streamed or not (a streamed
/// batch is still bulk work); a streamed response for latency-critical, however
/// long (someone is reading the tokens); more than [`LONG_GENERATION_TOKENS`]
/// requested tokens for throughput; latency-critical otherwise.
fn classify(explicit: Option<u8>, timeout_ms: Option<u64>, load: RequestLoad) -> Priority {
    match explicit {
        Some(0) => return Priority::LatencyCritical,
        Some(_) => return Priority::Throughput,
        None => {}
    }
    if timeout_ms.is_some_and(|ms| ms > 0 && ms < LATENCY_DEADLINE_MS) {
        return Priority::LatencyCritical;
    }
    if load.items > BULK_ITEMS {
        return Priority::Throughput;
    }
    if load.streaming {
        return Priority::LatencyCritical;
    }
    if load
        .max_new_tokens
        .is_some_and(|tokens| tokens > LONG_GENERATION_TOKENS)
    {
        return Priority::Throughput;
    }
    Priority::LatencyCritical
}

#[cfg(test)]
mod tests {
    use super::*;
    use kapsl_engine_api::{BinaryTensorPacket, NamedTensor, TensorDtype};

    const LC: Priority = Priority::LatencyCritical;
    const TP: Priority = Priority::Throughput;

    fn metadata(priority: Option<u8>, timeout_ms: Option<u64>) -> RequestMetadata {
        RequestMetadata {
            priority,
            timeout_ms,
            ..RequestMetadata::default()
        }
    }

    fn text(value: &str) -> BinaryTensorPacket {
        BinaryTensorPacket::new(
            vec![1, value.len() as i64],
            TensorDtype::Utf8,
            value.as_bytes().to_vec(),
        )
        .expect("text tensor")
    }

    fn floats(shape: Vec<i64>) -> BinaryTensorPacket {
        let elements: i64 = shape.iter().product();
        BinaryTensorPacket::new(shape, TensorDtype::Float32, vec![0; elements as usize * 4])
            .expect("float tensor")
    }

    #[test]
    fn explicit_priority_wins_both_ways() {
        let bulk = RequestLoad::items(64);
        let stream = RequestLoad::generation(true, None);
        assert_eq!(request_priority(Some(&metadata(Some(0), None)), bulk), LC);
        assert_eq!(request_priority(Some(&metadata(Some(1), None)), stream), TP);
        assert_eq!(
            request_priority(Some(&metadata(Some(7), Some(10))), stream),
            TP
        );
    }

    #[test]
    fn small_unmarked_requests_are_latency_critical() {
        // The old heuristic's "light input" rule put these first; they still
        // are, now because they are small and not because of their bytes.
        assert_eq!(request_priority(None, RequestLoad::items(1)), LC);
        assert_eq!(request_priority(None, RequestLoad::items(BULK_ITEMS)), LC);
        assert_eq!(
            request_priority(None, RequestLoad::generation(false, Some(256))),
            LC
        );
        assert_eq!(
            request_priority(None, RequestLoad::generation(false, None)),
            LC
        );
    }

    #[test]
    fn bulk_unmarked_requests_are_throughput() {
        assert_eq!(
            request_priority(None, RequestLoad::items(BULK_ITEMS + 1)),
            TP
        );
        assert_eq!(
            request_priority(
                None,
                RequestLoad::generation(false, Some(LONG_GENERATION_TOKENS + 1))
            ),
            TP
        );
        assert_eq!(
            request_priority(
                None,
                RequestLoad::generation(false, Some(LONG_GENERATION_TOKENS))
            ),
            LC
        );
    }

    #[test]
    fn streams_and_short_deadlines_stay_latency_critical() {
        let long_stream = RequestLoad::generation(true, Some(8192));
        assert_eq!(request_priority(None, long_stream), LC);
        // A streamed batch is still bulk work.
        let streamed_batch = RequestLoad {
            streaming: true,
            ..RequestLoad::items(BULK_ITEMS + 1)
        };
        assert_eq!(request_priority(None, streamed_batch), TP);
        let short_deadline = metadata(None, Some(LATENCY_DEADLINE_MS - 1));
        assert_eq!(
            request_priority(Some(&short_deadline), RequestLoad::items(64)),
            LC
        );
        // A deadline at the limit, or a zero (unset) one, decides nothing.
        let at_limit = metadata(None, Some(LATENCY_DEADLINE_MS));
        assert_eq!(
            request_priority(Some(&at_limit), RequestLoad::items(64)),
            TP
        );
        let zero = metadata(None, Some(0));
        assert_eq!(request_priority(Some(&zero), RequestLoad::items(64)), TP);
    }

    #[test]
    fn openai_wire_metadata_follows_the_same_rules() {
        let explicit = OpenAiWireMetadata {
            request_id: None,
            timeout_ms: None,
            priority: Some(1),
        };
        let short = RequestLoad::generation(false, Some(16));
        assert_eq!(openai_wire_priority(Some(&explicit), short), TP);
        assert_eq!(openai_wire_priority(None, short), LC);
        assert_eq!(
            openai_wire_priority(None, RequestLoad::generation(false, Some(4096))),
            TP
        );
    }

    #[test]
    fn request_load_counts_batch_rows_and_numbered_inputs() {
        let prompt = InferenceRequest::new(text("hello"));
        assert_eq!(RequestLoad::of_request(&prompt, false).items, 1);

        let images = InferenceRequest::new(floats(vec![8, 3, 2, 2]));
        assert_eq!(RequestLoad::of_request(&images, false).items, 8);

        // A rank-1 tensor's length is not a batch.
        let tokens = InferenceRequest::new(floats(vec![512]));
        assert_eq!(RequestLoad::of_request(&tokens, false).items, 1);

        let mut texts = InferenceRequest::new(text("a"));
        texts.additional_inputs = (1..6)
            .map(|index| NamedTensor {
                name: format!("text.{index}"),
                tensor: text("b"),
            })
            .collect();
        assert_eq!(RequestLoad::of_request(&texts, false).items, 6);

        // Named companions of one input (masks, KV) are not items.
        let mut llm = InferenceRequest::new(floats(vec![1, 16]));
        llm.additional_inputs = ["attention_mask", "past_key_values.0.key", "position_ids"]
            .iter()
            .map(|name| NamedTensor {
                name: name.to_string(),
                tensor: floats(vec![1, 16]),
            })
            .collect();
        assert_eq!(RequestLoad::of_request(&llm, false).items, 1);
    }

    #[test]
    fn request_load_reads_the_generation_length_and_streaming() {
        let mut request = InferenceRequest::new(text("hi"));
        request.metadata = Some(RequestMetadata {
            max_new_tokens: Some(2048),
            ..RequestMetadata::default()
        });
        let load = RequestLoad::of_request(&request, true);
        assert!(load.streaming);
        assert_eq!(load.max_new_tokens, Some(2048));
        assert_eq!(request_priority(request.metadata.as_ref(), load), LC);
        assert_eq!(
            request_priority(
                request.metadata.as_ref(),
                RequestLoad::of_request(&request, false)
            ),
            TP
        );
    }

    #[test]
    fn numbered_input_names() {
        assert!(is_numbered_input("text.1"));
        assert!(is_numbered_input("document.0"));
        assert!(!is_numbered_input("past_key_values.0.key"));
        assert!(!is_numbered_input("text"));
        assert!(!is_numbered_input(".1"));
        assert!(!is_numbered_input("text."));
    }
}
