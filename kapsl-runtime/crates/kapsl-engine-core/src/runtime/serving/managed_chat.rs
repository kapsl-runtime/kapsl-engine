//! The chat envelope a transport hands to a managed server engine.
//!
//! An engine takes one input tensor. For a chat request to a managed server
//! the transport packs the messages and the stop sequences into a JSON
//! envelope in a UTF-8 tensor and marks it with [`MANAGED_VLLM_CHAT_MARKER`].
//! The managed engine unpacks it and calls the server's chat endpoint; a
//! tensor without the marker is a plain prompt.

/// Key whose `true` value marks a prompt tensor as a chat envelope.
pub const MANAGED_VLLM_CHAT_MARKER: &str = "__kapsl_managed_vllm_chat_v1";

/// One chat message as the managed server's chat envelope carries it. The
/// transport that received the request borrows its own message type into this.
pub struct ManagedChatMessage<'a> {
    pub role: &'a str,
    pub content: &'a serde_json::Value,
}

pub fn managed_vllm_chat_input(
    messages: &[ManagedChatMessage<'_>],
    stops: &[String],
) -> Result<Vec<u8>, String> {
    if messages.is_empty() {
        return Err("messages must contain at least one item".to_string());
    }
    let messages = messages
        .iter()
        .map(|message| {
            serde_json::json!({
                "role": message.role,
                "content": message.content,
            })
        })
        .collect::<Vec<_>>();
    serde_json::to_vec(&serde_json::json!({
        "__kapsl_managed_vllm_chat_v1": true,
        "messages": messages,
        "stop": stops,
    }))
    .map_err(|error| format!("serialize managed vLLM chat request: {error}"))
}
