//! `POST /v1/chat/completions`.

use super::types::*;
use crate::auth::reader_caller;
use crate::openai::{ensure_model_loaded, parse_priority_header, priority_header, resolve_model};
use crate::reply::{reply_into_response, status_code_for_engine_error, with_retry_after};
use futures::StreamExt;
use kapsl_auth::{now_unix_seconds, ApiCaller, AuthService};
use kapsl_engine_api::{
    BinaryTensorPacket, EngineError, InferenceRequest, OpenAiWireEndpoint, OpenAiWireFormat,
    OpenAiWireHeader, OpenAiWireHeaderName, OpenAiWireMetadata, OpenAiWireRequest,
    OpenAiWireResponse, OpenAiWireResponseHead, OpenAiWireStream, OpenAiWireStreamResponse,
};
use kapsl_engine_core::runtime::model::ModelManager;
use kapsl_engine_core::runtime::serving::{AdmittedPriority, InferenceService, RequestLoad};
use std::sync::Arc;
use warp::hyper::body::Buf;
use warp::Filter;

pub(crate) struct ChatCompletionsConfig {
    pub(crate) models: Arc<ModelManager>,
    pub(crate) inference: Arc<InferenceService>,
    /// Authorizes the route's callers.
    pub(crate) auth: AuthService,
}

enum BoundedChatBody {
    Bytes(warp::hyper::body::Bytes),
    TooLarge,
    ReadError(String),
}

fn bounded_chat_body(
) -> impl warp::Filter<Extract = (BoundedChatBody,), Error = warp::Rejection> + Clone {
    warp::body::stream().then(collect_bounded_chat_body)
}

async fn collect_bounded_chat_body<S, B>(body: S) -> BoundedChatBody
where
    S: futures::Stream<Item = Result<B, warp::Error>>,
    B: Buf,
{
    futures::pin_mut!(body);
    let limit = kapsl_communication::transport::protocol::MAX_OPENAI_WIRE_REQUEST_PAYLOAD_BYTES;
    let mut collected = Vec::new();
    while let Some(chunk) = body.next().await {
        let mut chunk = match chunk {
            Ok(chunk) => chunk,
            Err(error) => return BoundedChatBody::ReadError(error.to_string()),
        };
        let Some(next_len) = collected.len().checked_add(chunk.remaining()) else {
            return BoundedChatBody::TooLarge;
        };
        if next_len > limit {
            return BoundedChatBody::TooLarge;
        }
        collected.reserve(chunk.remaining());
        while chunk.has_remaining() {
            let bytes = chunk.chunk();
            let length = bytes.len();
            collected.extend_from_slice(bytes);
            chunk.advance(length);
        }
    }
    BoundedChatBody::Bytes(warp::hyper::body::Bytes::from(collected))
}

pub(crate) fn build_chat_completions_route(
    config: ChatCompletionsConfig,
) -> warp::filters::BoxedFilter<(warp::reply::Response,)> {
    let ChatCompletionsConfig {
        models,
        inference,
        auth,
    } = config;

    warp::path!("v1" / "chat" / "completions")
        .and(warp::post())
        .and(warp::any().map(std::time::Instant::now))
        .and(reader_caller(auth))
        .and(bounded_chat_body())
        .and(warp::header::optional::<String>("x-kapsl-session"))
        .and(priority_header())
        .and_then(
            move |ingress_started: std::time::Instant,
                  caller: ApiCaller,
                  body: BoundedChatBody,
                  session_header: Option<String>,
                  priority_header: Option<String>| {
                let models = models.clone();
                let inference = inference.clone();
                async move {
                    Ok::<_, warp::Rejection>(
                        handle_chat_completion(
                            body,
                            ingress_started,
                            session_header,
                            priority_header,
                            caller,
                            &models,
                            &inference,
                        )
                        .await,
                    )
                }
            },
        )
        .map(reply_into_response)
        .boxed()
}

async fn handle_chat_completion(
    body: BoundedChatBody,
    ingress_started: std::time::Instant,
    session_header: Option<String>,
    priority_header: Option<String>,
    caller: ApiCaller,
    models: &Arc<ModelManager>,
    inference: &Arc<InferenceService>,
) -> warp::reply::Response {
    use warp::http::StatusCode;

    let explicit_priority = match parse_priority_header(priority_header.as_deref()) {
        Ok(priority) => priority,
        Err(message) => {
            return openai_error(StatusCode::BAD_REQUEST, message, "invalid_request_error");
        }
    };

    let body = match body {
        BoundedChatBody::Bytes(body) => body,
        BoundedChatBody::TooLarge => {
            return openai_error(
                StatusCode::PAYLOAD_TOO_LARGE,
                format!(
                    "Chat completion payload exceeds the {}-byte limit",
                    kapsl_communication::transport::protocol::MAX_OPENAI_WIRE_REQUEST_PAYLOAD_BYTES
                ),
                "invalid_request_error",
            );
        }
        BoundedChatBody::ReadError(error) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                format!("Failed to read chat completion payload: {error}"),
                "invalid_request_error",
            );
        }
    };

    let mut normalized_body: serde_json::Value = match serde_json::from_slice(body.as_ref()) {
        Ok(value) => value,
        Err(error) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                format!("Invalid chat completion payload: {error}"),
                "invalid_request_error",
            );
        }
    };
    let chat: ChatCompletionRequest = match serde_json::from_value(normalized_body.clone()) {
        Ok(chat) => chat,
        Err(error) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                format!("Invalid chat completion payload: {error}"),
                "invalid_request_error",
            );
        }
    };

    if let Some(message) = chat.unsupported() {
        return openai_error(StatusCode::BAD_REQUEST, message, "invalid_request_error");
    }

    let resolved = match resolve_model(models, &chat.model) {
        Ok(resolved) => resolved,
        Err(message) => {
            return openai_error(StatusCode::NOT_FOUND, message, "invalid_request_error");
        }
    };

    if let Err(response) = ensure_model_loaded(inference, &resolved).await {
        return response;
    }
    if models.pool(resolved.id).is_none() {
        return openai_error(
            StatusCode::NOT_FOUND,
            format!("The model '{}' is not currently loaded", chat.model),
            "invalid_request_error",
        );
    }

    // The requests of a model whose engines take OpenAI requests as they
    // come (its backend pack declares it in its manifest) are relayed rather
    // than rendered into a prompt.
    let relay_wire = models.speaks_openai_wire(resolved.id);
    if let Some(pack) = models.serving_pack(resolved.id).filter(|_| relay_wire) {
        inference.observe_openai_wire_ingress(
            &pack.backend,
            &resolved.name,
            "wire",
            ingress_started.elapsed(),
        );
    }

    let request_id = completion_id();
    // KV affinity: an explicit session header wins, else the OpenAI end-user id.
    // The internal key is credential-scoped because both values are controlled
    // by the client and must not collide across authentication principals.
    // Neither value is ever logged: the end-user id is client PII.
    let client_session_id = session_header
        .map(|session| session.trim().to_string())
        .filter(|session| !session.is_empty())
        .or_else(|| {
            chat.user
                .as_ref()
                .map(|user| user.trim().to_string())
                .filter(|user| !user.is_empty())
        });
    let scoped_session_id = caller.scope_session_id(client_session_id.as_deref());

    if relay_wire {
        if let Some(object) = normalized_body.as_object_mut() {
            object.insert(
                "model".to_string(),
                serde_json::Value::String(resolved.name.clone()),
            );
        } else {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "Chat completion payload must be a JSON object",
                "invalid_request_error",
            );
        }
        return relay_openai_wire(OpenAiWireArgs {
            inference: inference.clone(),
            model_id: resolved.id,
            normalized_body,
            explicit_priority,
            max_new_tokens: chat.max_new_tokens(),
            stream: chat.stream,
            request_id,
            session_id: scoped_session_id,
            caller,
        })
        .await;
    }

    let prompt = match build_prompt(&chat.messages, &resolved.name) {
        Ok(prompt) => prompt,
        Err(message) => {
            return openai_error(StatusCode::BAD_REQUEST, message, "invalid_request_error");
        }
    };
    let stops = chat.stop_sequences();

    // A UTF-8 prompt tensor is shaped `[1, byte_len]`, matching the RAG and
    // native inference path. `[1]` only validates for a one-byte prompt.
    let data = prompt.as_bytes().to_vec();
    let input = match BinaryTensorPacket::new(
        vec![1, data.len() as i64],
        kapsl_engine_api::TensorDtype::Utf8,
        data,
    ) {
        Ok(input) => input,
        Err(error) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                format!("Failed to build prompt tensor: {error}"),
                "invalid_request_error",
            );
        }
    };

    let mut metadata = chat.to_request_metadata();
    metadata.request_id = Some(request_id.clone());
    metadata.priority = explicit_priority;

    let mut request = InferenceRequest::new(input).with_metadata(metadata);
    request.session_id = scoped_session_id;

    let scheduler_priority = inference.priority_for_request(
        &caller,
        &request,
        RequestLoad::generation(chat.stream, chat.max_new_tokens()),
    );

    let cancellation = request
        .cancellation
        .get_or_insert_with(kapsl_engine_api::CancellationToken::new)
        .clone();

    let created = now_unix_seconds();
    let prompt_tokens = estimate_tokens(&prompt);

    if chat.stream {
        let include_usage = chat
            .stream_options
            .as_ref()
            .is_some_and(|options| options.include_usage);
        return stream_chat_completion(StreamChatArgs {
            inference: inference.clone(),
            request,
            scheduler_priority,
            cancellation,
            model_id: resolved.id,
            model_name: resolved.name,
            completion_id: request_id,
            created,
            stops,
            prompt_tokens,
            include_usage,
        })
        .await;
    }

    let result = inference
        .infer(resolved.id, request, scheduler_priority, false)
        .await;

    match result {
        Ok(output) => {
            let raw = String::from_utf8_lossy(&output.data).to_string();
            let hit = find_stop_sequence(&raw, &stops);
            let content = match &hit {
                Some(hit) => raw[..hit.cut].to_string(),
                None => raw,
            };
            let end = ReplyEnd::new(
                &cancellation,
                Usage {
                    prompt_tokens,
                    completion_tokens: estimate_tokens(&content),
                },
            );
            let finish_reason = match hit {
                Some(_) => "stop",
                None => end.finish_reason(),
            };
            reply_into_response(warp::reply::json(&chat_completion_response(
                &request_id,
                created,
                &resolved.name,
                &content,
                finish_reason,
                end.usage,
            )))
        }
        Err(error) => {
            let status = status_code_for_engine_error(&error);
            if status == StatusCode::INTERNAL_SERVER_ERROR {
                log::error!(
                    "Chat completion failed: model_id={} status={} error={}",
                    resolved.id,
                    status.as_u16(),
                    error
                );
            } else {
                log::warn!(
                    "Chat completion rejected: model_id={} status={} error={}",
                    resolved.id,
                    status.as_u16(),
                    error
                );
            }
            with_retry_after(
                openai_error(status, error.to_string(), "server_error"),
                &error,
            )
        }
    }
}

struct OpenAiWireArgs {
    inference: Arc<InferenceService>,
    model_id: u32,
    normalized_body: serde_json::Value,
    /// From `x-kapsl-priority`.
    explicit_priority: Option<u8>,
    max_new_tokens: Option<u32>,
    stream: bool,
    request_id: String,
    session_id: Option<String>,
    caller: ApiCaller,
}

async fn relay_openai_wire(args: OpenAiWireArgs) -> warp::reply::Response {
    let OpenAiWireArgs {
        inference,
        model_id,
        mut normalized_body,
        explicit_priority,
        max_new_tokens,
        stream,
        request_id,
        session_id,
        caller,
    } = args;

    let metadata = OpenAiWireMetadata {
        request_id: Some(request_id),
        timeout_ms: None,
        priority: explicit_priority,
    };
    let priority = inference.priority_for_openai_wire(
        &caller,
        Some(&metadata),
        RequestLoad::generation(stream, max_new_tokens),
    );
    let generation_cap = match inference.openai_wire_generation_cap(priority.priority()) {
        Ok(cap) => cap,
        Err(error) => {
            return logged_wire_error(model_id, error, "admission");
        }
    };
    if let Some(cap) = generation_cap {
        apply_wire_generation_cap(&mut normalized_body, cap);
    }

    let serialized = match serde_json::to_vec(&normalized_body) {
        Ok(body) => body,
        Err(error) => {
            return openai_error(
                warp::http::StatusCode::BAD_REQUEST,
                format!("Failed to normalize chat completion payload: {error}"),
                "invalid_request_error",
            );
        }
    };
    let format = if stream {
        OpenAiWireFormat::ServerSentEvents
    } else {
        OpenAiWireFormat::Json
    };
    let mut request =
        OpenAiWireRequest::new(OpenAiWireEndpoint::ChatCompletions, format, serialized)
            .with_metadata(metadata);
    request.session_id = session_id;
    request.cancellation = Some(kapsl_engine_api::CancellationToken::new());
    if let Err(error) = request
        .validate(kapsl_communication::transport::protocol::MAX_OPENAI_WIRE_REQUEST_PAYLOAD_BYTES)
    {
        return openai_error(
            status_code_for_engine_error(&error),
            error.to_string(),
            "invalid_request_error",
        );
    }

    if stream {
        match inference
            .infer_openai_wire_stream(model_id, request, priority, false)
            .await
        {
            Ok(response) => wire_stream_response(response).unwrap_or_else(|error| {
                openai_error(warp::http::StatusCode::BAD_GATEWAY, error, "server_error")
            }),
            Err(error) => logged_wire_error(model_id, error, "stream start"),
        }
    } else {
        match inference
            .infer_openai_wire(model_id, request, priority, false)
            .await
        {
            Ok(response) => wire_buffered_response(response).unwrap_or_else(|error| {
                openai_error(warp::http::StatusCode::BAD_GATEWAY, error, "server_error")
            }),
            Err(error) => logged_wire_error(model_id, error, "request"),
        }
    }
}

fn apply_wire_generation_cap(body: &mut serde_json::Value, cap: u32) {
    let Some(object) = body.as_object_mut() else {
        return;
    };
    let mut found = false;
    for field in ["max_tokens", "max_completion_tokens"] {
        if let Some(value) = object.get(field) {
            found = true;
            let value = value
                .as_u64()
                .and_then(|value| u32::try_from(value).ok())
                .map_or(cap, |value| value.min(cap));
            object.insert(field.to_string(), serde_json::Value::from(value));
        }
    }
    if !found {
        object.insert(
            "max_completion_tokens".to_string(),
            serde_json::Value::from(cap),
        );
    }
}

fn logged_wire_error(model_id: u32, error: EngineError, stage: &str) -> warp::reply::Response {
    let status = status_code_for_engine_error(&error);
    if status == warp::http::StatusCode::INTERNAL_SERVER_ERROR {
        log::error!(
            "OpenAI wire {stage} failed: model_id={model_id} status={} error={error}",
            status.as_u16()
        );
    } else {
        log::warn!(
            "OpenAI wire {stage} rejected: model_id={model_id} status={} error={error}",
            status.as_u16()
        );
    }
    with_retry_after(
        openai_error(status, error.to_string(), "server_error"),
        &error,
    )
}

fn wire_response_builder(
    head: &OpenAiWireResponseHead,
) -> Result<warp::http::response::Builder, String> {
    head.validate().map_err(|error| error.to_string())?;
    let status = warp::http::StatusCode::from_u16(head.status)
        .map_err(|error| format!("Invalid OpenAI wire response status: {error}"))?;
    let mut builder = warp::http::Response::builder().status(status);
    for OpenAiWireHeader { name, value } in &head.headers {
        let value = warp::http::HeaderValue::from_bytes(value).map_err(|error| {
            format!(
                "Invalid OpenAI wire response header '{}': {error}",
                name.as_str()
            )
        })?;
        builder = builder.header(name.as_str(), value);
    }
    Ok(builder)
}

fn wire_buffered_response(response: OpenAiWireResponse) -> Result<warp::reply::Response, String> {
    wire_response_builder(&response.head)?
        .body(warp::hyper::Body::from(response.body))
        .map_err(|error| format!("Failed to build OpenAI wire response: {error}"))
}

fn wire_stream_response(
    response: OpenAiWireStreamResponse,
) -> Result<warp::reply::Response, String> {
    let is_sse = response.head.headers.iter().any(|header| {
        header.name == OpenAiWireHeaderName::ContentType
            && header.value.starts_with(b"text/event-stream")
    });
    let body = wire_stream_body(response.body, is_sse);
    wire_response_builder(&response.head)?
        .body(warp::hyper::Body::wrap_stream(body))
        .map_err(|error| format!("Failed to build OpenAI wire stream response: {error}"))
}

/// The body of a backend's own stream, as it came. The status line has gone
/// out by the time it fails, so an SSE client is told in band, as on the
/// backends whose events are written here. A failure in the middle of an event
/// breaks the connection instead: the client would read the error as a part of
/// that event.
fn wire_stream_body(
    body: OpenAiWireStream,
    is_sse: bool,
) -> impl futures::Stream<Item = std::io::Result<warp::hyper::body::Bytes>> {
    futures::stream::unfold(
        Some((body, SseBoundary::default())),
        move |state| async move {
            let (mut body, mut boundary) = state?;
            match body.next().await? {
                Ok(bytes) => {
                    boundary.read(&bytes);
                    Some((Ok(bytes.into()), Some((body, boundary))))
                }
                Err(error) if is_sse && boundary.between_events() => {
                    let end = format!("{}data: [DONE]\n\n", stream_error_event(&error.to_string()));
                    Some((Ok(end.into()), None))
                }
                Err(error) => Some((
                    Err(std::io::Error::other(format!(
                        "OpenAI wire response stream failed: {error}"
                    ))),
                    None,
                )),
            }
        },
    )
}

/// Whether what was read of an SSE stream ends between two events. A blank
/// line ends an event, and it may arrive in pieces.
#[derive(Default)]
struct SseBoundary {
    /// The last bytes read, as many as the longest blank line has.
    tail: Vec<u8>,
}

impl SseBoundary {
    fn read(&mut self, bytes: &[u8]) {
        self.tail
            .extend_from_slice(&bytes[bytes.len().saturating_sub(4)..]);
        self.tail.drain(..self.tail.len().saturating_sub(4));
    }

    fn between_events(&self) -> bool {
        self.tail.is_empty() || self.tail.ends_with(b"\n\n") || self.tail.ends_with(b"\r\n\r\n")
    }
}

struct StreamChatArgs {
    inference: Arc<InferenceService>,
    request: InferenceRequest,
    scheduler_priority: AdmittedPriority,
    cancellation: kapsl_engine_api::CancellationToken,
    model_id: u32,
    model_name: String,
    completion_id: String,
    created: u64,
    stops: Vec<String>,
    prompt_tokens: u64,
    include_usage: bool,
}

/// Stream real token deltas as `chat.completion.chunk` events.
///
/// Each token the scheduler emits becomes one delta, so time-to-first-token is
/// what the client actually observes. Caller-supplied stop sequences are
/// enforced here: when one appears the text before it is emitted, the stream is
/// closed, and the underlying generation is cancelled rather than left running.
async fn stream_chat_completion(args: StreamChatArgs) -> warp::reply::Response {
    let StreamChatArgs {
        inference,
        request,
        scheduler_priority,
        cancellation,
        model_id,
        model_name,
        completion_id,
        created,
        stops,
        prompt_tokens,
        include_usage,
    } = args;

    let stream = match inference
        .infer_stream(model_id, request, scheduler_priority, false)
        .await
    {
        Ok(stream) => stream,
        Err(error) => {
            let status = status_code_for_engine_error(&error);
            log::warn!(
                "Chat completion stream start failed: model_id={} status={} error={}",
                model_id,
                status.as_u16(),
                error
            );
            return with_retry_after(
                openai_error(status, error.to_string(), "server_error"),
                &error,
            );
        }
    };

    // The longest stop sequence bounds how much tail text has to be withheld:
    // a stop marker can straddle token boundaries, so text that could still
    // turn out to be a prefix of one is not emitted until it is ruled out.
    let max_stop_len = stops.iter().map(|stop| stop.len()).max().unwrap_or(0);

    struct StreamState {
        cancellation: kapsl_engine_api::CancellationToken,
        /// Text generated so far that has not yet been emitted as a delta.
        pending: String,
        emitted_tokens: u64,
        finished: bool,
        opened: bool,
    }

    let state = StreamState {
        cancellation,
        pending: String::new(),
        emitted_tokens: 0,
        finished: false,
        opened: false,
    };

    let id_for_chunks = completion_id.clone();
    let model_for_chunks = model_name.clone();
    let stops_for_chunks = stops.clone();

    let events = futures::stream::unfold((stream, state), move |(mut stream, mut state)| {
        let id = id_for_chunks.clone();
        let model = model_for_chunks.clone();
        let stops = stops_for_chunks.clone();
        async move {
            if state.finished {
                return None;
            }

            let mut out = String::new();
            if !state.opened {
                state.opened = true;
                out.push_str(&chat_completion_chunk(
                    &id,
                    created,
                    &model,
                    serde_json::json!({ "role": "assistant", "content": "" }),
                    None,
                ));
            }

            loop {
                match stream.next().await {
                    Some(Ok(packet)) => {
                        state
                            .pending
                            .push_str(&String::from_utf8_lossy(&packet.data));
                        state.emitted_tokens += 1;

                        if let Some(hit) = find_stop_sequence(&state.pending, &stops) {
                            let content = state.pending[..hit.cut].to_string();
                            if !content.is_empty() {
                                out.push_str(&chat_completion_chunk(
                                    &id,
                                    created,
                                    &model,
                                    serde_json::json!({ "content": content }),
                                    None,
                                ));
                            }
                            // Nothing after the stop marker is wanted, so
                            // stop paying to generate it.
                            state.cancellation.cancel();
                            out.push_str(&finish(&id, created, &model, "stop"));
                            out.push_str(&usage_tail(
                                include_usage,
                                &id,
                                created,
                                &model,
                                prompt_tokens,
                                state.emitted_tokens,
                            ));
                            out.push_str("data: [DONE]\n\n");
                            state.finished = true;
                            break;
                        }

                        // Hold back only what could still become a stop
                        // marker; emit the rest immediately.
                        let safe_len = state.pending.len().saturating_sub(max_stop_len);
                        let safe_len = floor_char_boundary(&state.pending, safe_len);
                        if safe_len > 0 {
                            let content: String = state.pending.drain(..safe_len).collect();
                            out.push_str(&chat_completion_chunk(
                                &id,
                                created,
                                &model,
                                serde_json::json!({ "content": content }),
                                None,
                            ));
                            break;
                        }
                        // Nothing safe to emit yet: keep reading rather
                        // than flushing an empty delta.
                        continue;
                    }
                    Some(Err(error)) => {
                        log::warn!(
                            "Chat completion stream error: model_id={} error={}",
                            model_id,
                            error
                        );
                        if !state.pending.is_empty() {
                            let content = std::mem::take(&mut state.pending);
                            out.push_str(&chat_completion_chunk(
                                &id,
                                created,
                                &model,
                                serde_json::json!({ "content": content }),
                                None,
                            ));
                        }
                        // The status line is already 200 by the time the
                        // stream is live, so the failure has to travel in
                        // band. Emitting `finish_reason: "stop"` here would
                        // tell the client the completion succeeded, which
                        // is how a backend error turns into a silently
                        // empty answer.
                        out.push_str(&stream_error_event(&error.to_string()));
                        out.push_str("data: [DONE]\n\n");
                        state.finished = true;
                        break;
                    }
                    None => {
                        if !state.pending.is_empty() {
                            let content = std::mem::take(&mut state.pending);
                            out.push_str(&chat_completion_chunk(
                                &id,
                                created,
                                &model,
                                serde_json::json!({ "content": content }),
                                None,
                            ));
                        }
                        let end = ReplyEnd::new(
                            &state.cancellation,
                            Usage {
                                prompt_tokens,
                                completion_tokens: state.emitted_tokens,
                            },
                        );
                        out.push_str(&finish(&id, created, &model, end.finish_reason()));
                        out.push_str(&usage_tail(
                            include_usage,
                            &id,
                            created,
                            &model,
                            end.usage.prompt_tokens,
                            end.usage.completion_tokens,
                        ));
                        out.push_str("data: [DONE]\n\n");
                        state.finished = true;
                        break;
                    }
                }
            }

            // `state._guard` rides along in the unfold state, so it stays
            // alive exactly as long as the response stream does: if the
            // client disconnects mid-generation, dropping the stream drops
            // the guard and cancels the work.
            Some((
                Ok::<_, std::convert::Infallible>(warp::hyper::body::Bytes::from(out)),
                (stream, state),
            ))
        }
    });

    let body = warp::hyper::Body::wrap_stream(events);
    warp::http::Response::builder()
        .status(warp::http::StatusCode::OK)
        .header("content-type", "text/event-stream; charset=utf-8")
        .header("cache-control", "no-cache")
        // Stop proxies from buffering the stream into a single response.
        .header("x-accel-buffering", "no")
        .body(body)
        .expect("SSE response should build")
}

/// An in-band SSE error, for failures that surface after the 200 status line
/// has already gone out. Compatible servers emit the same `{"error": {...}}`
/// event, and the OpenAI SDKs raise on it instead of returning empty content.
fn stream_error_event(message: &str) -> String {
    let event = serde_json::json!({
        "error": {
            "message": message,
            "type": "server_error",
            "param": serde_json::Value::Null,
            "code": serde_json::Value::Null,
        }
    });
    format!("data: {event}\n\n")
}

fn finish(id: &str, created: u64, model: &str, reason: &str) -> String {
    chat_completion_chunk(id, created, model, serde_json::json!({}), Some(reason))
}

fn usage_tail(
    include_usage: bool,
    id: &str,
    created: u64,
    model: &str,
    prompt_tokens: u64,
    completion_tokens: u64,
) -> String {
    if !include_usage {
        return String::new();
    }
    chat_completion_usage_chunk(
        id,
        created,
        model,
        &Usage {
            prompt_tokens,
            completion_tokens,
        },
    )
}

/// Largest index `<= index` that is a UTF-8 character boundary, so draining
/// the buffer never splits a multi-byte character across two deltas.
fn floor_char_boundary(text: &str, index: usize) -> usize {
    if index >= text.len() {
        return text.len();
    }
    let mut index = index;
    while index > 0 && !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn chat_body_filter_rejects_before_buffering_above_the_wire_limit() {
        let body = vec![
            b'x';
            kapsl_communication::transport::protocol::MAX_OPENAI_WIRE_REQUEST_PAYLOAD_BYTES
                + 1
        ];
        let result = warp::test::request()
            .method("POST")
            .body(body)
            .filter(&bounded_chat_body())
            .await
            .expect("body filter should return a typed result");
        assert!(matches!(result, BoundedChatBody::TooLarge));
    }

    #[test]
    fn pressure_cap_bounds_both_token_spellings_and_inserts_a_default() {
        let mut both = serde_json::json!({
            "max_tokens": 100,
            "max_completion_tokens": 80,
        });
        apply_wire_generation_cap(&mut both, 12);
        assert_eq!(both["max_tokens"], 12);
        assert_eq!(both["max_completion_tokens"], 12);

        let mut absent = serde_json::json!({"model": "test"});
        apply_wire_generation_cap(&mut absent, 7);
        assert_eq!(absent["max_completion_tokens"], 7);
    }

    #[tokio::test]
    async fn buffered_wire_response_preserves_status_body_and_allowlisted_headers() {
        let response = OpenAiWireResponse {
            head: OpenAiWireResponseHead::new(
                429,
                vec![OpenAiWireHeader::new(
                    kapsl_engine_api::OpenAiWireHeaderName::RetryAfter,
                    b"3".to_vec(),
                )
                .unwrap()],
            )
            .unwrap(),
            body: br#"{"error":{"message":"busy"}}"#.to_vec(),
        };
        let response = wire_buffered_response(response).unwrap();
        assert_eq!(response.status(), warp::http::StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(response.headers()["retry-after"], "3");
        let body = warp::hyper::body::to_bytes(response.into_body()).await;
        assert_eq!(body.unwrap().as_ref(), br#"{"error":{"message":"busy"}}"#);
    }

    /// What a client reads of a backend stream that sends `parts` and fails.
    async fn read_failed_stream(content_type: &str, parts: &[&str]) -> Result<String, String> {
        let mut items: Vec<Result<Vec<u8>, EngineError>> = parts
            .iter()
            .map(|part| Ok(part.as_bytes().to_vec()))
            .collect();
        items.push(Err(EngineError::cancelled("the model was stopped")));
        let response = wire_stream_response(OpenAiWireStreamResponse {
            head: OpenAiWireResponseHead::new(
                200,
                vec![
                    OpenAiWireHeader::new(OpenAiWireHeaderName::ContentType, content_type).unwrap(),
                ],
            )
            .unwrap(),
            body: Box::pin(futures::stream::iter(items)),
        })
        .unwrap();
        warp::hyper::body::to_bytes(response.into_body())
            .await
            .map(|body| String::from_utf8(body.to_vec()).unwrap())
            .map_err(|error| error.to_string())
    }

    #[tokio::test]
    async fn a_backend_stream_that_fails_between_events_ends_with_an_error_event() {
        for parts in [
            &[][..],
            &["data: {\"a\":1}\n\n"],
            // The blank line in two pieces, and with carriage returns.
            &["data: {\"a\":1}\n", "\n"],
            &["data: {\"a\":1}\r\n\r", "\n"],
        ] {
            let body = read_failed_stream("text/event-stream; charset=utf-8", parts)
                .await
                .expect("the stream ends by itself");
            let sent = parts.concat();
            let end = body.strip_prefix(sent.as_str()).expect("what was sent");
            assert!(end.starts_with("data: {\"error\":{"), "{end}");
            assert!(end.contains("the model was stopped"), "{end}");
            assert!(end.ends_with("}\n\ndata: [DONE]\n\n"), "{end}");
        }
    }

    #[tokio::test]
    async fn a_backend_stream_that_fails_inside_an_event_breaks_the_connection() {
        let inside = read_failed_stream("text/event-stream", &["data: {\"a\":"]).await;
        assert!(inside.is_err(), "{inside:?}");
        let not_sse = read_failed_stream("application/json", &["{}\n\n"]).await;
        assert!(not_sse.is_err(), "{not_sse:?}");
    }

    #[test]
    fn prompt_tensor_shape_validates_for_a_realistic_prompt() {
        // Regression: `[1]` was accepted by the type but rejected by
        // `validate()` for any prompt longer than a single byte, so every
        // real chat request failed with a length mismatch.
        let prompt = "Say hello in five words.";
        let data = prompt.as_bytes().to_vec();
        let packet = BinaryTensorPacket::new(
            vec![1, data.len() as i64],
            kapsl_engine_api::TensorDtype::Utf8,
            data,
        )
        .expect("utf8 prompt tensor should validate");
        assert_eq!(
            String::from_utf8_lossy(&packet.data),
            prompt,
            "round-tripping the prompt should preserve it exactly"
        );
    }

    #[test]
    fn char_boundary_never_splits_a_multibyte_character() {
        let text = "aé漢";
        assert_eq!(floor_char_boundary(text, 0), 0);
        assert_eq!(floor_char_boundary(text, 1), 1);
        // Byte 2 lands inside 'é' (bytes 1..3).
        assert_eq!(floor_char_boundary(text, 2), 1);
        assert_eq!(floor_char_boundary(text, 3), 3);
        // Byte 4 lands inside '漢' (bytes 3..6).
        assert_eq!(floor_char_boundary(text, 4), 3);
        assert_eq!(floor_char_boundary(text, 99), text.len());
    }
}
