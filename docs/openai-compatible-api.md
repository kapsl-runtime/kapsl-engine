# OpenAI-Compatible API

The Kapsl runtime serves OpenAI-compatible text generation and embeddings
alongside its native `/api` routes. Clients using Chat Completions, stateless
text-only Responses, or Embeddings can be pointed at a running Kapsl runtime by
changing their base URL.

```bash
export OPENAI_BASE_URL=http://127.0.0.1:9095/v1
export OPENAI_API_KEY=unused   # or your Kapsl API token, if auth is enabled
```

## Endpoints

| Endpoint | Notes |
| --- | --- |
| `GET /v1/models` | Models that are loaded and backed by a live pool |
| `GET /v1/models/{model}` | Single model, same resolution rules as below |
| `POST /v1/chat/completions` | Streaming and non-streaming |
| `POST /v1/responses` | Text-only, stateless, streaming and non-streaming |
| `POST /v1/embeddings` | ONNX or GGUF models packaged with `task=embed` |
| `POST /v1/rerank` | GGUF cross-encoders packaged with `model_type=seq-classifier`, `task=rerank` (Jina/Cohere request shape, not an OpenAI endpoint) |

These routes sit behind the same reader-scope API auth as
`/api/models/:id/infer`. When the runtime is started with auth enabled, send
the token as `Authorization: Bearer <token>` — which is what OpenAI clients
already do with `OPENAI_API_KEY`.

## Quick check

```bash
curl http://127.0.0.1:9095/v1/models

curl http://127.0.0.1:9095/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "model": "qwen2.5-7b-instruct",
    "messages": [{"role": "user", "content": "Say hello in five words."}]
  }'

curl http://127.0.0.1:9095/v1/responses \
  -H 'content-type: application/json' \
  -d '{
    "model": "qwen2.5-7b-instruct",
    "input": "Say hello in five words."
  }'

curl http://127.0.0.1:9095/v1/embeddings \
  -H 'content-type: application/json' \
  -d '{
    "model": "all-minilm-l6-v2",
    "input": ["first document", "second document"]
  }'
```

Python:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:9095/v1", api_key="unused")

stream = client.chat.completions.create(
    model="qwen2.5-7b-instruct",
    messages=[{"role": "user", "content": "Say hello in five words."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)

response = client.responses.create(
    model="qwen2.5-7b-instruct",
    input="Say hello in five words.",
    store=False,
)
print(response.output_text)

embeddings = client.embeddings.create(
    model="all-minilm-l6-v2",
    input=["first document", "second document"],
)
print(embeddings.data[0].embedding)
```

## Naming a model

OpenAI clients address models by string; the native API addresses them by a
numeric id. The `model` field accepts, in order:

1. the name shown by `GET /v1/models` (case-insensitive)
2. `name:version`
3. a bare numeric model id, the same one `/api/models/:id/infer` takes

Replicas share a name with their primary; the primary is always chosen. If the
name matches nothing, the error lists the models that are actually loaded
rather than returning a bare "not found".

## Request priority

Every request goes to one of two scheduler queues. **Latency-critical** requests
are taken first and keep being served under Emergency memory pressure.
**Throughput** requests wait while latency-critical ones are queued, and are
the ones rejected while the runtime is under Emergency pressure.

The `X-Kapsl-Priority` header takes `throughput` (or `1`) or `latency` (or
`0`) on any of these routes; any other value is rejected with `400`. Any client
may ask for `throughput`. `latency` counts only for a client whose credential
may raise its priority: an admin role token, an API key with admin access or
with the `priority:latency` scope, or a loopback client while API authentication is
disabled (see
[Authentication](../kapsl-runtime/docs/authentication.md#choosing-the-latency-critical-queue)).
For any other client, and without the header, the runtime decides, in this
order:

1. a call with more than 4 items (embedding inputs, rerank documents) is
   throughput;
2. a streamed response (`stream: true`) is latency-critical, however long;
3. a generation asking for more than 1024 tokens (`max_tokens`,
   `max_completion_tokens` or `max_output_tokens`) is throughput;
4. anything else is latency-critical.

A client that sends its own API key or role token may have at most 16
latency-critical requests in flight across all models. Past that, its requests
are served as throughput until one of them finishes; a stream counts until it
ends or the client disconnects. `KAPSL_LATENCY_SLOTS_PER_CALLER` sets the
limit, and `0` removes it. Requests without a credential of their own (API
authentication disabled) have no limit.

## Chat Completions parameters

Honored, mapped onto the runtime sampler:

`max_tokens`, `max_completion_tokens`, `temperature`, `top_p`, `seed`, `stop`,
`stream`, `stream_options.include_usage`, `user`.

Also accepted as extensions, since the sampler supports them directly and other
compatible servers expose them: `top_k`, `repetition_penalty`.

`user` doubles as the KV-affinity session key, so a client that sets it keeps
hitting the same replica and reusing its prefix cache. An explicit
`X-Kapsl-Session` header takes precedence.

Rejected rather than silently ignored:

- `n` greater than 1 — the runtime returns a single choice per request.
- Non-text content parts (for example `image_url`) in a message.

Accepted and ignored: any other OpenAI field, including `frequency_penalty`,
`presence_penalty`, `logit_bias`, `response_format`, `tools`, and
`tool_choice`. Clients send these by default, and failing the request over them
would defeat the point of the surface. **They have no effect** — do not rely on
them to constrain output.

## Embeddings parameters

`POST /v1/embeddings` accepts every OpenAI input form: one string, an array of
strings, one integer token-ID array, or an array of token-ID arrays. Models
must be packaged with `task=embed`:

- **ONNX** packages run through Kapsl's masked-mean pooling and normalization
  backend. String inputs use the `tokenizer.json` packaged beside the model;
  token-ID inputs skip tokenization.
- **GGUF** packages (`model_type=embedding`, or `causal-lm` for decoder
  embedders such as Qwen3-Embedding) run through llama.cpp pooling with the
  model's own pooling (mean, CLS or last token), overridable with
  `metadata.embed.pooling`. Strings are tokenized with the vocabulary embedded
  in the GGUF file, and all inputs of a request are embedded in one engine
  call. On the default portable build this uses the CPU llama.cpp pack.

`encoding_format` supports `float` (the default) and `base64`. Base64 values are
the little-endian bytes of the float32 vector. `user` is accepted as a replica
affinity key, with `X-Kapsl-Session` taking precedence. For ONNX models
`usage.prompt_tokens` and `usage.total_tokens` are exact and exclude padding.
For GGUF models they count token-ID inputs exactly and report 0 for string
inputs, which the engine tokenizes without reporting a count.

`dimensions` may be used to request a vector no larger than the model's native
output. Kapsl shortens the native vector and L2-normalizes the result; it cannot
turn a model that was not trained for dimension shortening into one that was.

The endpoint enforces the OpenAI request ceilings: 8,192 tokens per input,
300,000 tokens across a request, and at most 2,048 inputs. A smaller tokenizer
or fixed model sequence limit wins; for GGUF models the per-input limit is the
smaller of `KAPSL_GGUF_CTX_PER_SEQ` (default 2,048) and the model's training
context. Empty and mixed-type inputs are rejected with an OpenAI-shaped `400`
error.

## Rerank

`POST /v1/rerank` scores documents against a query with a cross-encoder. It
uses the Jina/Cohere request shape that llama-server also serves, so rerank
clients written for those services work unchanged:

```bash
curl http://127.0.0.1:9095/v1/rerank \
  -H 'content-type: application/json' \
  -d '{
    "model": "bge-reranker-v2-m3",
    "query": "what is a panda?",
    "documents": ["hi", "The giant panda is a bear species endemic to China."],
    "top_n": 1,
    "return_documents": true
  }'
```

`documents` holds strings or `{"text": "..."}` objects (at most 2,048).
`results` are sorted by descending `relevance_score`, each with the document's
`index` in the request, cut to `top_n`, and carrying `document.text` when
`return_documents` is true. The score is the model's raw head output, as
llama-server returns it, so compare scores within one model rather than
against a fixed threshold.

The model must be a GGUF cross-encoder packaged with
`model_type=seq-classifier` and `task=rerank`. Kapsl refuses to load a GGUF
without a classification head for this task. Rerankers converted with a
`rerank` prompt template (such as Qwen3-Reranker) use it; others use
llama-server's `[BOS] query [EOS] [SEP] document [EOS]` layout. `usage`
reports 0 tokens.

## Responses parameters

`POST /v1/responses` accepts a text `input` string or a text-only message array.
Message content may be a string or an array of `input_text` / `output_text`
parts. `instructions`, `max_output_tokens`, `temperature`, `top_p`, `seed`,
`stream`, and `metadata` are supported. `user`, `prompt_cache_key`, and
`safety_identifier` are accepted and used for replica/KV-cache affinity.
`top_k` and `repetition_penalty` are accepted as Kapsl extensions.

Responses are currently stateless. Omitted `store` and `store: false` are
accepted and the returned object reports `store: false`. Explicit `store: true`,
`previous_response_id`, Conversations, background mode, tools, reasoning
controls, structured output, logprobs, and non-text content are rejected with an
OpenAI-shaped `400` error rather than silently ignored.

Streaming uses the Responses API lifecycle events, including
`response.created`, `response.output_text.delta`, and `response.completed`.
Unlike Chat Completions, a Responses stream ends after its terminal typed event
and does not emit `data: [DONE]`.

## Chat Completions streaming

`stream: true` emits real `chat.completion.chunk` deltas as tokens are
generated, over the same scheduler path as `/api/models/:id/infer/stream`, and
terminates with `data: [DONE]`. Time-to-first-token is what the client
observes; deltas are not a finished completion chopped up after the fact.

Disconnecting mid-stream cancels the underlying generation rather than leaving
it running to completion.

A failure that happens after the stream is live cannot change the status line,
so it is sent in band as a `data: {"error": {...}}` event followed by
`[DONE]` — never as a `finish_reason: "stop"` chunk, which would report a
backend failure to the client as a successful empty answer.

## Known limitations

These are real gaps, not rough edges to discover in production:

- **`usage` token counts are estimates.** The scheduler returns generated text,
  not token counts. Streaming responses count emitted tokens exactly for
  `completion_tokens`; everything else is a ~4-characters-per-token estimate.
  Do not bill on these numbers.
- **Multi-turn prompts are rendered from the model *name*.** A single user
  message is passed to the backend untouched, so GGUF models apply the real
  chat template embedded in the file. A multi-turn conversation has to be
  flattened into one prompt before it reaches the backend, and the template
  family is guessed from the model name (Gemma, ChatML/Qwen, Llama 2, Llama 3).
  An unrecognized name falls back to a plain `role: content` transcript, which
  works but is not what the model was tuned on. Naming packages after their
  base model materially improves multi-turn quality.
- **`stop` is enforced at the API layer**, not in the sampler. Output is
  truncated at the first stop string, and streaming cancels generation at that
  point. Non-streaming requests still pay for the tokens generated past it.
- **ONNX embeddings need a conventional encoder contract.** Unusual encoder
  input tensors and fixed batch sizes other than one are not supported, and
  string input requires a packaged Hugging Face `tokenizer.json` (token-ID
  input works without it).
- **GGUF embedding, rerank and classify run on the CPU llama.cpp pack.** The
  standard pack ABI requires the governed device allocator for GPU packs, and
  llama.cpp's CUDA buffers do not support it yet. Builds with an embedded
  llama.cpp backend (`gguf-cuda` and related features) run these tasks
  in-process instead. GGUF string inputs report 0 usage tokens.
- **No function/tool calling, structured output, or `logprobs`**, and no
  `/v1/completions`. `/v1/responses` supports plain text generation only.
