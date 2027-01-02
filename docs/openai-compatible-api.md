# OpenAI-Compatible API

The Kapsl runtime serves OpenAI-compatible text generation, embeddings and
rerank next to its native `/api` routes. Clients using Chat Completions,
stateless text-only Responses or Embeddings work after changing their base
URL:

```bash
export OPENAI_BASE_URL=http://127.0.0.1:9095/v1
export OPENAI_API_KEY=unused   # or your Kapsl API token, if auth is enabled
```

## Endpoints

| Endpoint | Notes |
| --- | --- |
| `GET /v1/models` | Models that can serve a request: loaded, or stopped for being idle with `--idle-reload` on. Replicas are not listed. |
| `GET /v1/models/{model}` | One model, resolved as in [Naming a model](#naming-a-model) |
| `POST /v1/chat/completions` | Streaming and non-streaming |
| `POST /v1/responses` | Text-only, stateless, streaming and non-streaming |
| `POST /v1/embeddings` | ONNX or GGUF models packaged with `task=embed` |
| `POST /v1/rerank` | GGUF cross-encoders packaged with `model_type=seq-classifier`, `task=rerank` (Jina/Cohere request shape, not an OpenAI endpoint) |

These routes need the same reader access as `/api/models/:id/infer`. With API
authentication on, send the token as `Authorization: Bearer <token>`, which is
what OpenAI clients do with `OPENAI_API_KEY`. See
[Authentication](authentication.md).

## Quick check

```bash
curl http://127.0.0.1:9095/v1/models

curl http://127.0.0.1:9095/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model": "qwen2.5-7b-instruct", "messages": [{"role": "user", "content": "Say hello in five words."}]}'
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
    model="qwen2.5-7b-instruct", input="Say hello in five words.", store=False
)
print(response.output_text)

embeddings = client.embeddings.create(
    model="all-minilm-l6-v2", input=["first document", "second document"]
)
print(embeddings.data[0].embedding)
```

## Naming a model

The `model` field accepts, in order:

1. the name shown by `GET /v1/models` (case-insensitive)
2. `name:version`
3. a numeric model ID, the one `/api/models/:id/infer` takes

Replicas share a name with their primary; the primary is chosen. If nothing
matches, the error lists the models that are loaded. A model stopped for being
idle is reloaded first when `--idle-reload` is on; if its memory is in use the
request fails with `503` and a `Retry-After` header. A model that was stopped
to make room for another one answers the same way, with `model_preempted` in
`error.code` (see
[Stopping a model that is serving](configuration.md#stopping-a-model-that-is-serving)).
A model with a maximum queue wait also answers a request that cannot start in
time with `503` (see [Load shedding](configuration.md#load-shedding)).

## Request priority

Every request goes to one of two scheduler queues. **Latency-critical**
requests are taken first and keep being served under Emergency memory
pressure. **Throughput** requests wait while latency-critical ones are queued,
and are the ones rejected under Emergency pressure.

The `X-Kapsl-Priority` header takes `throughput` (or `1`) or `latency` (or
`latency-critical`, or `0`) on any of these routes; any other value is
rejected with `400`. Any client may ask for `throughput`. `latency` counts
only for a client whose credential may raise its priority: an admin role
token, an API key with admin access or the `priority:latency` scope, or a
loopback client while API authentication is off (see
[Authentication](authentication.md#choosing-the-latency-critical-queue)).
For other clients, and without the header, the runtime decides, in this
order:

1. a call with more than 4 items (embedding inputs, rerank documents) is
   throughput;
2. a streamed response (`stream: true`) is latency-critical, however long;
3. a generation asking for more than 1024 tokens (`max_tokens`,
   `max_completion_tokens` or `max_output_tokens`) is throughput;
4. anything else is latency-critical.

A client that sends its own API key or role token may have at most 16
latency-critical requests in flight across all models. Past that, its
requests are served as throughput until one finishes; a stream counts until
it ends or the client disconnects. `KAPSL_LATENCY_SLOTS_PER_CALLER` sets the
limit, and `0` removes it. Requests without a credential of their own (API
authentication off) have no limit.

## Chat Completions

Honored, mapped onto the runtime sampler: `max_tokens`,
`max_completion_tokens`, `temperature`, `top_p`, `seed`, `stop`, `stream`,
`stream_options.include_usage` and `user`. `top_k` and `repetition_penalty` are
accepted as extensions.

`user` is also the KV-affinity session key, so a client that sets it keeps
reaching the same replica and reusing its prefix cache. An `X-Kapsl-Session`
header takes precedence.

Rejected rather than ignored: `n` greater than 1 (one choice per request) and
non-text content parts such as `image_url`. Any other OpenAI field, including
`frequency_penalty`, `presence_penalty`, `logit_bias`, `response_format`,
`tools` and `tool_choice`, is accepted and **has no effect**, because clients
send these by default. Do not rely on them to constrain output.

`stream: true` emits `chat.completion.chunk` deltas as tokens are generated
and ends with `data: [DONE]`. Disconnecting cancels the generation. A failure
after the stream has started is sent in band as `data: {"error": {...}}`
followed by `[DONE]`, never as an empty `finish_reason: "stop"` answer.

`finish_reason` is `length` when the token limit cut the reply, and `stop` when
the model ended it or a `stop` string matched.

### vLLM, SGLang and other packs that take OpenAI requests

For a model served by a backend pack whose manifest declares `openai_wire`,
such as the vLLM and SGLang packs, Kapsl relays the Chat Completions body to
the pack's adapter with `model` set to the served name (`n` above 1 is still
rejected). The server behind the adapter applies the model's own chat
template, counts tokens and decides which other parameters it honors, so the
parameter notes above and the limitations below apply to the other backends.
See [vLLM](configuration.md#vllm).

## Responses

`POST /v1/responses` accepts a text `input` string or a text-only message
array; message content may be a string or `input_text` / `output_text` parts.
`instructions`, `max_output_tokens`, `temperature`, `top_p`, `seed`, `stream`
and `metadata` are supported. `user`, `prompt_cache_key` and
`safety_identifier` are used for replica and KV-cache affinity. `top_k` and
`repetition_penalty` are accepted as extensions.

Responses are stateless: an omitted `store` or `store: false` is accepted and
the response reports `store: false`. These are rejected with an
OpenAI-shaped `400` error rather than ignored: `store: true`,
`background: true`, `previous_response_id`, `conversation`, a stored `prompt`,
`tools`, a forced `tool_choice`, a `text.format` other than `text`,
`text.verbosity`, `reasoning`, `include`, `top_logprobs`, a `truncation` other
than `disabled`, a `service_tier` other than `auto` or `default`, and non-text
input.

Streaming uses the Responses lifecycle events, including `response.created`,
`response.output_text.delta` and `response.completed`. The stream ends after
its terminal event, without `data: [DONE]`.

A reply that `max_output_tokens` cut has status `incomplete` with
`incomplete_details.reason: "max_output_tokens"`, and its stream ends with
`response.incomplete`.

## Embeddings

`POST /v1/embeddings` accepts every OpenAI input form: a string, an array of
strings, one token-ID array, or an array of token-ID arrays. Models must be
packaged with `task=embed`:

- **ONNX** packages use Kapsl's masked-mean pooling and normalization. String
  inputs use the `tokenizer.json` packaged beside the model; token-ID inputs
  skip tokenization.
- **GGUF** packages (`model_type=embedding`, or `causal-lm` for decoder
  embedders such as Qwen3-Embedding) use llama.cpp with the model's own
  pooling (mean, CLS or last token), which `metadata.embed.pooling`
  overrides. Strings are tokenized with the GGUF file's vocabulary, and all
  inputs of a request are embedded in one engine call.

`encoding_format` is `float` (default) or `base64`, the little-endian bytes of
the float32 vector. `user` is a replica affinity key, with `X-Kapsl-Session`
taking precedence. `dimensions` requests a vector no larger than the model's
own: Kapsl shortens the vector and L2-normalizes it, which only helps models
trained for shortening.

For ONNX models `usage.prompt_tokens` and `usage.total_tokens` are exact and
exclude padding. For GGUF models they count token-ID inputs and report 0 for
string inputs.

Limits: 8,192 tokens per input, 300,000 tokens per request and 2,048 inputs.
A smaller tokenizer or model sequence limit wins; for GGUF models the
per-input limit is the smaller of `KAPSL_GGUF_CTX_PER_SEQ` (default 2,048) and
the model's training context. Empty and mixed-type inputs are rejected with an
OpenAI-shaped `400` error.

## Rerank

`POST /v1/rerank` scores documents against a query with a cross-encoder. It
uses the Jina/Cohere request shape that llama-server also serves, so existing
rerank clients work unchanged:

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
`index` in the request, cut to `top_n`, and with `document.text` when
`return_documents` is true. The score is the model's raw head output, as
llama-server returns it, so compare scores within one model rather than
against a fixed threshold. `usage` reports 0 tokens.

The model must be a GGUF cross-encoder packaged with
`model_type=seq-classifier` and `task=rerank`; Kapsl refuses to load one
without a classification head. Rerankers converted with a `rerank` prompt
template (such as Qwen3-Reranker) use it; others use llama-server's
`[BOS] query [EOS] [SEP] document [EOS]` layout.

## Known limitations

- **`usage` and `finish_reason` need a backend that reports them.** The
  llama.cpp and ONNX packs count the tokens of the prompt, with the chat
  template, and of the reply, without its end token. For a backend that
  reports nothing, and for a library pack that runs in a process of its own
  (`placement: process`), the counts are estimated at about 4 characters per token
  and a cut reply still says `stop`. Do not bill on estimated numbers.
- **Multi-turn chat templates are chosen by model name.** A single user
  message reaches the backend untouched, so GGUF models apply the chat
  template embedded in the file. A conversation is flattened into one prompt
  using the template family found in the model name (`gemma`, `deepseek`,
  `qwen`, `llama-3`/`llama3`, `llama-2`/`llama2`). Other names get a plain
  `role: content` transcript, which works but is not what the model was tuned
  on, so name packages after their base model.
- **`stop` is applied by Kapsl, not the sampler.** Output is cut at the first
  stop string and streaming cancels generation there, but a non-streaming
  request still generates the tokens past it.
- **ONNX embeddings need a conventional encoder.** Unusual input tensors and
  fixed batch sizes other than one are not supported, and string input needs
  a packaged Hugging Face `tokenizer.json`.
- **GGUF embedding, rerank and classification run on the CPU llama.cpp
  pack.** The CUDA llama.cpp pack serves text generation only.
- **No function or tool calling, structured output or `logprobs`, and no
  `/v1/completions`.**
