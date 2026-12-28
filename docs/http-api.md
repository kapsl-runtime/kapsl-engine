# HTTP API Reference

The REST API, the dashboard, and Prometheus metrics share one listener,
`http://127.0.0.1:9095` by default (`--http-bind`, `--metrics-port`). Bodies
are JSON; errors are `{"error": "..."}`. Every `/api` route except
`POST /api/auth/login` needs a credential with the role listed below, sent as
`Authorization: Bearer <token>` (see [Authentication](authentication.md)).
While authentication is disabled, only loopback clients are admitted.

The OpenAI-compatible routes (`/v1/models`, `/v1/chat/completions`,
`/v1/responses`, `/v1/embeddings`, `/v1/rerank`; reader role) are documented in
[OpenAI-Compatible API](openai-compatible-api.md).

## Routes

| Method and path | Role | Purpose |
|-----------------|------|---------|
| `GET /api/health` | reader | Model health summary |
| `GET /api/hardware` | reader | Detected devices |
| `GET /api/system/stats` | reader | Process, GPU, and memory-authority snapshot |
| `GET /metrics` | admin | Prometheus metrics |
| `GET /api/models` | reader | List models |
| `GET /api/models/:id` | reader | One model; 404 with `{"error": ...}` for an unknown ID (200 with that body up to 0.3.3) |
| `POST /api/models/start` | admin | Load a model |
| `POST /api/models/:id/stop` | admin | Stop a model; it stays registered |
| `POST /api/models/:id/remove` | admin | Stop and unregister a model |
| `POST /api/models/:id/stage` | admin | Hot-swap phase 1: stage new weights from `{"model_path": ...}` in host RAM |
| `POST /api/models/:id/swap` | admin | Hot-swap phase 2: activate the staged weights |
| `GET /api/models/:id/swap-status` | admin | `supports_swap` and `staged` |
| `GET /api/models/:id/scaling` | reader | Auto-scaling policy |
| `POST /api/models/:id/scaling` | admin | Replace the auto-scaling policy |
| `POST /api/models/:id/infer` | reader | Inference |
| `POST /api/models/:id/infer/stream` | reader | Streaming inference (SSE) |
| `POST /api/rag/query` | reader | Vector search over indexed documents |
| `GET /api/engine/remote-artifacts?remote_url=` | reader | List registry packages |
| `POST /api/engine/package` | admin | Build an `.aimod` |
| `POST /api/engine/push` | admin | Upload an `.aimod` |
| `POST /api/engine/pull` | admin | Download an `.aimod` |
| `GET /api/engine/browse?path=` | admin | List model files on the server (used by the dashboard) |
| `GET /api/extensions` | writer | Installed extensions |
| `GET /api/extensions/marketplace?q=` | writer | Search the marketplace |
| `POST /api/extensions/install` | writer | Install from the marketplace or a local directory |
| `POST /api/extensions/:id/uninstall` | writer | Uninstall |
| `GET /api/extensions/:id/config?workspace_id=` | writer | Read workspace configuration |
| `POST /api/extensions/:id/config` | writer | Set workspace configuration |
| `POST /api/extensions/:id/launch` | writer | Start a connector for a workspace |
| `POST /api/extensions/:id/sync` | writer | Sync connector documents into the RAG index |
| `POST /api/auth/login` | none | Check a credential and return its access |
| `GET /api/auth/access/status` | admin | Authentication summary |
| `GET /api/auth/access/roles` | admin | Users and active keys per role |
| `GET /api/auth/access/users` | admin | List users |
| `POST /api/auth/access/users` | admin | Create a user |
| `PATCH /api/auth/access/users/:id` | admin | Change a user's display name, role, or status |
| `GET /api/auth/access/keys?user_id=` | admin | List API keys |
| `POST /api/auth/access/users/:id/keys` | admin | Create an API key |
| `POST /api/auth/access/keys/:id/revoke` | admin | Revoke an API key |
| `GET /api/auth/roles` | admin | Which role tokens are configured |
| `POST /api/auth/roles` | admin | Replace the role tokens in memory |

Extension bodies are shown in [Extensions & RAG](extensions.md), and user, key,
and role-token bodies in [Authentication](authentication.md).

## Health

```json
{"status": "healthy", "total_models": 2, "healthy_models": 2, "unhealthy_models": 0, "failed_models": 0}
```

`status` is `degraded` when any model has an unhealthy replica pool or a
failed load. Stopped and idle-unloaded models count as healthy.

## Models

`POST /api/models/start`:

```json
{
  "model_path": "/path/to/model.aimod",
  "model_id": 1,
  "topology": "data-parallel",
  "tp_degree": 1,
  "idle_unload_seconds": 600,
  "serving_backend": "vllm",
  "placement": "process",
  "pack_settings": {}
}
```

Only `model_path` is required. Without `model_id` the next free ID is used;
giving the ID of an inactive model loads `model_path` under that ID.

To start a stopped model again, send its `model_id` without `model_path`. It
loads the package it last had, with the same options unless the request names
others. `pack_settings` then changes only the settings it names, and naming
another `serving_backend` drops the settings kept for the old one. Do not send the `model_path` listed by `GET /api/models` instead: for a
loaded package that is the extracted model file, which has no manifest.

The request returns `202` once the load is queued. With `?wait=true` it waits:
`200` when the model is active, `409` with `"reason": "memory_admission"` (and
the `requested` bytes per domain, plus `held_by`: the models that hold that
memory, each with its `priority_weight` and whether it is `busy`) or
`"reason": "device_unavailable"` when it is refused, `500` when the load
fails. `idle_unload_seconds` sets this model's idle timeout
([Idle model unloading](configuration.md#idle-model-unloading)).
`serving_backend` (`auto`, or a backend by the ID or an alias of its pack,
such as `llama-cpp`, `vllm` or `sglang`) chooses the backend for this load instead
of the package's `metadata.serving.backend`. A value that cannot be a backend
ID is `400`; a backend no pack declares, or one the model cannot use, fails
the load ([Serving backend policy](model-packaging.md#serving-backend-policy)).
`placement` (`native`, `process` or `container`) says where the backend of
this load runs, instead of the package's `metadata.serving.placement`
([Where a backend runs](configuration.md#where-a-backend-runs)). A value that
is no placement is `400`; one the pack cannot run in fails the load.
`pack_settings` is an object of settings for the backend pack that serves the
load, on top of the package's; a `null` value removes a setting. A load that
no such pack serves fails when it is given pack settings.

`GET /api/models` lists each model with its status. A model that failed at
startup is `inactive` with `load_error`; an idle-stopped one has
`idle_unloaded: true` and `reloads_on_request`. A model that is stopped to
make room for another model, or is still finishing its requests before that
stop, has `preempted_by` with that model's ID
([Stopping a model that is serving](configuration.md#stopping-a-model-that-is-serving));
one stopped for memory pressure has `stopped_for_pressure: true`
([Under memory pressure](configuration.md#under-memory-pressure)). Requests for
either get HTTP 503 with `Retry-After` until Kapsl has loaded it again.
`backend_pack` names the backend pack that serves a loaded model (`backend`, `profile`, `version`,
`execution_mode`); it is `null` for a model that is not loaded. `replica`
says where the backend of that replica runs (`placement`: `native`, `process`
or `container`, see [Where a backend runs](configuration.md#where-a-backend-runs))
and where the replica is in its life (`stage`: `starting`, `ready`,
`restarting`, `idle`, `stopping`, `gone` or `failed`, with the `reason` when
it is restarting or failed); it is `null` for a model that is not loaded.
While its backend runs, a `process` replica also has the `pid` of the
backend's process, and a `container` replica has `container`: its `name`,
its Docker `id` and its `image` as the pack's manifest names it, by digest.
Both are left out for a `native` replica and while the backend is
restarting, failed or stopped. For example:

```json
{"placement": "process", "stage": "ready", "reason": null, "pid": 48213}
```

```json
{
  "placement": "container", "stage": "ready", "reason": null,
  "container": {
    "name": "kapsl-812-18f3a9c2b1d4e000-0",
    "id": "4f1d2c3b4a5968778695a4b3c2d1e0f9a8b7c6d5e4f30211a0b9c8d7e6f5a4b3",
    "image": "ghcr.io/kapsl-runtime/kapsl-backend@sha256:<digest>"
  }
}
```

`package_path` is the package the model was loaded from, `null` when the
runtime does not know it; `model_path` is the model file inside it. A model
gets no more replicas than its backend pack's manifest allows
(`limits.replicas`). The scaling policy body and its
defaults are in [Model Packaging](model-packaging.md#auto-scaling-policy).

## Inference

### Tensor payload

```json
{
  "input": {"shape": [1, 2], "dtype": "float32", "data": [0, 0, 128, 63, 0, 0, 0, 64]},
  "additional_inputs": [
    {"name": "mask", "tensor": {"shape": [1, 2], "dtype": "int64", "data_base64": "AQAAAAAAAAABAAAAAAAAAA=="}}
  ],
  "session_id": "session-abc",
  "metadata": {"request_id": "req-1", "timeout_ms": 5000, "priority": 1}
}
```

`data` is the tensor's raw little-endian bytes as an array of numbers (the
example is `[1.0, 2.0]`); `data_base64` carries the same bytes as base64 and is
cheaper for large tensors. Send one of the two. Its length must equal the
element count times the dtype size. dtype values: `float32`, `float64`,
`float16`, `int32`, `int64`, `uint8`, `string` (also `fp32`, `fp16`, `i64`,
`u8`, `utf8` and similar).

`metadata` also accepts `force_cpu`, `model_version`, `auth_token`, and the
generation overrides `max_new_tokens` (alias `max_tokens`), `min_new_tokens`
(alias `min_tokens`), `temperature`, `top_p`, `top_k`, `repetition_penalty`,
`seed`, and `stop_token_ids`. Top-level `max_tokens`, `min_tokens`, and
`temperature` are copied into `metadata` unless it already sets them.
`force_cpu` is ignored unless the runtime runs with
`KAPSL_ALLOW_CLIENT_FORCE_CPU=1`. `session_id` is scoped to the caller's
credential. A `rag` object adds retrieved context; see
[Extensions & RAG](extensions.md#query-augmented-inference).

`metadata.priority` picks the scheduler queue. Any value but `0` selects the
throughput queue (served after latency-critical work and rejected under
Emergency memory pressure). `0` asks for the latency-critical queue and counts
only for a caller that may raise its priority
([Authentication](authentication.md#choosing-the-latency-critical-queue)).
Otherwise, in order: a `timeout_ms` under 250 is latency-critical; a batch of
more than 4 rows or numbered inputs (`text.1`, ...) is throughput; the
streaming route is latency-critical; `max_new_tokens` above 1024 is throughput;
anything else is latency-critical. A caller with its own API key or role token
has at most 16 latency-critical requests in flight
(`KAPSL_LATENCY_SLOTS_PER_CALLER`); the rest are served as throughput.

### Media payload

```json
{
  "media": {"kind": "image", "mime_type": "image/png", "base64": "<base64-encoded image>"},
  "tensor_options": {
    "target_width": 224,
    "target_height": 224,
    "layout": "nchw",
    "channels": "rgb",
    "dtype": "float32",
    "normalize": "zero_to_one"
  }
}
```

Kapsl decodes the image or video into the input tensor. `layout` is `nchw`
(default) or `nhwc`; `channels` is `rgb` (default), `bgr`, or `grayscale`;
`normalize` is `auto` (default: `none` for `uint8`, otherwise `zero_to_one`),
`none`, `zero_to_one`, or `minus_one_to_one`. Video (`"kind": "video"`, needs
`ffmpeg`) also takes `frame_count` (default 1), `frame_stride`,
`start_time_ms`, and `end_time_ms`. `additional_media_inputs` adds named media
inputs, and `additional_inputs` named tensors. `KAPSL_DISABLE_INLINE_MEDIA_PREPROCESS`
turns media payloads off.

- `media` takes the data as `base64` or `data_base64`; `tensor_options` can also
  be named `preprocess` or `options`.
- Without `kind`, a `video/` or `image/` `mime_type` decides; otherwise a
  `data:video/` prefix means video, and anything else is an image.
- `dtype` is `uint8`, `float32` (default) or `float64`; `uint8` cannot be
  normalized.
- The tensor shape is `[frames, C, H, W]` (`nchw`) or `[frames, H, W, C]` (`nhwc`),
  with `frames` = 1 for an image.
- `/infer` checks the decoded tensors against the model's inputs and answers 400
  on a mismatch; the streaming route does not.

### Streaming

`POST /api/models/:id/infer/stream` takes the same body and answers with
Server-Sent Events: one `data: {"text": "<token>", "shape": [...], "dtype": "..."}`
event per generated token, then `data: [DONE]`.

### Busy models

A model with a maximum queue wait (`--max-queue-wait-seconds`, see
[Load shedding](configuration.md#load-shedding)) refuses a request that does not
start within it: `503` with a `Retry-After` header, on these routes and the
OpenAI ones. Other overload refusals stay `429`. `POST /api/models/start` takes
`max_queue_wait_seconds` for the model it starts; `0` turns the wait off.

## RAG query

```json
{"workspace_id": "my-workspace", "query": "What is the refund policy?", "top_k": 4, "min_score": 0.1}
```

Optional filters: `source_id`, `source_ids`, `tenant_id`, `allowed_users`,
`allowed_groups`. The response is
`{"status": "ok", "workspace_id": ..., "matches": [...], "count": N}`.

## System stats

```json
{
  "pid": 12345,
  "process_memory_bytes": 1073741824,
  "total_system_memory_bytes": 34359738368,
  "gpu_utilization": 0.42,
  "gpu_memory_bytes": 8589934592,
  "gpu_memory_total_bytes": 25769803776,
  "foreign_gpu_memory_bytes": null,
  "pressure_state": "normal",
  "collected_at_ms": 1720353600000,
  "cuda": {"driver_version": "580.95", "driver_cuda_version": "13.0", "runtime_version": "12.6"},
  "gpu_sampling": "fresh",
  "gpu_sampling_age_secs": null,
  "memory_authority": {
    "model_bytes": 9663676416,
    "domain_used_bytes": 10737418240,
    "domain_budget_bytes": 25769803776,
    "domain_available_bytes": 15032385536,
    "foreign_pressure_active": false,
    "models": [
      {
        "model_id": 0, "owner_kind": "model", "name": "qwen-7b", "replica_count": 2,
        "planned_bytes": 9663676416, "reserved_bytes": 9663676416,
        "committed_bytes": 9663676416, "observed_bytes": 9663676416,
        "used_bytes": 9663676416, "percentage": 100.0
      }
    ],
    "domains": [
      {
        "domain": "cuda:0", "budget_bytes": 25769803776, "planned_bytes": 9663676416,
        "reserved_bytes": 9663676416, "committed_bytes": 9663676416,
        "observed_bytes": 10737418240, "used_bytes": 10737418240,
        "available_bytes": 15032385536, "authority_available_bytes": 15032385536
      }
    ]
  },
  "memory_reclaim": {"equal_weight_idle_floor_seconds": 300, "on_pressure": false, "models": []}
}
```

- `gpu_memory_bytes` and `gpu_memory_total_bytes` are `null` without a GPU
  probe. `foreign_gpu_memory_bytes` is VRAM held by other processes on the GPU,
  `null` unless `KAPSL_COTENANCY_GUARD=1`.
- `pressure_state` is `normal`, `conserve`, or `emergency`; see [Limits under
  pressure](configuration.md#limits-under-pressure). `gpu_sampling` is `fresh`,
  `stale` (a safety margin is applied), or `failed` (no new CUDA growth is
  admitted); `gpu_sampling_age_secs` is set when it is not `fresh`.
- In `memory_authority`, a workload's `used_bytes` sums the largest of
  reserved, committed, or observed bytes of each row it owns. `owner_kind` is
  `model`, or `external_kv_participant` for a backend admitted through the KV
  control socket. Replicas roll up under their base `model_id`; `percentage`
  is the share of `model_bytes`. A domain's `available_bytes` is what a new
  allocation would get; on a CUDA device with an idle pool it can be lower than
  `authority_available_bytes`.
- `memory_reclaim` is described in
  [Seeing what can be released](configuration.md#seeing-what-can-be-released).

## GET /metrics

Prometheus text format; admin role when authentication is enabled. Main
series:

| Metric | Labels | Description |
|--------|--------|-------------|
| `kapsl_inference_total` | `model`, `status` | Inference requests |
| `kapsl_inference_latency_seconds` | `model` | Inference latency histogram |
| `kapsl_ttft_seconds` | `model` | Time to first token |
| `kapsl_queue_wait_seconds` | `model` | Time a request waited in Kapsl's scheduler queues before it was dispatched, OpenAI requests passed to a pack included (empty before 0.3.4) |
| `kapsl_active_inferences` | `model` | Requests running now |
| `kapsl_batch_size` | `model` | Requests per engine dispatch |
| `kapsl_pool_active_replicas`, `kapsl_pool_healthy_replicas` | `model` | Replicas per model |
| `kapsl_pool_queue_depth_high`, `kapsl_pool_queue_depth_low` | `model` | Latency-critical and throughput queue depth |
| `kapsl_prompt_tokens_total`, `kapsl_generated_tokens_total` | `model` | Tokens processed and generated |
| `kapsl_kv_cache_bytes_used`, `kapsl_kv_cache_bytes_capacity`, `kapsl_kv_cache_sequences` | `model` | KV cache use, and the sequences that hold part of it |
| `kapsl_memory_authority_bytes` | `domain`, `model`, `replica`, `class`, `state` | Planned, reserved, committed, and observed bytes |

The CUDA device pool is sampled at scrape time:
`kapsl_gpu_device_pool_allocated_bytes`, `_live_allocations`, `_free_bytes`,
`_free_ranges`, `_largest_free_range_bytes`, and `_fragmentation_ratio` per
`device`, and per owner (`onnx`, `gguf_kv:<model-id>`, `native_kv:<model-id>`)
`kapsl_gpu_device_pool_owner_usage_bytes`, `_owner_quota_guaranteed_bytes`,
`_owner_quota_max_bytes`, `_owner_admitted`, and `_owner_allocatable_bytes`.
Rows of unloaded owners disappear on the next scrape.
`kapsl_device_memory_pooled_bytes` is the fixed pool capacity, not its use.

A backend pack that runs as its own process and takes its KV memory from the
engine adds `kapsl_managed_backend_*` series, labelled by `backend`: backing,
leased, and quarantined KV bytes and the total, allocated, active, and idle
block counts, read from the KV control plane at each scrape. An idle mapped
block is reusable by its participant but is not free on the device, so NVML
usage stays separate. `kapsl_managed_backend_bridge_stage_seconds` times the
steps of a request on its way to a pack that runs as its own process:

| `stage` | What it times |
|---------|---------------|
| `ingress_parse_validation` (replica `ingress`) | Parsing and validating a Chat Completions request before it is relayed to a pack that declares `openai_wire` |
| `plan` | The pack's plan of the request's memory, one round trip to the pack |
| `slot_wait` | The wait for one of the replica's request slots |
| `answer` | From dispatch to the pack's answer, for a request with one answer |
| `stream_head` | From dispatch to the head of a streamed answer |

`mode` is `wire` for an OpenAI request passed on as it is and `tensor` for
the others.

Until 0.3.2 these series existed for managed vLLM only, as
`kapsl_managed_vllm_*`, and a backend's pool of inference sessions was reported
as `kapsl_onnx_session_pool_*`. 0.3.3 exported both old names as well; since
0.3.4 only the new names exist: `kapsl_managed_backend_*{backend="vllm"}`, and
for session pools `kapsl_backend_session_pool_*`, by `backend` and `model`.

## Package management

`POST /api/engine/package` takes the same choices as `kapsl build`:

```json
{
  "model_path": "/absolute/path/to/model.onnx",
  "output_path": "/absolute/path/to/model.aimod",
  "format": "onnx",
  "model_type": "embedding",
  "task": "embed"
}
```

Optional fields: `output_path`, `project_name`, `format`, `model_type`,
`task`, `serving_backend`, `placement` (`native`, `process` or `container`,
stored as `metadata.serving.placement`), `version`, `metadata`, and the
deprecated `framework`.

`POST /api/engine/push`:

```json
{"kapsl_path": "/path/to/model.aimod", "target": "acme/gpt2:prod", "remote_url": "https://api.kapsl.net/v1"}
```

`POST /api/engine/pull`:

```json
{"target": "acme/gpt2:prod", "destination_dir": "/path/to/models", "remote_url": "https://api.kapsl.net/v1"}
```

`target` is `[<repo>/]<model>[:<label>]`. `remote_url` defaults to
`KAPSL_REMOTE_URL` or `https://api.kapsl.net/v1`; `remote_token` overrides the
stored credential.

## Login

`POST /api/auth/login` takes the credential in the `Authorization` header or as
`{"token": "..."}` and needs reader access. Response:

```json
{
  "authenticated": true,
  "auth_enabled": true,
  "role_token_auth_enabled": false,
  "role": "admin",
  "scopes": [],
  "mode": "api-key",
  "access": {"read": true, "write": true, "admin": true}
}
```

`mode` is `api-key`, `role-token`, or `local-loopback` (authentication disabled,
loopback client).
