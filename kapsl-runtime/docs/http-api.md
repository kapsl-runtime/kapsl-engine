# HTTP API Reference

The runtime exposes a REST API on `http://127.0.0.1:9095` by default. All endpoints use JSON unless noted. Authentication details are in [Authentication](./authentication.md).

## Base URL

```
http://<host>:<port>/api
```

Default: `http://127.0.0.1:9095/api`

---

## Health

### GET /api/health

Check that the runtime is up.

**Auth**: none required

```bash
curl http://127.0.0.1:9095/api/health
```

```json
{"status": "ok"}
```

---

## Models

### GET /api/models

List all loaded models.

**Auth**: reader

```bash
curl http://127.0.0.1:9095/api/models \
  -H "Authorization: Bearer <token>"
```

### GET /api/models/:id

Get details for one model.

**Auth**: reader

### POST /api/models/start

Load a model from disk.

**Auth**: admin

```json
{
  "model_path": "/path/to/model.aimod",
  "model_id": 1,
  "topology": "data-parallel",
  "tp_degree": 1
}
```

### POST /api/models/:id/stop

Stop a model (keeps it registered).

**Auth**: admin

### POST /api/models/:id/remove

Unload and remove a model from the registry.

**Auth**: admin

### GET /api/models/:id/scaling

Read the auto-scaling policy for a model.

**Auth**: reader

### POST /api/models/:id/scaling

Update the auto-scaling policy.

**Auth**: admin

```json
{
  "min_replicas": 1,
  "max_replicas": 4,
  "target_queue_depth": 5,
  "scale_down_threshold": 2,
  "cooldown_seconds": 300
}
```

---

## Inference

### POST /api/models/:id/infer

Run inference on a loaded model.

**Auth**: reader

#### Tensor payload

```json
{
  "input": {
    "shape": [1, 1, 28, 28],
    "dtype": "float32",
    "data": [0, 0, 0, 63]
  }
}
```

Large tensors can be sent as base64 to avoid JSON number overhead:

```json
{
  "input": {
    "shape": [1, 1, 28, 28],
    "dtype": "float32",
    "data_base64": "AAAAPw=="
  }
}
```

Additional named inputs (for multi-input models):

```json
{
  "input": { "shape": [1, 10], "dtype": "int64", "data": [...] },
  "additional_inputs": [
    {
      "name": "style",
      "tensor": { "shape": [1, 1, 256], "dtype": "float32", "data": [...] }
    }
  ]
}
```

Full optional fields:

```json
{
  "input": { ... },
  "additional_inputs": [],
  "session_id": "session-abc",
  "metadata": {
    "request_id": "req-1",
    "timeout_ms": 5000,
    "priority": 1,
    "force_cpu": false,
    "auth_token": "token-if-not-in-header"
  }
}
```

`metadata.priority` picks the scheduler queue: any value but `0` puts the
request in the throughput queue (served after latency-critical work and
rejected under Emergency memory pressure). `0` asks for the latency-critical
queue and counts only for a caller whose credential may raise its priority (an
admin role token, an API key with admin access or the `priority:latency` scope, or a loopback client while
API authentication is disabled; see
[Authentication](authentication.md#choosing-the-latency-critical-queue)). For
other callers, and without it, in order: a `timeout_ms` under 250 is
latency-critical; a batch of more than 4 rows or numbered inputs (`text.1`,
...) is throughput, on either route; the streaming route is latency-critical;
a `max_new_tokens` above 1024 is throughput; anything else is
latency-critical. One caller with its own API key or role token has at most 16
latency-critical requests in flight (`KAPSL_LATENCY_SLOTS_PER_CALLER`); the
rest are served as throughput.

`metadata.force_cpu` is ignored unless the runtime was started with
`KAPSL_ALLOW_CLIENT_FORCE_CPU=1`.

#### Media payload (images / video)

```json
{
  "media": {
    "kind": "image",
    "mime_type": "image/png",
    "base64": "<base64-encoded-image>"
  },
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

| `normalize` value | Range | Description |
|------------------|-------|-------------|
| `zero_to_one` | [0, 1] | Divide pixels by 255 |
| `minus_one_to_one` | [−1, 1] | Standard normalisation |
| `imagenet` | mean/std | ImageNet channel normalisation |
| `none` | raw | No normalisation |

Video fields: `frame_count`, `frame_stride`, `start_time_ms`, `end_time_ms` (requires `ffmpeg`).

#### dtype values

`float32`, `float64`, `float16`, `int32`, `int64`, `uint8`, `string`

---

## RAG

### POST /api/rag/query

Query indexed documents with vector search.

**Auth**: reader

```json
{
  "workspace_id": "my-workspace",
  "query": "What is the capital of France?",
  "top_k": 4,
  "min_score": 0.1
}
```

---

## System

### GET /api/hardware

List detected hardware accelerators (GPUs, etc.).

**Auth**: reader

### GET /api/system/stats

Host-level runtime process stats, sampled by the monitor loop.

**Auth**: reader

```json
{
  "pid": 12345,
  "process_memory_bytes": 1073741824,
  "total_system_memory_bytes": 34359738368,
  "gpu_utilization": 0.42,
  "gpu_memory_bytes": 8589934592,
  "gpu_memory_total_bytes": 25769803776,
  "foreign_gpu_memory_bytes": 2147483648,
  "pressure_state": "normal",
  "collected_at_ms": 1720353600000,
  "memory_authority": {
    "model_bytes": 9663676416,
    "domain_used_bytes": 10737418240,
    "domain_budget_bytes": 25769803776,
    "domain_available_bytes": 15032385536,
    "foreign_pressure_active": false,
    "models": [
      {
        "model_id": 0,
        "owner_kind": "model",
        "name": "qwen-7b",
        "replica_count": 2,
        "planned_bytes": 9663676416,
        "reserved_bytes": 9663676416,
        "committed_bytes": 9663676416,
        "observed_bytes": 9663676416,
        "used_bytes": 9663676416,
        "percentage": 100.0
      }
    ],
    "domains": [
      {
        "domain": "cuda:0",
        "budget_bytes": 25769803776,
        "planned_bytes": 9663676416,
        "reserved_bytes": 9663676416,
        "committed_bytes": 9663676416,
        "observed_bytes": 10737418240,
        "used_bytes": 10737418240,
        "available_bytes": 15032385536
      }
    ]
  }
}
```

`gpu_memory_bytes` / `gpu_memory_total_bytes` are `null` when no GPU probe is
available. `foreign_gpu_memory_bytes` is the VRAM held by co-tenant processes
sharing the GPU; it is `null` unless the co-tenancy guard is enabled.
`pressure_state` is one of `normal`, `conserve`, or `emergency`.

`memory_authority` is the backend-neutral host/device accounting snapshot. Each
workload's `used_bytes` sums the largest of reserved, committed, or observed
bytes for every owned row, avoiding double-counting accounting states.
`owner_kind` is `model` for in-process models and `external_kv_participant` for
an opaque backend admitted through the KV control listener. Model replicas are
rolled up under their base `model_id`; `percentage` is the workload's share of
`model_bytes`.

### GET /metrics

Prometheus metrics endpoint.

**Auth**: admin

---

## Package management

### POST /api/engine/package

Build an `.aimod` package from a model file.

**Auth**: admin

```json
{
  "model_path": "/absolute/path/to/model.onnx",
  "output_path": "/absolute/path/to/model.aimod"
}
```

### POST /api/engine/push

Push an `.aimod` package to a remote registry.

**Auth**: admin

```json
{
  "package_path": "/path/to/model.aimod",
  "remote_url": "https://registry.kapsl.ai"
}
```

### POST /api/engine/pull

Pull an `.aimod` package from a remote registry.

**Auth**: admin

```json
{
  "package_id": "my-model:v1.0",
  "output_path": "/path/to/model.aimod",
  "remote_url": "https://registry.kapsl.ai"
}
```

---

## Extensions

### GET /api/extensions

List installed extensions.

**Auth**: writer

### GET /api/extensions/marketplace

Search the extension marketplace.

**Auth**: writer
**Query**: `?q=search-term`

### POST /api/extensions/install

Install an extension from the marketplace or a local path.

**Auth**: writer

```json
{"extension_id": "connector.s3"}
```

### POST /api/extensions/:id/uninstall

Uninstall an extension.

**Auth**: writer

### POST /api/extensions/:id/config

Update extension configuration.

**Auth**: writer

### POST /api/extensions/:id/launch

Start an extension sidecar process.

**Auth**: writer

### POST /api/extensions/:id/sync

Trigger a RAG sync for a connector extension.

**Auth**: writer

---

## Authentication management

### POST /api/auth/login

Validate a token and return session info. Used by the web dashboard on login.

**Auth**: none (presents token in body or `Authorization` header)

```json
{"token": "my-api-key"}
```

Response:

```json
{
  "authenticated": true,
  "role": "admin",
  "mode": "api-key",
  "access": {"read": true, "write": true, "admin": true}
}
```

### GET /api/auth/access/status

Summary of the current auth configuration.

**Auth**: admin

### GET /api/auth/access/users

List all users.

**Auth**: admin

### POST /api/auth/access/users

Create a new user.

**Auth**: admin

```json
{"username": "alice", "role": "reader"}
```

### POST /api/auth/access/users/:id/keys

Create an API key for a user.

**Auth**: admin

```json
{"name": "service-key", "role": "reader"}
```

### POST /api/auth/access/keys/:id/revoke

Revoke an API key.

**Auth**: admin

### GET /api/auth/roles

Read role-token configuration.

**Auth**: admin

### POST /api/auth/roles

Update role-token configuration.

**Auth**: admin
