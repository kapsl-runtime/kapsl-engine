# Configuration

The runtime is configured with `kapsl run` flags and environment variables.
Where both exist, the flag wins. `kapsl` without a subcommand is the same as
`kapsl run`, except that `kapsl` alone at a terminal prints the help, and
`kapsl run --help` lists every flag. At a terminal, `kapsl run` with no model
asks which to start, then the serving backend, placement and HTTP port that
its flags and the package leave open; see the
[CLI user guide](kapsl-cli-user-guide.md#run-models-kapsl-run).

## CLI flags

| Flag | Default | Description |
|------|---------|-------------|
| `[MODEL_OR_BUNDLE]...`, `-m, --model <PATH>` | none | `.aimod` packages or `.kapsl-bundle` files to load at startup. Positional paths and `--model` can be mixed. |
| `--offline` | off | No backend network access (`KAPSL_OFFLINE=1`). Packs must be cached or carried by a bundle. |
| `--transport <MODE>` | `socket` | Native transport: `socket`, `tcp`, `shm`, `hybrid`, or `auto`. |
| `-s, --socket <PATH>` | `/tmp/kapsl.sock` (Windows `\\.\pipe\kapsl`) | Unix socket or named pipe. |
| `--bind <ADDR>`, `--port <PORT>` | `127.0.0.1`, `9096` | Native TCP listener. A non-loopback bind needs `KAPSL_TCP_AUTH_TOKEN`. |
| `--shm-size-mb <MIB>` | `256` | Shared-memory pool for `shm`, `hybrid`, and `auto` (`KAPSL_SHM_SIZE_MB`). |
| `--http-bind <ADDR>` | `127.0.0.1` | HTTP API, dashboard, and metrics address. A non-loopback bind needs `KAPSL_ALLOW_INSECURE_HTTP=1`. |
| `--metrics-port <PORT>` | `9095` | HTTP API, dashboard, and metrics port. |
| `--grpc-port`, `--grpc-bind`, `--grpc-max-message-bytes` | off, `127.0.0.1`, `16777216` | gRPC listener; `grpc-server` builds only. See [gRPC](grpc.md). |
| `--mcp-port <PORT>` | off | MCP endpoint; `mcp-server` builds only. See [MCP](mcp.md). |
| `--state-dir <DIR>` | none | Holds `rag-data/`, `extensions/`, `extensions-config/`, and `auth-store.json`. Overrides `KAPSL_RAG_STORAGE_ROOT`, `KAPSL_EXTENSIONS_ROOT`, `KAPSL_EXT_CONFIG_ROOT`, and `KAPSL_AUTH_STORE_PATH`. |
| `--performance-profile <P>` | `auto` | `auto`, `standard`, `balanced`, `throughput`, or `latency`. Sets the four scheduler flags below unless you set them yourself; `balanced` and `throughput` also select `hybrid` transport, `latency` selects `socket`. |
| `--batch-size`, `--scheduler-queue-size`, `--scheduler-max-micro-batch`, `--scheduler-queue-delay-ms` | `4`, `256`, `4`, `2` | Batching and per-priority queue limits (the `standard` profile uses these values). |
| `--max-queue-wait-seconds <S>` | off | Load shedding: refuse a request that waits longer than this for its turn, with `503` and `Retry-After`. See [Load shedding](#load-shedding). |
| `--topology <T>`, `--tp-degree <N>` | `data-parallel`, `1` | `data-parallel`, `tensor-parallel`, `pipeline-parallel`, or `mixed`. |
| `--serving-backend <B>` | package's | Backend for the models given on the command line, in place of `metadata.serving.backend`. See [Serving backend policy](#serving-backend-policy). |
| `--pack-setting <KEY=VALUE>` | none | One setting of the backend pack that serves those models, on top of the package's. Repeatable. See [Serving backend policy](#serving-backend-policy). |
| `--placement <P>` | pack's | Where the backends of those models run: `native`, `process` or `container`. See [Where a backend runs](#where-a-backend-runs). |
| `--idle-unload-seconds`, `--idle-unload-model`, `--idle-reload` | off | See [Idle model unloading](#idle-model-unloading). |
| `--fail-fast` | off | See [When a startup model does not load](#when-a-startup-model-does-not-load). |
| `--reclaim-idle-floor-seconds`, `--preempt-grace-seconds`, `--reclaim-on-pressure` | `300`, `30`, off | See [Releasing memory when it is short](#releasing-memory-when-it-is-short). |
| `--kv-control-socket`, `--kv-control-lease-ttl-ms`, `--kv-shared-pool-profile` | off, `30000` | See [External KV participants](#external-kv-participants). |
| `--kv-compression-bits <BITS>` | off | KV-cache compression for LLMs: `2`, `3`, or `4` (`KAPSL_LLM_KV_COMPRESSION_BITS`). |
| `-y, --yes` | off | Ask nothing at a terminal; also taken before any command, as in `kapsl --yes run`. Without a terminal nothing is asked anyway. |

The performance profiles set these values:

| Profile | `--batch-size` | `--scheduler-queue-size` | `--scheduler-max-micro-batch` | `--scheduler-queue-delay-ms` |
|---------|----------------|--------------------------|-------------------------------|------------------------------|
| `latency` | 1 | 128 | 1 | 0 |
| `standard` | 4 | 256 | 4 | 2 |
| `balanced` | 8 | 512 | the batch size | 3 |
| `throughput` | 16 | 2048 | the batch size | 6 |

`auto` goes by the largest model given at startup: from a batch size of 16
below 500 MB down to 2 from 8 GB on, and less on a host with little free
memory.

ONNX models run on the `onnx` backend pack. It takes its ONNX Runtime
settings as one pack setting, `onnx_tuning`: an object with `memory_pattern`,
`disable_cpu_mem_arena`, `session_buckets`, `bucket_dim_granularity`,
`bucket_max_dims`, `peak_concurrency_hint` and `intra_op_threads`. A package
sets it under `metadata.serving.onnx.onnx_tuning`; a load sets it with
`--pack-setting 'onnx_tuning={"session_buckets":8}'`, which replaces the whole
object. A setting the package leaves out takes the pack's default; the pack
keeps one session per logical core, at most four, unless `peak_concurrency_hint`
says otherwise. A model that generates text is loaded once, whatever the
setting.

The `--onnx-*` flags, `--onnx-model-tuning`, the `KAPSL_ORT_*` variables and
`KAPSL_MODEL_PEAK_CONCURRENCY` of earlier releases are gone since 0.3.4. Kapsl warns at startup when one of the
variables is set; a removed flag is refused as an unknown argument.

## Environment variables

### Authentication and network

| Variable | Description |
|----------|-------------|
| `KAPSL_API_TOKEN_READER`, `KAPSL_API_TOKEN_WRITER`, `KAPSL_API_TOKEN_ADMIN` | Role tokens. See [Authentication](authentication.md). |
| `KAPSL_AUTH_STORE_PATH` | Users and API keys (default `~/.kapsl/auth-store.json`). |
| `KAPSL_TCP_AUTH_TOKEN` | Shared token for native TCP; required for a non-loopback `--bind`. |
| `KAPSL_ALLOW_INSECURE_HTTP` | `1` allows a non-loopback HTTP and MCP bind. Put TLS in front. |
| `KAPSL_ALLOW_INSECURE_GRPC` | `1` allows a non-loopback gRPC bind. |
| `KAPSL_MCP_ALLOWED_HOSTS` | Extra comma-separated `Host` authorities the MCP endpoint accepts. |
| `KAPSL_ALLOW_CLIENT_FORCE_CPU` | `1` honours a client's `metadata.force_cpu`. Off by default, because such requests skip GPU queueing. |
| `KAPSL_LATENCY_SLOTS_PER_CALLER` | Latency-critical requests one client with its own API key or role token may have in flight across all models (default `16`, `0` for no limit). See [Authentication](authentication.md#choosing-the-latency-critical-queue). |

### Storage, registry, and extensions

| Variable | Description |
|----------|-------------|
| `KAPSL_MODEL_CACHE_DIR` | Cache for unpacked model weights (default `.kapsl-model-cache/` next to the `.aimod`). |
| `KAPSL_MODEL_CACHE_MAX_MIB`, `KAPSL_MODEL_CACHE_MAX_BYTES` | Cache size limit; least recently used entries are evicted. |
| `KAPSL_MODEL_CACHE_RESERVED_FREE_MIB`, `KAPSL_MODEL_CACHE_RESERVED_FREE_BYTES` | Free disk space to keep after cache operations. |
| `KAPSL_PACKAGE_TMP_DIR` | Temporary directory for unpacking `.aimod` archives. |
| `KAPSL_REMOTE_URL` | Default registry for push and pull (default `https://api.kapsl.net/v1`). |
| `KAPSL_REMOTE_TOKEN` | Bearer token for push and pull. |
| `KAPSL_REMOTE_TOKEN_STORE_PATH` | Where `kapsl login` saves credentials (default `~/.kapsl/remote-token-store.json`). |
| `KAPSL_EXTENSIONS_ROOT` | Installed extensions (default `extensions/` in the working directory). |
| `KAPSL_EXT_CONFIG_ROOT` | Extension configuration (default `extensions-config/`). |
| `KAPSL_RAG_STORAGE_ROOT` | RAG documents and vector store (default `rag-data/`). |
| `KAPSL_EXTENSION_MARKETPLACE_URL` | Marketplace catalog (default `https://api.kapsl.net/api/v1/extensions/marketplace`). |
| `KAPSL_EXTENSION_ALLOW_UNPINNED` | `1` installs marketplace archives whose catalog entry has no SHA-256 pin. A pin that is present is always checked. |

### Backends and inference

| Variable | Description |
|----------|-------------|
| `KAPSL_PROVIDER_POLICY` | `fastest` (default) picks the fastest available execution provider; `manifest` requires the provider the package declares. |
| `KAPSL_LLM_ISOLATE_PROCESS` | `1` runs the backend of each model whose pack brings a library in a process of its own, as `placement: process` does; `0` turns that off even when the package asks for it. See [Where a backend runs](#where-a-backend-runs). |
| `KAPSL_DISABLE_INLINE_MEDIA_PREPROCESS` | Reject `media` payloads; clients must send tensors. |
| `KAPSL_FAIL_FAST` | Same as `--fail-fast`. |
| `KAPSL_SCHEDULER_QUEUE_OVERFLOW_POLICY` | What happens when a request finds its queue full (`--scheduler-queue-size`): `block` (default) makes it wait, `drop_newest` refuses it, and `drop_oldest` refuses the request that has waited longest, or a streamed request itself. A refused request gets HTTP `429`. A package can set `metadata.scheduler.queue_overflow_policy`; the variable wins. |
| `KAPSL_LLM_ALLOW_SCHEDULER_MICROBATCH` | `1` applies `--scheduler-max-micro-batch` and `--scheduler-queue-delay-ms` to ONNX models that generate text. Without it these models always get `1` and `0`. |

Backend-pack variables (`KAPSL_BACKEND_CACHE_DIR`, `KAPSL_OFFLINE`,
`KAPSL_LAZY_BACKENDS`, and index and key overrides) are listed in
[Lazy Backend Packs](backend-packs.md#operator-overrides).

### When a startup model does not load

`kapsl run a.aimod b.aimod c.aimod` loads every package before it serves. If
one fails, for example because it does not fit in GPU memory beside the
others or because its package cannot be read, Kapsl logs the reason and serves
the models that did load.

A model that was refused for memory gets one more load first, after the
others have loaded. For that load the loaded models give back the KV memory
they hold and do not use, as their idle KV pools do by themselves a little
later. No model is stopped for another at startup.

The failed model stays in `GET /api/models` with `"status": "inactive"` and
the reason in `load_error`. It keeps its model ID, so you can load it later
with `POST /api/models/start` (same `model_id` and package path). That request
can also free memory for it; see
[Releasing memory when it is short](#releasing-memory-when-it-is-short).

Kapsl exits when no model loads. With `--fail-fast` or `KAPSL_FAIL_FAST=1` it
exits when any startup model fails, which suits a deployment that needs every
model.

### CPU threads

Kapsl fixes one CPU thread budget at startup. It sets the thread count of each
llama.cpp context and limits how many replicas the autoscaler gives a CPU
model.

| Variable | Description |
|----------|-------------|
| `KAPSL_CPU_THREADS` | Total threads for CPU inference. Default: the physical cores the process may use (CPU affinity and container quotas are respected). |
| `KAPSL_CPU_THREADS_PER_REPLICA` | Threads of one CPU replica. Default: `KAPSL_CPU_THREADS` divided by the number of models that start on the CPU, but at least 4 (or all threads on a smaller host). |
| `KAPSL_GGUF_THREADS` | Threads of each llama.cpp context. When a model starts on the CPU, or the host has no GPU, Kapsl sets it to the per-replica share; a value you set is kept. Otherwise llama.cpp uses 4. Keep it at or below the physical core count: more threads than cores can make llama.cpp many times slower. |

The autoscaler adds a replica to a CPU model only while that model's replicas
leave room for one more under `KAPSL_CPU_THREADS`. A llama.cpp replica counts
its context's threads; any other replica counts the per-replica share. So one
CPU model keeps one replica on every core, and two CPU models on 16 cores get
8 threads each and may grow to two replicas each. A scaling policy's minimum
replica count is always met.

For more, smaller replicas, lower the threads of one: on 16 cores,
`KAPSL_GGUF_THREADS=4` allows four llama.cpp replicas, and
`KAPSL_CPU_THREADS_PER_REPLICA=4` allows four ONNX replicas (set
`intra_op_threads` to 4 in the `onnx` pack's `onnx_tuning` to limit each
session too). Extra replicas cost
memory and are added only under sustained load.

The settings are read when a model loads. `KAPSL_GGUF_THREADS` reaches every
llama.cpp context in the process, including GPU models. On a GPU host where no
model starts on the CPU Kapsl does not set it, so set it yourself before
loading a GGUF model on the CPU later. `RAYON_NUM_THREADS` sizes the separate
pool that runs `force_cpu` requests.

### CPU memory

Kapsl charges the CPU memory of models and requests to one budget: 80% of the
smallest of the machine's RAM, the container's memory limit, and
`KAPSL_CPU_MEMORY_LIMIT_MB` (in MiB) when you set it. KV caches may take at
most half of that budget, and weights, sessions and running requests together
at most the other half. A model that does not fit is refused, as on a GPU.

### Load shedding

By default a request waits until it is served, however long that takes: in
the scheduler's queue, or inside a backend that takes the OpenAI wire, such
as vLLM or SGLang. Under sustained overload every request is answered, but
late. With a maximum queue wait, Kapsl refuses the requests that cannot start
in time, so the others keep their latency and clients know to come back:

```bash
kapsl run model.aimod --max-queue-wait-seconds 10
```

- A model then runs only as many requests at once as its backend serves
  together: the batch size the backend reports (for vLLM and SGLang the most
  sequences they run at once), times its healthy replicas. The others wait
  for a turn, latency-critical requests first, then in arrival order.
- A request that gets no turn within the wait is refused with HTTP `503`, a
  `Retry-After` header and a message that says how many requests run and
  wait. `Retry-After` is the time the requests in front of it are likely to
  take, from the recent time a request holds its turn, between 1 and 300
  seconds. Native transports get the same refusal as an overload error.
- `0` turns it off. `kapsl add-model --max-queue-wait-seconds` and the
  `max_queue_wait_seconds` field of `POST /api/models/start` set it for one
  model. A package sets its own default in `metadata.scheduler`:

```yaml
scheduler:
  max_queue_wait_seconds: 10
  # Requests one replica runs at once, when the backend's batch size is not
  # the right number, for example for an ONNX model with several sessions.
  max_in_flight: 8
```

The load's setting wins over the package's. A wrong value in the package
fails the load. When the gate is on, the log has one
`✓ Start gate for model N` line with the turns per replica.

### Limits under pressure

Every two seconds Kapsl compares memory and GPU use with the thresholds below.
`GET /api/system/stats` reports the result as `pressure_state`, which is
`normal` below all of them:

| State | Starts at | What changes |
|-------|-----------|--------------|
| `conserve` | 80% of the [CPU memory](#cpu-memory) budget, 85% of a GPU's budget, or 85% GPU utilization | Nothing, unless you set a token limit for this state |
| `emergency` | 90% of the CPU memory budget, or 95% of a GPU's budget | [Throughput requests](openai-compatible-api.md#request-priority) are refused with HTTP `429`; the others generate at most 128 tokens |

| Variable | Default |
|----------|---------|
| `KAPSL_SERVER_PRESSURE_MEMORY_CONSERVE_PCT`, `KAPSL_SERVER_PRESSURE_MEMORY_EMERGENCY_PCT` | `80`, `90` |
| `KAPSL_SERVER_PRESSURE_GPU_MEM_CONSERVE_PCT`, `KAPSL_SERVER_PRESSURE_GPU_MEM_EMERGENCY_PCT` | `85`, `95` |
| `KAPSL_SERVER_PRESSURE_GPU_UTIL_CONSERVE_PCT`, `KAPSL_SERVER_PRESSURE_GPU_UTIL_EMERGENCY_PCT` | `85`, not set |
| `KAPSL_SERVER_PRESSURE_CONSERVE_MAX_NEW_TOKENS`, `KAPSL_SERVER_PRESSURE_EMERGENCY_MAX_NEW_TOKENS` | not set, `128` |

A busy GPU is normal for a server, so utilization alone leads to `emergency`
only when you set a threshold for it. The working memory of an
[elastic ONNX model](#elastic-onnx-memory) does not count towards a GPU's
budget here: a run that finds no room is refused on its own, and unused working
memory goes back when another model needs it. These limits free no memory; for
that, see [Under memory pressure](#under-memory-pressure).

### Idle model unloading

By default a model stays loaded until you stop or remove it. When Kapsl shares
a GPU with other work, such as a training job, it can stop unused models so
the other work can use their memory:

```bash
kapsl run --idle-unload-seconds 900 ./models/assistant.aimod
```

| Flag | Variable | Description |
|------|----------|-------------|
| `--idle-unload-seconds <SECONDS>` | `KAPSL_IDLE_UNLOAD_SECONDS` | Idle timeout for every model; `0` turns it off. |
| `--idle-unload-model <MODEL_ID>=<SECONDS>` (repeatable) | `KAPSL_MODEL_IDLE_UNLOAD_SECONDS` (comma-separated) | Timeout for one model; `0` keeps it loaded. |
| `--idle-reload` | `KAPSL_IDLE_RELOAD=1` | Load an idle-stopped model again when its next request arrives. |

All three are off unless set. A model uses the first of these that is set:
the `idle_unload_seconds` it was started with (`POST /api/models/start` or
`kapsl add-model --idle-unload-seconds`), its `--idle-unload-model` entry, then
`--idle-unload-seconds`. `0` or no value keeps it loaded. Startup models get
IDs from 0 in command-line order (`--model` paths first), and `kapsl list`
shows them. This keeps an embedding model loaded and stops the LLM after ten
idle minutes:

```bash
kapsl run embed.aimod llm.aimod --idle-unload-model 0=0 --idle-unload-model 1=600
```

`GET /api/models` reports each model's timeout as `idle_unload_seconds`.

#### What counts as idle

The idle timer starts when a model finishes loading and again whenever a
request ends. A request runs from acceptance until its response is complete; a
stream runs until it ends or the client disconnects. Requests on every
interface count (native and OpenAI-compatible HTTP, gRPC, MCP, socket, TCP,
shared memory); health checks, metrics, and listings do not.

Kapsl checks every few seconds. A model idle past its timeout is stopped with
all its replicas, as `POST /api/models/{id}/stop` does. Kapsl never stops a
model with queued work or a running start, stop, swap, or scale operation, and
never cuts off a request: it finishes on the loaded model or finds the model
stopped.

#### A stopped model

An idle-stopped model keeps its ID and package path. `kapsl list` shows it as
`idle`; `GET /api/models` reports it inactive with `idle_unloaded: true`.
Without `--idle-reload` it answers with the same "not loaded" error as a
manually stopped model. Start it again with `POST /api/models/start` and its
`model_id` (it keeps its ID and options) or `kapsl add-model` (new ID).

#### Reloading on the next request

With `--idle-reload`, a request on any interface loads the model again. While
stopped it stays listed in `/v1/models` and addressable by name; `kapsl list`
shows `idle (reloads)` and `GET /api/models` reports
`reloads_on_request: true`. The request, and any that arrive meanwhile, wait
for the load. If the client disconnects the load still finishes. Large models
can take minutes, so give clients a timeout that covers a cold start.

The reload goes through normal memory admission. If the memory is not free,
the request fails and the model stays stopped:

| Interface | Response |
|-----------|----------|
| OpenAI-compatible routes | HTTP 503, `Retry-After: 10`, and a message naming the model and the denied memory |
| `/api/models/{id}/infer` and `/infer/stream` | HTTP 503, `Retry-After: 10`, body with `"reason": "idle_reload_memory_unavailable"` and `"retry_after_seconds": 10` |
| gRPC, MCP, socket, TCP, shared memory | An error with the same message |

Kapsl then waits 10 seconds before trying again; requests in between fail at
once. A reload that fails for another reason, such as a backend that does not
start, returns HTTP 500 with the cause. Only models stopped by the idle
unloader reload; stop or remove a model yourself to keep it down.

A reload takes memory back from whatever else uses the device. If requests can
arrive while a training job runs, leave `--idle-reload` off when training must
never lose memory to inference.

#### Memory that is freed

Stopping a model frees its weights, KV cache, and workspaces. On a CUDA device
that uses Kapsl's device pool (see
[GPU memory and shared KV](#gpu-memory-and-shared-kv)), that memory returns to
the pool, and the pool's allocation returns to the driver only after the last
model on that device stops. Until then other processes cannot use it.

Idle stops are logged at `info` with an `[idle-unload]` prefix, reloads with
`[idle-reload]`.

### Releasing memory when it is short

When a model cannot load because its memory is in use, or an elastic KV pool
(of a vLLM, SGLang or llama.cpp pack) or the
[working memory of an ONNX model](#elastic-onnx-memory) cannot grow, Kapsl
releases memory held by other models instead of failing at once. This applies
to `POST /api/models/start`, `kapsl add-model`, reloads on request, and KV
growth. Levels, cheapest first:

| Level | What is released | Effect on the model |
|-------|------------------|---------------------|
| `kv` | The unused part of an idle elastic KV pool, as much as needed, down to its smallest size, or the unused working memory of an ONNX model. Needs an elastic pool, which vLLM, llama.cpp and ONNX have by default on one GPU. | Keeps serving; the pool grows again under load. |
| `unload` | The whole replica: extra replicas first, then the model. | Stopped, as by idle unloading. |

#### Which models give up memory

Each model has a priority weight, 1 unless set in the package metadata as
`scheduling.priority_weight` or with `KAPSL_MODEL_PRIORITY_WEIGHTS`
(comma-separated `MODEL_ID=WEIGHT`, `*` for every model, for example
`KAPSL_MODEL_PRIORITY_WEIGHTS=0=10,*=1`). For a model of weight W that needs
memory:

- KV pools of models of weight W or lower are trimmed, only as much as needed.
  For KV growth, a pool of another weight-W model that grew in the last 30
  seconds is left alone, so two busy models do not take memory from each other
  in turns.
- Idle models of a lower weight may be unloaded.
- Idle models of weight W may be unloaded once idle for
  `--reclaim-idle-floor-seconds` (default 300; `0` allows only lower weights;
  also `KAPSL_RECLAIM_IDLE_FLOOR_SECONDS`).
- For a model load, models of a lower weight that are serving may be stopped
  after all of the above: see
  [Stopping a model that is serving](#stopping-a-model-that-is-serving).
- Models of a higher weight are never touched.

A model is idle when no request runs or waits on it. Every lower-weight option
is used before a higher-weight one. Among equal weights Kapsl first unloads
the model whose reload costs least: longest idle, quickest to load (load times
are measured), most memory freed. If everything it could release together
would not be enough, it releases nothing and the load fails. Models with a
running load, stop, swap, or scale operation are skipped. A model stopped
this way is preempted, as one stopped while serving is (see below): its
requests get HTTP 503 with `Retry-After`, no request loads it again, and Kapsl
loads it again once the memory it held is free. Each release is logged at `warn` with a `[memory-reclaim]`
prefix. When a KV pool should grow and cannot, the reason is logged at `info`,
at most once a minute. When a load cannot fit, the log line names the models
that hold the memory, each with its weight and whether it is serving. So do
the `409` reply of `POST /api/models/start` (in `error`, and as a `held_by`
list of `model_id`, `priority_weight`, `busy`, `domain` and `bytes`) and the
result line of `kapsl add-model`.

#### Stopping a model that is serving

A model load may also take the memory of a model with a lower weight that is
serving requests. Kapsl does this last, when the idle KV memory and the idle
models do not free enough, and only if the load fits afterwards.

- The model takes no new requests. They get HTTP 503 with `Retry-After` and
  the reason `model_preempted` (`error.code` on the OpenAI routes).
- Requests that run or wait in its queue get `--preempt-grace-seconds`
  (default 30; also `KAPSL_PREEMPT_GRACE_SECONDS`) to finish. What still runs
  then is cancelled: a request fails with HTTP 429 and the same message, and
  a stream ends with an error.
- The model is stopped with all its replicas, and the load that waited goes
  on.
- No request loads the stopped model again, also with `--idle-reload`: a
  lower weight cannot take the memory back. Kapsl looks every 15 seconds and
  loads it again once the memory it held is free, for example after the other
  model is stopped, but not while any model is loading. Starting or stopping
  it yourself ends that.
- `kapsl list` shows the model as `draining for N` while its requests finish
  and as `preempted by N` once it is stopped, where N is the model that took
  the memory. `GET /api/models` reports `preempted_by: N` in both states.

Models of the same or a higher weight are never stopped this way, and KV
growth and memory pressure never stop a model that is serving. Every model
has weight 1 unless you set weights, so this happens only between models you
gave different weights. `--preempt-grace-seconds 0` turns it off: a load then
fails when the idle models do not free enough.

#### Under memory pressure

With `--reclaim-on-pressure` (or `KAPSL_RECLAIM_ON_PRESSURE=1`), Kapsl checks
every 5 seconds whether a GPU is above 92% of its budget or squeezed by a
process outside Kapsl. If so it trims idle KV pools, then unloads models that
have served no request for `--reclaim-idle-floor-seconds` (with `0`, any idle
model), lowest weight first, until use is back at 85%, then waits 30 seconds
before releasing again. Unlike a load, pressure releases what it can even
when that is not enough.

- While a model loads, pressure only trims KV pools.
- In the two minutes after a model has loaded, pressure is put down to that
  model: it trims and unloads only models of that model's weight or lower,
  and if that is not enough it stops the model that loaded, unless a request
  runs on it. A model of a higher weight keeps serving.
- A model stopped for pressure is preempted: its requests get HTTP 503 with
  `Retry-After` and the reason `model_preempted`, also with `--idle-reload`.
  Kapsl loads it again once the memory it held is free and loading it keeps
  the GPU at or below 85%. `kapsl list` shows it as `preempted (pressure)`,
  and `GET /api/models` reports `stopped_for_pressure: true`.

Kapsl sees other processes only with `KAPSL_COTENANCY_GUARD=1` (see
[Sharing a GPU with other processes](#sharing-a-gpu-with-other-processes));
without it only Kapsl's own use above 92% starts a release, and Kapsl says so
at startup. Memory freed on a pooled GPU helps other processes only once every
model on that GPU has stopped (see
[Memory that is freed](#memory-that-is-freed)).

#### Seeing what can be released

`GET /api/system/stats` includes a `memory_reclaim` object:

```json
"memory_reclaim": {
  "equal_weight_idle_floor_seconds": 300,
  "on_pressure": false,
  "models": [
    {
      "model_id": 1,
      "priority_weight": 1,
      "idle_seconds": 1840,
      "queued": false,
      "reload_seconds": 37.2,
      "releasable_bytes": { "kv": 3221225472, "unload": 7516192768 }
    }
  ]
}
```

`equal_weight_idle_floor_seconds` is `null` when the floor is `0`.
`idle_seconds` is `null` while a request runs. `reload_seconds` is the last
measured load time, or a typical one on this host. `releasable_bytes` is what
each level would free now.

### Sharing a GPU with other processes

With `KAPSL_COTENANCY_GUARD=1`, Kapsl asks `nvidia-smi` every two seconds how
much GPU memory is held by processes outside Kapsl, such as a training job,
and leaves that memory to them:

- The GPU's budget drops by that memory at once. When the other process frees
  memory, the budget comes back by a quarter of the difference every two
  seconds.
- Model loads, KV growth, the [release of memory](#under-memory-pressure) and
  the [limits under pressure](#limits-under-pressure) all go by the lowered
  budget.
- While other processes take more than a tenth of a GPU's budget, the
  autoscaler adds no replicas for queued requests.

With `CUDA_DEVICE_MEMORY_LIMIT` or `KAPSL_GPU_MEMORY_LIMIT_MB` set, the memory
is taken off that limit, not off the whole card.

Kapsl's own processes do not count: pack adapters and the servers they start,
such as vLLM and its workers, whether they run as child processes or in
containers that Kapsl created. A process that Kapsl cannot trace back to itself
does, for example one in somebody else's container.

`GET /metrics` then has these gauges per `device`:

| Metric | Meaning |
|--------|---------|
| `kapsl_cotenancy_foreign_vram_bytes` | Memory held by the other processes |
| `kapsl_cotenancy_kv_ceiling_bytes` | The GPU's budget now |
| `kapsl_cotenancy_kv_ceiling_target_bytes` | The budget it is returning to |
| `kapsl_cotenancy_squeeze_active` | `1` while the autoscaler is held back |

The guard covers memory only, not how much of the GPU's compute the others
use. Under CUDA MPS, `nvidia-smi` reports all memory as held by the MPS server,
so the numbers are unreliable and Kapsl logs a warning. Use MPS limits or MIG
there.

### GPU memory and shared KV

The CUDA release build (`cuda` feature) sizes one process-owned CUDA pool
automatically on each device a pooled model uses. Before any backend or ONNX session is built, Kapsl plans the startup
models and chooses, per device:

```text
declared       = min(physical VRAM, configured process/device cap)
safe budget    = min(declared, live free VRAM) - max(10% of declared, 512 MiB)
required       = max(planned pooled weights and workspaces, 256 MiB)
growth room    = max(required / 4, 256 MiB, safe budget / 16)
pool capacity  = align_down(min(required + growth room,
                                safe budget - known external weights - unpooled reserve), 2 MiB)
```

If the capacity is below `required`, preflight fails before an ONNX session is
created. The default unpooled reserve is 20% of the safe budget, at least
1 GiB and at most a third; it keeps room for backend scratch, native-KV
fallback, and later models. The pool cannot grow or shrink while models use it;
later starts pass admission only while the retained room lasts. After the last
model on a device stops, Kapsl releases the pool and creates a new one for the
next pooled model. With no startup models, the pool is created when the first
pooled model targets the device.

A model is pooled when its route allocates from the runtime pool: GGUF on the
signed `llama-cpp/cuda12` pack (KV, when its KV pool is
[not elastic](#elastic-llamacpp-kv)), ONNX on a signed `onnx/tensorrt10` pack, or on
`onnx/cuda12` when its memory is [not elastic](#elastic-onnx-memory), and a
model on any other native backend pack for an accelerator whose manifest
declares `capabilities.governed_device_allocator`, under the same conditions.
Such a pack takes all its device memory from the pool. At startup such a pack's model counts toward the
pool with the pack's `memory` estimate: its accelerator bytes, the model's
weights and their workspace.

Only a pooled model is admitted to the pool, with a guarantee: the bytes its
load plans to take from the pool, at most a quarter of the pool and only as
much as is not already guaranteed to other models.
`KAPSL_GPU_PACK_GUARANTEED_BYTES` sets the guarantee for the models of a
backend pack instead; `0` gives them none. `KAPSL_GPU_PACK_MAX_BYTES` caps
what the pack's models may hold. Both are lists of `<pack id>=<bytes>` with optional `k`, `m` or `g`
suffixes, for example `onnx=2g,llama-cpp=512m`; a `_N` suffix on the name sets
them for device `N`, and a pack the device's list does not name takes the
value of the list for every device. The 0.3.2 settings
`KAPSL_GPU_{ONNX,GGUF,NATIVE}_{GUARANTEED,MAX}_BYTES` are not read since
0.3.4; Kapsl warns at startup when one is set. Models whose backend runs in a process of its own,
such as vLLM and SGLang, reserve their memory on the device but hold no share of the pool, so
they do not shrink what pooled models can use.

| Variable | Description |
|----------|-------------|
| `KAPSL_GPU_DEVICE_POOL_MODE[_N]` | `auto`, `fixed`, or `off`; a per-device value wins. Omitted: `auto` in the CUDA release build, `fixed` when bytes are given, `off` in other builds. |
| `KAPSL_GPU_DEVICE_POOL_BYTES[_N]` | Exact fixed pool size, with optional `k`, `m`, or `g` suffix. Never resized. |
| `KAPSL_GPU_DEVICE_POOL_UNPOOLED_RESERVE_BYTES[_N]` | Reserve for automatic mode; same suffixes, `0` allowed, never reduced. |
| `KAPSL_GPU_PACK_GUARANTEED_BYTES[_N]` | Pool guarantee per backend pack, as `<pack id>=<bytes>,...`; `0` allowed. Default: what the model's load plans, at most a quarter of the pool. |
| `KAPSL_GPU_PACK_MAX_BYTES[_N]` | Most of the pool per backend pack, written the same way. |
| `CUDA_DEVICE_MEMORY_LIMIT[_N]` | Strict process/device VRAM cap used by automatic sizing (also set by HAMi). A malformed value fails startup. |
| `KAPSL_GPU_MEMORY_LIMIT_MB` | Process VRAM cap in MiB when no CUDA-specific cap is set. |
| `KAPSL_PROVIDER_MEMORY_LIMITS` | Limits for non-CPU, non-CUDA provider domains as `provider[:device]=size`, for example `metal=8g,directml:0=6g`. Device entries win over provider-wide ones. |
| `KAPSL_COTENANCY_GUARD` | `1` leaves room for the memory of other processes on the GPU. See [Sharing a GPU with other processes](#sharing-a-gpu-with-other-processes). |
| `KAPSL_GGUF_DISABLE_SHARED_KV` | `1` forces llama.cpp native KV for GGUF, for diagnosis or rollback. |
| `KAPSL_GPU_DEVICE_POOL_DISABLED` | Internal override with the highest precedence: admission accounting stays on without a physical pool. |

If implicit automatic sizing fails, Kapsl logs a breakdown and runs without a
pool; explicit `auto` and every `fixed` setting fail startup instead. A global
byte setting still conflicts with a per-device `auto` or `off` mode.

Every backend is resampled every two seconds. Changes in backend-owned host,
CUDA, Metal/CoreML, DirectML, ROCm, or custom provider memory resize the
owning lease. If use has already crossed a hard limit, Kapsl keeps the
observed value, closes admission, and applies the normal pressure policy.

#### Elastic llama.cpp KV

A GGUF model on the signed `llama-cpp/cuda12` pack gets a KV pool of its own
that holds only what its sequences use, and gives memory back when they end.
Without it the model takes its KV blocks from the device pool above, which
keeps its size while models use it.

| `metadata.serving.kv.live_resize` | KV |
|---|---|
| not set | Elastic. From the device pool where you set that pool up (`KAPSL_GPU_DEVICE_POOL_MODE`, `KAPSL_GPU_DEVICE_POOL_BYTES`, or a guarantee or maximum for `llama-cpp`), or where the GPU or its driver cannot map memory in pieces. |
| `true`, or an object as below | Elastic. The load fails where that is not possible. |
| `false` | From the device pool. |

```yaml
metadata:
  serving:
    kv:
      live_resize:
        shrink_idle_seconds: 60     # default 60, at most 3600
```

`metadata.serving.kv` holds the settings of Kapsl's own KV memory, so the key
does not name a backend.
Since 0.3.4 only this key turns it on. `live_resize` in a backend's own
section (`metadata.serving.llama_cpp.live_resize`, as 0.3.2 packages write
it) is a setting of the pack like any other, and a pack that does not know it
refuses the load and names it. The same key works for the
[vLLM](#live-resizing) and [SGLang](#elastic-sglang-kv-pool) packs. With an
elastic pool:

- Kapsl reserves address space for the model's largest KV (every slot at its
  full context) and maps GPU memory behind it as sequences grow: what the
  reservation needs, and at least 64 MiB or a quarter of the pool when the
  device has room for that. Each step is admitted against the device's memory
  budget first.
- The pool starts at its block table plus one block per layer, rounded up to
  the CUDA VMM granule, and never shrinks below that.
- Blocks are handed out lowest first. Memory above the highest block in use
  is returned after it stayed unused for `shrink_idle_seconds`, and at once
  when another model needs it (the `kv` level of
  [Releasing memory when it is short](#releasing-memory-when-it-is-short)).
  Memory below a block in use stays mapped, so one long-lived sequence near
  the top keeps what lies under it.
- Before a request starts, Kapsl maps room for the KV it will need (prompt
  plus `max_new_tokens`, at most the context) and holds all of it until the
  request ends, so a running request does not run out of KV memory.
- When the device has no room for it, the request waits until other requests
  end or other models give memory back, which Kapsl asks them for. After 30
  seconds, or the request's own timeout if that is shorter, it is refused with
  HTTP 429.
- The model takes nothing from the device pool: the block table sits in the
  first blocks of its own pool. In automatic mode a device that serves only
  such models therefore gets no device pool, and the memory its growth room
  would hold stays free for the models. A pool you set with
  `KAPSL_GPU_DEVICE_POOL_MODE` or `KAPSL_GPU_DEVICE_POOL_BYTES` is created as
  before.

This applies to text generation on the `llama-cpp/cuda12` pack, on Linux (see
[Backend Packs](backend-packs.md)). CPU models and pooled tasks (embed, rerank,
classify) have no KV pool of this kind.

#### Elastic ONNX memory

An ONNX model on the signed `onnx/cuda12` pack keeps its weights and the
working memory of its runs in two pools of its own (since 0.3.4). Working
memory is mapped when a run needs it and given back when the model is idle, so
other models on the GPU can use it. Otherwise the model takes both from the
device pool, which keeps its size while models use it.

| `metadata.serving.kv.live_resize` | Memory of the model |
|---|---|
| not set | Elastic. From the device pool where you set that pool up (`KAPSL_GPU_DEVICE_POOL_MODE`, `KAPSL_GPU_DEVICE_POOL_BYTES`, or a guarantee or maximum for `onnx`), or where the GPU or its driver cannot map memory in pieces. |
| `true`, or an object with `shrink_idle_seconds` | Elastic. The load fails where that is not possible. |
| `false` | From the device pool. |

- Unused working memory is returned after `shrink_idle_seconds` (default 60,
  at most 3600), and at once when another model needs it (the `kv` level of
  [Releasing memory when it is short](#releasing-memory-when-it-is-short)).
  The weights stay until the model is unloaded.
- Before a run starts, Kapsl holds the memory that runs of this input size
  needed before. If the GPU has no room for that, even after asking other
  models, the request is refused with HTTP 429.
- For an input size it has not measured yet, Kapsl makes room for an estimate
  and runs the request in any case. If the GPU is full during the run, that
  request ends with HTTP 429; the model and its other requests go on.

Set `live_resize: false` when a model must keep its memory between requests.
Once another model has taken what an idle model gave back, requests can be
refused until there is room again.

This applies on Linux, to ONNX models that do not generate text. TensorRT
models, text generation and other platforms use the device pool.

### Serving backend policy

The package field `metadata.serving.backend` selects a deployment target (see
[Model Packaging](model-packaging.md#serving-backend-policy) for the values and
`kapsl backend-plan`). `--serving-backend` on `kapsl run` (or `serving_backend`
in `POST /api/models/start`) chooses for that load instead and is checked
against the same rules. A value other than `auto` names a backend by the ID
or an alias of its signed pack, such as `llama-cpp`, `vllm` or `sglang`;
`--pack-setting <key>=<value>` (or `pack_settings` in the start API) then sets
that pack's settings for the load on top of the package's
`metadata.serving.<backend id>`.

### Where a backend runs

A backend runs in one of three places:

| Placement | The backend runs |
| --- | --- |
| `native` | inside the engine process, as a library the engine loads |
| `process` | in a process of its own, which the engine starts, supervises and stops |
| `container` | in a container, which the engine starts, supervises and stops |

Without a setting, a backend runs where its pack is made to run: a pack that
brings a library (llama.cpp, ONNX Runtime) inside the engine, a pack that
brings its own program (vLLM, SGLang) in a process, and a pack whose manifest
names a container image in that image. A backend that has packs of both kinds
runs outside a container unless the load asks for `container`. The package
field `metadata.serving.placement` asks for another placement:

```yaml
metadata:
  serving:
    backend: onnx
    placement: process
```

`kapsl build --placement` writes it. `--placement` on `kapsl run` and
`kapsl add-model` (or `placement` in `POST /api/models/start`) asks for that
load, in place of the package.

A model is served the same way in every placement. Not every pack runs in
every placement. A load that asks for a placement gets a pack of its backend
that runs there, and is refused with the reason when none does:

- A pack that brings its own program does not run inside the engine.
- A pack that brings a library runs in a process unless it takes its device
  memory from the engine's allocator, as the CUDA profiles of the ONNX pack
  do; those run inside the engine only. A pack that takes its KV memory from
  the engine, as the CUDA profile of the llama.cpp pack does, runs in a
  process on Linux only. A request or an answer that crosses to the process
  holds about 6 MB of tensor data at most.
- A pack runs in a container only when its manifest names a container image,
  and then only there: on Linux, with Docker. Installing the pack pulls the
  image by the digest its signed manifest names, as `docker pull` would;
  starting a model never pulls. Offline (`KAPSL_OFFLINE`), the image has to
  be in Docker already (`docker pull` or `docker load` it).

The process-isolation settings are another way to ask for `process`. With
`KAPSL_LLM_ISOLATE_PROCESS=1`, or `metadata.llm.isolate_process_strict: true`
in the package, a load that names no placement and whose pack brings a
library runs in a process of its own. A placement that the load or the
package names stands. If the pack cannot run in a process, or its process does
not start, the backend runs inside the engine and Kapsl logs a warning; under
strict isolation (`KAPSL_LLM_ISOLATE_PROCESS_STRICT=1` as well, or
`isolate_process_strict` in the package) the load fails instead.
`metadata.llm.isolate_process: true` alone changes nothing.

### vLLM

vLLM runs from its signed pack, `vllm/cu130-flash-attn`, built from
`integrations/vllm` in
[kapsl-integrations](https://github.com/kapsl-runtime/kapsl-integrations). A
package built or run with `--serving-backend vllm` is served with the normal
command:

```bash
kapsl run ./qwen.aimod
```

Kapsl installs the pack on first use (`kapsl backend install vllm`,
`kapsl backend ensure` or a bundle prepare it ahead of time; with `--offline`
or `KAPSL_LAZY_BACKENDS=0` it must already be installed) and starts the pack's
adapter as a child process. The adapter checks the pack's certified Python
environment (Python, PyTorch, vLLM and `kapsl-vllm-connector` at the versions
the pack pins) and starts vLLM on a loopback port in its own process group,
so stopping the adapter stops vLLM too. Anything else fails closed; Kapsl never falls back to another backend.
Kapsl restarts the adapter within bounds and stops it when the model is
unloaded or Kapsl exits. The vLLM endpoint is not exposed. The pack needs a
Linux CUDA host. `KAPSL_VLLM_PYTHON`, which the adapter reads, points it at
your own certified environment instead. That environment needs a C compiler
(`gcc`) on the host: Triton, which vLLM uses, compiles its launcher on first
use. The pack brings the launcher compiled.

Package settings live under `metadata.serving.vllm` (or `--pack-setting`); the
pack's settings schema checks them, and unknown keys are refused:

```yaml
metadata:
  serving:
    backend: vllm
    vllm:
      max_model_len: 4096
      kv_cache:
        mode: auto
        target_concurrency: 16
        headroom_percent: 20
        max_bytes: 2147483648
        strict: true
      startup_timeout_seconds: 600
      enforce_eager: false
```

Defaults: a 1,024-token context, exact `auto` sizing, 20% KV headroom, the
resolved per-replica concurrency target, an
[elastic KV pool](#live-resizing) on one GPU, compiled execution, and a
600-second startup timeout (300 seconds with `enforce_eager: true`). The planner derives
the cache geometry from the pinned vLLM configuration without allocating the
cache and asks the memory authority for an exact single-use grant before vLLM
starts. If the target does not fit, Kapsl first drops headroom, then lowers
concurrency to the largest whole number of sequences that fits;
`strict: true` rejects that reduction. `min_bytes` and `max_bytes` are optional
limits, and `mode: fixed` takes one exact `bytes` value. Every grant is
block-aligned and holds at least one maximum-length sequence on every
tensor-parallel rank. Kapsl passes vLLM a negligible
`gpu_memory_utilization` (`0.000000001`) only to disable vLLM's own
whole-device free-memory check, so co-resident replicas can start; the grant
and `--kv-cache-memory-bytes` decide the cache size.

`process_overhead_bytes` is the GPU memory charged per vLLM process on each
device beyond weights, KV, workspace, and CUDA graphs (CUDA context and
allocator reserve); default 768 MiB, `0` removes it. Raise it if a model is
admitted and then fails with `exceeded its safe memory budget after backend
load`.

#### Live resizing

An elastic KV pool gives memory back while the model is idle, so other models
on the GPU can use it. It starts at the size a fixed pool has and never grows
past it unless you set `maximum_concurrency`. On one GPU with `mode: auto` it
is the default:

| `metadata.serving.kv.live_resize` | KV pool |
|---|---|
| not set | Elastic on one GPU. Fixed on several GPUs, with `min_bytes` or `strict: true`, and in the other modes. |
| `true`, or an object as below | Elastic. Needs `mode: auto`; a model that cannot have an elastic pool is refused. |
| `false` | Fixed. |

```yaml
metadata:
  serving:
    kv:
      live_resize:
        maximum_concurrency: 32         # default: the concurrency target
        grow_utilization_percent: 80    # default 80
        shrink_utilization_percent: 25  # default 25
        shrink_idle_seconds: 60         # default 60, at most 3600
```

`live_resize` under `vllm.kv_cache`, as 0.3.2 packages write it, is still read
in this release, with a warning. `maximum_concurrency` must be at least the
concurrency target.

Set `live_resize: false` when a model must keep its whole KV pool, or its
prefix cache, between requests. Once another model has taken the memory an
idle pool gave back, requests wait in vLLM's queue until the pool can grow.

A model that cannot have the elastic pool it would get by default starts with
a fixed one, and the adapter's log says why. Kapsl reserves a virtual range
for the largest pool and maps only the admitted part of it.

- **Growth.** At the grow threshold, or as soon as a request's reservation
  does not fit, Kapsl admits and maps zeroed CUDA VMM segments before vLLM
  sees new blocks; the request waits in vLLM's queue meanwhile. A step adds
  one `max_model_len` request or a quarter of the pool, whichever is more, or
  what the waiting reservation needs. If the GPU has no room, Kapsl grows by
  only what the reservation needs and, failing that, asks other models for it
  (see [Releasing memory when it is short](#releasing-memory-when-it-is-short)).
  Threshold growth with no reservation waiting never takes memory from
  another model.
- **Shrink.** The target is what running requests hold plus room: use halfway
  between the thresholds and at least one more `max_model_len` request; an
  empty pool goes to its smallest size. Segments are released whole; the
  startup segment goes in one piece once running requests fit in the smallest
  size. Cached prefixes in the released blocks are lost. The connector drains
  the tail: free tail blocks leave vLLM's free
  queue at once and held ones leave as their requests free them, so a shrink
  can proceed while requests run as long as their blocks fit the smaller pool.
  A drain not finished within 120 seconds, or during which a request is turned
  away for lack of space, is cancelled and the tail returns to use. The
  connector acknowledges a retirement only after every batch scheduled before
  it has run, so vLLM keeps its async scheduling.
- **Failures.** An incomplete acknowledgement, a timeout other than a
  cancelled drain, a CUDA release failure, or an ambiguous detach fences the
  replica and keeps or quarantines the affected memory; it is never reassigned
  on a guess.

#### Compiled execution

`enforce_eager: false` (the default) runs vLLM with `torch.compile` and CUDA
graphs, which decode faster. `enforce_eager: true` passes `--enforce-eager`:
faster startup and no CUDA graph memory. Admission charges the graph pool on
every device before vLLM starts: 24 MiB per decoder layer (`num_hidden_layers`
in `config.json` or its `text_config`), at least 512 MiB, or 2 GiB when the
layer count is unknown. The charge appears as the `model-session` class of
`kapsl_memory_authority_bytes`.

The deprecated top-level `gpu_memory_utilization` and
`kv_cache.mode: legacy_fraction` remain explicit compatibility paths and
conflict with an exact `kv_cache` object. A tensor-parallel placement runs one
rank per device, up to the pack's `limits.tensor_parallel` when it declares
one, and each rank gets an exact grant. Use `CUDA_VISIBLE_DEVICES` to choose
the GPUs Kapsl sees.

The pack declares `openai_wire`, so the OpenAI routes pass a request to its
adapter after authentication, model resolution, pressure admission, priority
selection, and session scoping: Kapsl sets `model` to the served name and
forwards the JSON body, and the adapter relays vLLM's status, JSON, or SSE
bytes. Client credentials are never forwarded.

### SGLang

SGLang runs from its signed pack, `sglang/cu130`, built from
`integrations/sglang` in kapsl-integrations. A SafeTensors causal-LM
generation package built or run with `--serving-backend sglang` is served by
it. Kapsl installs and supervises the pack as for vLLM; its adapter starts
SGLang on a loopback port behind the Kapsl and OpenAI-compatible APIs.

Unless its pool is [elastic](#elastic-sglang-kv-pool), SGLang is an **opaque**
KV participant that allocates its own pool at startup:

- Kapsl bounds the pool with `--max-total-tokens` and admits the whole static
  footprint at load: weights, a workspace estimate, and the pool (sized from
  `config.json`: two 16-bit vectors per layer and KV head per token).
- Each request takes a capacity lease through the KV control socket, charged
  on top of the pool, so the device needs headroom beyond the static
  footprint. A request Kapsl cannot admit yet waits inside SGLang.
- The replica becomes routable when SGLang answers `/health` and has
  registered a pool no larger than the admitted one.

The adapter checks the pack's certified Python environment (Python, PyTorch,
SGLang and `kapsl-sglang-adapter` at the versions the pack pins) and refuses
any other version, KV ABI, shared-pool profile, or configuration variable.
`KAPSL_SGLANG_PYTHON`, which the adapter reads, selects your own environment
instead. SGLang needs a Linux CUDA host, one CUDA device, and one scheduler
rank. The pack's `limits.replicas` bounds how many replicas of a model the
autoscaler starts.

Package settings live under `metadata.serving.sglang`; unknown keys are
errors:

```yaml
metadata:
  serving:
    backend: sglang
    sglang:
      max_total_tokens: 16384       # KV pool size in tokens
      context_length: 8192          # passed as --context-length
      kv_pool_bytes: 268435456      # admit this instead of the estimate
      startup_timeout_seconds: 300  # 30 to 1800
```

`max_total_tokens` defaults to 4096 per unit of `--batch-size`. Set
`kv_pool_bytes` when the KV geometry cannot be read from `config.json`. The
adapter sets `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=false`, because
SGLang's default health probe generates a token and would fail when the
device budget is exhausted.

#### Elastic SGLang KV pool

In the adapter's shared-pool tier Kapsl owns SGLang's KV memory as a CUDA VMM
pool and resizes it, as for vLLM. Such a pool never shrinks below one full
context, so it is the default only where that saves memory:

| `metadata.serving.kv.live_resize` | KV pool |
|---|---|
| not set | Elastic when one full context (`context_length`, or the model's own) fits in half of the pool SGLang would allocate itself. The architecture must be `LlamaForCausalLM`, `MistralForCausalLM`, `Qwen2ForCausalLM` or `Qwen3ForCausalLM`, `kv_pool_bytes` must not be set, and the GPU must map memory in pieces. Otherwise opaque. |
| `true`, or an object as below | Elastic. |
| `false` | Opaque. |

With the default pool of 16,384 tokens, that mostly means a package that sets
`context_length` to 8,192 or less.

```yaml
metadata:
  serving:
    backend: sglang
    sglang:
      context_length: 8191          # longest request; sets the smallest pool
      max_total_tokens: 65535       # the most the pool may grow to
    kv:
      live_resize:
        grow_utilization_percent: 80    # default 80
        shrink_utilization_percent: 25  # default 25
        shrink_idle_seconds: 60         # default 60, at most 3600
```

`live_resize: true` uses the defaults. In this mode:

- Load admits only weights and workspace. Before each start Kapsl reserves a
  grant for the smallest pool (one full context plus SGLang's padding token)
  and provisions it when the adapter registers. The pool has one stripe per K
  or V buffer (twice the layer count); models with more than 126 layers are
  refused.
- Both pool limits are rounded up to whole CUDA VMM granules per stripe.
  SGLang starts with `--max-total-tokens` one below the rounded maximum and
  with `--context-length`.
- `context_length` defaults to `max_position_embeddings`. Set it lower when
  that is larger than the pool should ever shrink to; the pool never shrinks
  below one full context.
- Growth follows the vLLM rules, one token per block: when a request is turned
  away or leased utilization reaches the grow threshold, by one full context,
  a quarter of the pool, or the shortfall, whichever is most; with no room it
  grows by what the request needs or asks other models for it.
- Shrinking happens after utilization stays at or below the shrink threshold
  for `shrink_idle_seconds`, and only while the server holds no lease, because
  SGLang places tokens anywhere in the pool. An idle pool shrinks straight to
  its smallest size. Reclaim for other models follows the same rule.
- `kv_pool_bytes` applies to the opaque pool only and is refused here.

The elastic tier needs SGLang's multi-head attention pool with page size 1 and
16-bit KV, which the adapter checks at startup.

### External KV participants

`--kv-control-socket <PATH>` enables the local control plane for
out-of-process KV participants. Without it, Kapsl makes a private listener
when a model that starts with it runs on a pack that takes its KV memory from
Kapsl; you need the flag for a participant you run yourself. The path must be absolute, its parent must exist, and it must differ
from `--socket`. On Unix the socket is created with mode `0600`; Kapsl refuses
to replace a non-socket path or an active listener.

```bash
install -d -m 0700 /run/kapsl
kapsl run \
  --kv-control-socket /run/kapsl/kv-control.sock \
  --kv-control-lease-ttl-ms 30000 \
  --kv-shared-pool-profile \
    'kapsl-vllm-connector,0.7.3,<vllm-version>,vllm-v1-packed-cuda-ipc/flash-attn' \
  --kv-shared-pool-profile \
    'kapsl-vllm-connector,0.7.3,<vllm-version>,vllm-v1-packed-cuda-vmm/flash-attn-blnhc'
```

`--kv-shared-pool-profile` (repeatable) is the allowlist for `shared_pool`
participants: adapter ID, adapter version, backend version, and compatibility
profile of a conformance-tested adapter. Add only tuples whose attention
write/read probes passed; for vLLM, run the connector's
`kapsl-vllm-flash-attn-probe` with `--allowlist-output FILE`, which writes the
allowlist value only when every check passes. A registration with another tuple
is rejected before any device memory is allocated. Backend packs that this
engine starts itself need no entry: the signed pack vouches for its adapter.
With an empty allowlist, opaque `kv_connected` participants still work and
every `shared_pool` registration from outside the engine is rejected.
`--kv-control-lease-ttl-ms` (at least 1000) caps the heartbeat lease;
a participant may ask for less, never more.

- **Opaque (`kv_connected`)** participants keep backend-owned KV. Each cache
  pool must name a bounded host, CUDA, or provider domain, and reservations
  go through the same memory authority as built-in backends; admission fails
  before allocation when the budget is exhausted. CUDA domains need a
  `gpu-device-pool` build. When heartbeats stop, the lease's capacity returns.
- **Shared-pool** participants use runtime-owned memory. On Linux
  `gpu-device-pool` builds the control socket installs the CUDA IPC
  provisioner: it allocates and zeros a dedicated exportable region per
  participant, pool, and device, charges it once, and never exports the
  runtime's general pool. The elastic profile reserves one virtual range and
  maps separately owned segments behind it. Other builds reject `shared_pool`.
  `runtime_leased` mode hands out epoch- and generation-checked block handles,
  zeros blocks before assignment, and needs synchronized release;
  `participant_managed` exports the whole backing and lets the backend pick
  blocks, with Kapsl granting aggregate capacity.
- **Activation.** Registration only provisions bindings. Every worker then
  reports its epoch-bound binding, shard, profile, imported size, and cache
  views; Kapsl accepts them only for the registered profile and distinct
  ranks, and rejects reservations until every binding is attached. A managed
  child must register exactly the participant, model, profile, rank/device
  map, geometry digest, and bytes of its single-use pre-start grant, which
  registration adopts without a second charge; expired, replayed, or
  mismatched grants are rejected before allocation.
- **Resizing.** Growth maps workers before raising the block count. Shrinking
  retires a free tail before workers unmap it and before memory is released.
  Every acknowledgement is validated; a timeout fences readiness and keeps the
  ambiguous backing.
- **Detach and expiry.** Detach needs no live leases and synchronized
  completion. Blocks of an expired shared-pool lease are quarantined, because
  a timeout does not prove the other process stopped using them. If the
  listener exits unexpectedly, the runtime fails rather than run unmanaged.

Pool and managed-backend metrics are listed under
[GET /metrics](http-api.md#get-metrics).

### Observability

| Variable | Description |
|----------|-------------|
| `RUST_LOG` | Log filter (default `warn`), for example `warn,kapsl::access=info`. |
| `KAPSL_LOG_FORMAT` | `text` (default) or `json`. See [Logging](logging.md). |
| `KAPSL_LOG_SENSITIVE_IDS` | `1` logs full request IDs. Session IDs and OpenAI `user` values are never logged. |

## Example: production deployment

```bash
export KAPSL_API_TOKEN_ADMIN="$(openssl rand -hex 32)"
export KAPSL_API_TOKEN_READER="$(openssl rand -hex 32)"
export KAPSL_ALLOW_INSECURE_HTTP=1               # TLS terminated by a reverse proxy
export KAPSL_MODEL_CACHE_MAX_MIB=10240           # 10 GiB model cache
export KAPSL_MODEL_CACHE_RESERVED_FREE_MIB=2048  # keep 2 GiB free

kapsl run /opt/models/primary.aimod \
  --state-dir /var/lib/kapsl \
  --http-bind 0.0.0.0 \
  --metrics-port 9095
```

For local development, `kapsl run ./models/test.aimod` serves on the default
socket and loopback HTTP without authentication; the dashboard is at
`http://127.0.0.1:9095`.
