# Configuration

The runtime is configured via CLI flags and environment variables. Environment variables take precedence over defaults; CLI flags take precedence over environment variables where both apply.

## CLI flags

```
kapsl run [OPTIONS] [MODEL_OR_BUNDLE]...

Options:
  --model <PATH>              Backward-compatible .aimod path (repeatable)
  --offline                   Disable backend network access
  --transport <TRANSPORT>     socket | tcp | shm | hybrid (default: socket)
  --socket-path <PATH>        Unix socket path (default: /tmp/kapsl.sock)
  --kv-control-socket <PATH>  Local socket for versioned external KV participants
  --kv-control-lease-ttl-ms <MILLISECONDS>
                              Maximum heartbeat lease TTL (default: 30000)
  --kv-shared-pool-profile <PROFILE>
                              Exact conformance-tested adapter profile (repeatable)
  --tcp-port <PORT>           IPC TCP port (default: 9096)
  --http-host <HOST>          HTTP bind host (default: 127.0.0.1)
  --http-port <PORT>          HTTP/API/UI port (default: 9095)
  --idle-unload-seconds <SECONDS>
                              Stop a model after this long without requests (default: off)
  --idle-unload-model <MODEL_ID=SECONDS>
                              Idle timeout for one model; 0 keeps it loaded (repeatable)
  --idle-reload               Reload an idle-unloaded model on its next request (default: off)
  --fail-fast                 Stop when any model given at startup fails to load (default: off)
  --reclaim-idle-floor-seconds <SECONDS>
                              Idle time before a model may be unloaded for one of equal weight (default: 300)
  --reclaim-on-pressure       Release memory when a GPU is nearly full or squeezed (default: off)
  --provider <BACKEND>        cpu | cuda | tensorrt | metal | rocm | directml
  --admin-token <TOKEN>       Set admin token at startup
  --log-level <LEVEL>         trace | debug | info | warn | error (default: info)
```

## Environment variables

### Authentication

| Variable | Description |
|----------|-------------|
| `KAPSL_API_TOKEN_READER` | Reader role token |
| `KAPSL_API_TOKEN_WRITER` | Writer role token |
| `KAPSL_API_TOKEN_ADMIN` | Admin role token |
| `KAPSL_AUTH_STORE_PATH` | Path to the auth store JSON (default: `~/.kapsl/auth-store.json`) |

### Network and security

| Variable | Description |
|----------|-------------|
| `KAPSL_ALLOW_INSECURE_HTTP` | Set to `1` to allow binding HTTP to non-loopback addresses |

### Model cache and storage

| Variable | Description |
|----------|-------------|
| `KAPSL_MODEL_CACHE_DIR` | Cache root directory (default: `.kapsl-model-cache/` next to `.aimod`) |
| `KAPSL_MODEL_CACHE_MAX_MIB` | Maximum cache size in MiB; LRU eviction enforced |
| `KAPSL_MODEL_CACHE_MAX_BYTES` | Maximum cache size in bytes |
| `KAPSL_MODEL_CACHE_RESERVED_FREE_MIB` | Minimum free disk to maintain after cache operations |
| `KAPSL_MODEL_CACHE_RESERVED_FREE_BYTES` | Same in bytes |
| `KAPSL_PACKAGE_TMP_DIR` | Temp directory for unpacking `.aimod` archives |

### Extensions and RAG

| Variable | Description |
|----------|-------------|
| `KAPSL_EXTENSIONS_ROOT` | Directory where extensions are installed |
| `KAPSL_EXT_CONFIG_ROOT` | Directory for extension configuration |
| `KAPSL_RAG_STORAGE_ROOT` | Vector store data directory |
| `KAPSL_EXTENSION_MARKETPLACE_URL` | Override the marketplace API endpoint |

### Remote registry

| Variable | Description |
|----------|-------------|
| `KAPSL_REMOTE_URL` | Default remote registry URL |
| `KAPSL_REMOTE_TOKEN` | Bearer token for remote push/pull |
| `KAPSL_REMOTE_TOKEN_STORE_PATH` | Path to the OAuth token store |

### Backend and inference

| Variable | Description |
|----------|-------------|
| `KAPSL_PROVIDER_POLICY` | `fastest` (auto-select fastest backend) or `manifest` (use manifest-specified backend) |
| `KAPSL_LLM_ISOLATE_PROCESS` | Set to `1` to run LLM backends in a subprocess for isolation |
| `KAPSL_DISABLE_INLINE_MEDIA_PREPROCESS` | Disable automatic image/video-to-tensor preprocessing |
| `KAPSL_ALLOW_CLIENT_FORCE_CPU` | Set to `1` to honour a client's `metadata.force_cpu`. Off by default: such requests skip GPU queueing, so the runtime ignores the flag unless the operator opts in. |
| `KAPSL_LATENCY_SLOTS_PER_CALLER` | Latency-critical requests one client with its own API key or role token may have in flight across all models (default `16`); past it, its requests are served as throughput. `0` means no limit. See [Authentication](authentication.md#choosing-the-latency-critical-queue). |
| `KAPSL_FAIL_FAST` | Set to `1` (or pass `--fail-fast`) to stop the runtime when any model given at startup fails to load. See [When a startup model does not load](#when-a-startup-model-does-not-load). |
| `KAPSL_BACKEND_CACHE_DIR` | Override the runtime-versioned lazy backend cache root |
| `KAPSL_BUNDLE_CACHE_DIR` | Override the verified offline-bundle extraction cache |
| `KAPSL_OFFLINE` | Set to `1` to forbid backend-index and artifact network access |
| `KAPSL_LAZY_BACKENDS` | Set to `0` to require lazy backends to be preinstalled |
| `KAPSL_LAZY_ONNX_PACKS` | Linux x86_64 switch for automatic signed ONNX-pack activation; disabling it does not select embedded ORT and causes ONNX loads to fail closed while the signed route is active |
| `KAPSL_GENERIC_NATIVE_PACKS` | Signed `adapter_abi: kapsl-backend-v1` ONNX route. Defaults to `1` on platforms with published signed ONNX packs (today `linux-x86_64`) and to `0` (embedded ORT) elsewhere, such as Windows and macOS. Accepts only explicit boolean values; an explicit value overrides the platform default |
| `KAPSL_LAZY_LLAMA_CPP_PACKS` | Linux x86_64 beta switch for signed `llama-cpp/cpu` and `llama-cpp/cuda12` native packs; the CPU profile defaults on when no eager GGUF backend is compiled, or when a CUDA build can use no CUDA device (for example `CUDA_VISIBLE_DEVICES=`) |
| `KAPSL_LLAMA_CPP_ALLOW_NATIVE_KV` | Set to `1` to permit only a signed CUDA pack whose `kv_mode` is `native`; the shared-pool pack does not use this rollback override |
| `KAPSL_BACKEND_INDEX_URL` | Override the signed backend index URL |
| `KAPSL_BACKEND_INDEX_PATH` | Use a local signed index and adjacent `.sig` file |
| `KAPSL_BACKEND_PUBLIC_KEYS` | Additional trusted raw Ed25519 public keys for development or controlled rotation |

### When a startup model does not load

`kapsl run a.aimod b.aimod c.aimod` loads every package before it serves. If
one of them fails to load, for example because it does not fit in GPU memory
beside the others, Kapsl logs the reason and serves the models that did load.

The failed model stays in `GET /api/models` with `"status": "inactive"` and the
reason in `load_error`. It keeps its model ID, so you can load it later with
`POST /api/models/start` (give the same `model_id` and the package path) once
there is room. That request can also free memory for it, as described in
[Releasing memory when it is short](#releasing-memory-when-it-is-short).

Kapsl still exits with the error when no model loads. Pass `--fail-fast` or
set `KAPSL_FAIL_FAST=1` to exit whenever any startup model fails, which is
what a deployment that must have every model should use.

### CPU threads

A model on the CPU runs in threads that its backend creates. Kapsl fixes one CPU thread budget at startup and uses it for two things: the thread count of each llama.cpp context, and the number of replicas the autoscaler may give a CPU model.

| Variable | Description |
|----------|-------------|
| `KAPSL_CPU_THREADS` | Total threads for CPU inference. Default: the physical cores the process may use (CPU affinity and a container CPU quota are respected). |
| `KAPSL_CPU_THREADS_PER_REPLICA` | Threads of one CPU replica. Default: `KAPSL_CPU_THREADS` divided by the number of models that start on the CPU, but not fewer than 4 (or all of them on a host with fewer). |
| `KAPSL_GGUF_THREADS` | Threads of each llama.cpp context. When a model starts on the CPU, or the host has no GPU, the runtime sets it to the per-replica share; a value you set is kept. Without it llama.cpp uses 4 threads whatever the core count. Keep it at or below the physical core count: more threads than cores can make llama.cpp many times slower. |
| `KAPSL_ORT_INTRA_OP_THREADS` | Intra-op threads of each ONNX Runtime session (flag: `--onnx-intra-op-threads`; per model: `--onnx-model-tuning <id>:intra_op_threads=N`). The runtime does not set it: a session keeps ONNX Runtime's default of one thread per physical core. |

The autoscaler adds a replica to a CPU model only while the threads of that model's replicas leave room for one more under `KAPSL_CPU_THREADS`. A llama.cpp replica counts the threads of its context; a replica of any other backend counts the per-replica share. So a single CPU model keeps one replica that runs on every core, and two CPU models on 16 cores get 8 threads each and may grow to two replicas each. A minimum replica count in a model's scaling policy is always met.

To run more, smaller replicas, lower the threads of one. On 16 cores, `KAPSL_GGUF_THREADS=4` allows four llama.cpp replicas of 4 threads. For an ONNX model, `KAPSL_CPU_THREADS_PER_REPLICA=4` allows four replicas; set `--onnx-intra-op-threads 4` with it if each session should also be limited to 4 threads. Extra replicas cost memory, and the autoscaler adds them only after sustained load, so one replica on all cores is the default.

The settings are read when a model loads and are fixed once the runtime is serving. `KAPSL_GGUF_THREADS` reaches every llama.cpp context in the process, including models on a GPU. On a host with a GPU where no model starts on the CPU the runtime does not set it, so set it yourself if you load a GGUF model on the CPU later.

The pool that runs `force_cpu` requests is separate; `RAYON_NUM_THREADS` sizes it.

### Idle model unloading

By default a model stays loaded until you stop or remove it. If Kapsl shares a
GPU with other work, such as a training job, you can have Kapsl stop models
that are not being used so the other work can use their memory:

```bash
kapsl run --idle-unload-seconds 900 ./models/assistant.aimod
```

| Flag | Variable | Description |
|------|----------|-------------|
| `--idle-unload-seconds <SECONDS>` | `KAPSL_IDLE_UNLOAD_SECONDS` | Idle timeout for every model; `0` turns it off |
| `--idle-unload-model <MODEL_ID>=<SECONDS>` (repeatable) | `KAPSL_MODEL_IDLE_UNLOAD_SECONDS` (comma-separated entries) | Idle timeout for one model; `0` keeps that model loaded |
| `--idle-reload` | `KAPSL_IDLE_RELOAD=1` | Load a model that was stopped for being idle again when the next request for it arrives |

A flag wins over its variable. All three are off unless you set them.

#### Which timeout applies to a model

Kapsl uses the first of these that is set for the model:

1. the `idle_unload_seconds` it was started with, through
   `POST /api/models/start` or `kapsl add-model --idle-unload-seconds`;
2. its `--idle-unload-model` or `KAPSL_MODEL_IDLE_UNLOAD_SECONDS` entry;
3. `--idle-unload-seconds`.

A model with none of these, or with `0`, stays loaded. A per-model value also
works on its own, without `--idle-unload-seconds`.

Models loaded at startup get IDs from 0 in command-line order (`--model` paths
before positional ones), and `kapsl list` shows every model's ID. This keeps
an embedding model loaded and stops the LLM after ten idle minutes:

```bash
kapsl run embed.aimod llm.aimod --idle-unload-model 0=0 --idle-unload-model 1=600
```

`GET /api/models` reports the timeout in effect for each model as
`idle_unload_seconds`.

#### What counts as idle

A model's idle timer starts when it finishes loading and starts again each
time an inference request ends. A request counts as running from the moment
Kapsl accepts it until its response is complete. A streaming response keeps
counting until the stream ends or the client disconnects. Requests on every
interface count: the native and OpenAI-compatible HTTP routes, gRPC, MCP, and
the socket, TCP, and shared-memory transports. Health checks, metrics, and
model listings do not count.

Kapsl checks every few seconds. When a model has had no running request for
its timeout, Kapsl stops it and all of its replicas, exactly as
`POST /api/models/{id}/stop` does. It does not stop a model while work is
queued on it, or while a start, stop, swap, or scale operation for that model
is running. A request that arrives just as the model is stopped is never cut
off partway through: it either finishes on the loaded model or finds the
model stopped.

#### A stopped model

A model stopped for being idle keeps its ID and package path and stays
listed. `kapsl list` shows its status as `idle`, and `GET /api/models` reports
it as inactive with `idle_unloaded: true`.

Without `--idle-reload` it answers inference requests with the same "not
loaded" error as a manually stopped model, and it is not loaded again
automatically. Start it with `POST /api/models/start`, passing the same
`model_id` and `model_path` to keep its ID, or with `kapsl add-model`, which
assigns a new ID.

#### Reloading on the next request

With `--idle-reload`, a model stopped for being idle is loaded again when a
request for it arrives on any interface. While it is stopped it stays listed
in `/v1/models` and addressable by name. `kapsl list` shows it as
`idle (reloads)`, and `GET /api/models` reports `reloads_on_request: true`.

The request waits for the load and is then served. Requests that arrive in
the meantime wait for the same load. If the client disconnects, the load
still finishes, so the next request is served straight away. Loading a large
model can take minutes, so give clients a timeout that covers a cold start.

The reload goes through the same memory admission as a normal start. If the
memory the model needs is not free, for example because a training job is
using the GPU, the request fails and the model stays stopped:

| Interface | Response |
|-----------|----------|
| OpenAI-compatible routes | HTTP 503 with `Retry-After: 10` and an error message that names the model and the memory that was denied |
| `/api/models/{id}/infer` and `/infer/stream` | HTTP 503 with `Retry-After: 10` and a body with `"reason": "idle_reload_memory_unavailable"` and `"retry_after_seconds": 10` |
| gRPC, MCP, socket, TCP, shared memory | An error carrying the same message |

After a failed reload Kapsl waits 10 seconds before it tries again; requests
in between get the same error immediately. A reload that fails for another
reason, such as a backend that does not start, returns HTTP 500 with the
cause.

Only models stopped by the idle unloader are reloaded. A model you stopped
yourself stays stopped. To keep an idle-unloaded model down, stop it with
`POST /api/models/{id}/stop` or remove it.

A reload takes memory back from whatever else is using the device. If
inference requests can arrive while a training job runs, the reload either
fails as described above or, if the memory happens to be free at that moment,
succeeds and holds memory the job may need later. Leave `--idle-reload` off
when training must never lose memory to inference.

#### Memory that is freed

Stopping a model frees its weights, KV cache, and backend workspaces. On a
CUDA device that uses Kapsl's device pool (see below), that memory goes back
to the pool first. Kapsl releases the pool's whole allocation to the GPU
driver once the last model using that device has stopped. While any other
model on the same GPU stays loaded, the freed memory stays reserved for Kapsl
and other processes cannot use it.

Each idle stop is logged at `info` level with an `[idle-unload]` prefix, and
each reload with `[idle-reload]`.

### Releasing memory when it is short

When a model cannot load because the memory it needs is in use, or a managed
vLLM model's KV cache cannot grow, Kapsl releases memory held by other models
instead of failing straight away. This applies to `POST /api/models/start`,
`kapsl add-model`, reloads on request, and KV growth. Kapsl releases memory in
levels, cheapest first:

| Level | What is released | Effect on the model |
|-------|------------------|---------------------|
| `kv` | The unused part of an idle managed vLLM replica's KV pool: as much as is needed, down to its smallest size at most. Needs live resizing (`kv_cache.mode: auto`). | Keeps serving; its pool grows again when requests return. |
| `unload` | The whole replica: extra replicas first, then the model itself. | Stopped, as by idle unloading. |

Levels that keep weights in host RAM, or keep the process while dropping its
weights, are planned but not available yet.

#### Which models give up memory

Each model has a priority weight, 1 unless set. Set it in the package
metadata as `scheduling.priority_weight`, or with
`KAPSL_MODEL_PRIORITY_WEIGHTS` as comma-separated `MODEL_ID=WEIGHT` entries
(`*` matches every model), for example
`KAPSL_MODEL_PRIORITY_WEIGHTS=0=10,*=1`.

For a model of weight W that needs memory:

- KV pools are trimmed on models of weight W or lower. A pool gives up only
  as much as is needed. When the need is KV growth, a pool of another model
  of weight W that itself grew in the last 30 seconds is left alone, so two
  busy models of one weight do not take the same memory from each other
  every few seconds.
- Idle models of a lower weight may be unloaded.
- Idle models of weight W may be unloaded once they have been idle for
  `--reclaim-idle-floor-seconds` (300 by default). Set it to `0` to allow only
  lower weights.
- Models of a higher weight are never touched.

A model counts as idle when no request is running or queued on it. Weight
is a strict order: every lower-weight option is used before a higher-weight
one. Among models of the same weight, Kapsl first unloads the one whose
reload would cost users least: the longest idle, the quickest to load, and
the most memory freed. Load times are measured on each load.

Kapsl first works out everything it would release. If all of it together
would not free enough, it releases nothing, and the load fails as it did
before. A model with a load, stop, swap, or scale operation running is
skipped.

A model unloaded this way is marked like an idle-unloaded model: `kapsl list`
shows it as `idle`, and with `--idle-reload` the next request for it loads it
again. Each release is logged at `warn` level with a `[memory-reclaim]`
prefix.

#### Under memory pressure

With `--reclaim-on-pressure` (or `KAPSL_RECLAIM_ON_PRESSURE=1`), Kapsl also
checks every 5 seconds whether a GPU is above 92% of its budget, or a process
outside Kapsl, such as a training job, is squeezing it. If so, it trims idle
KV pools, then unloads idle models, lowest weight first and regardless of
`--reclaim-idle-floor-seconds`, until use is back at 85%. It then waits 30
seconds before releasing again. Unlike a load, pressure releases what it can
even when that is not enough.

Kapsl sees processes outside it only with `KAPSL_COTENANCY_GUARD=1` (see
FULL_DOCUMENTATION.md); without it, only Kapsl's own use above 92% starts a
release, and Kapsl logs this at startup. With the guard on, a process outside
Kapsl lowers the budget by the GPU memory it holds, so Kapsl releases until
its use is back at 85% of what is left. Kapsl's own backend processes, such as
managed vLLM servers and their workers, are not counted as outside processes.

On a GPU that uses Kapsl's device pool, an unloaded model's memory goes back
to the pool, and to the GPU driver only once every model using that GPU has
stopped (see "Memory that is freed" above). Until then the freed memory
helps Kapsl's own models but not other processes.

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

`idle_seconds` is `null` while a request is running. `reload_seconds` is the
model's last measured load time, or a typical one on this host when it has
not been measured. `releasable_bytes` is what each level would free now.

| Flag | Variable | Description |
|------|----------|-------------|
| `--reclaim-idle-floor-seconds <SECONDS>` | `KAPSL_RECLAIM_IDLE_FLOOR_SECONDS` | Idle time after which a model may be unloaded for one of the same weight; default 300, `0` allows only lower weights |
| `--reclaim-on-pressure` | `KAPSL_RECLAIM_ON_PRESSURE=1` | Release memory when a GPU is above 92%, or squeezed by another process (needs `KAPSL_COTENANCY_GUARD=1`); default off |

### GPU memory and shared KV

The stable CUDA application profile enables `gguf-cuda-shared-kv` and defaults
the physical device pool to automatic sizing. Before any backend or ORT session
is constructed, Kapsl plans the startup models and chooses, per used CUDA
device:

```text
declared       = min(physical VRAM, configured process/device cap)
safe budget    = min(declared, live free VRAM) - max(10% of declared, 512 MiB)
pool capacity  = align_down(safe budget - known external weights - unpooled reserve, 2 MiB)
```

The result must also be at least the planned pooled ONNX weight footprint,
including configured session concurrency; otherwise preflight fails before an
ORT session is created. Remaining pooled capacity is available to ORT
workspaces and paged KV.

The default unpooled reserve is 20% of the safe budget with a 1 GiB floor and
one-third cap. It protects room for backend scratch, native-KV compatibility
fallback, and later model additions. The automatic pool minimum is 256 MiB.
The backing allocation cannot grow or shrink while models use it; later
model starts still pass admission only while the retained headroom is
available. Once the last model using a device's pool has stopped, Kapsl
releases the allocation and creates a new one for the next pooled model.
When the process starts without models, implicit automatic pool creation
remains deferred until the first pooled model targets that device.

A model is pooled when its route allocates from the runtime pool: GGUF on the
compiled shared-KV backend or the signed `llama-cpp/cuda12` pack (KV), native
safetensors models, ONNX with `KAPSL_ONNX_CUDA_POOL=1`, and ONNX on a signed
`onnx/cuda12` or `onnx/tensorrt10` pack, whose governed device allocator
requires the pool. Its planned weights and session workspaces then count
toward the pooled minimum. ONNX on embedded ORT without the opt-in keeps its
own arena and does not create a pool.

| Variable | Description |
|----------|-------------|
| `KAPSL_GPU_DEVICE_POOL_MODE[_N]` | `auto`, `fixed`, or `off`. Per-device values win. Omitted means automatic in the stable shared-KV CUDA profile, fixed when bytes are supplied, and off in other profiles. |
| `KAPSL_GPU_DEVICE_POOL_BYTES[_N]` | Exact positive fixed backing size; supports byte, `k`, `m`, and `g` suffixes. Never silently resized. |
| `KAPSL_GPU_DEVICE_POOL_UNPOOLED_RESERVE_BYTES[_N]` | Automatic-mode reserve for scratch/fallback/later models. Uses the same suffixes, permits zero, and is never silently reduced. |
| `CUDA_DEVICE_MEMORY_LIMIT[_N]` | Strict process/device VRAM ceiling used by automatic sizing; malformed selected values fail startup. |
| `KAPSL_GPU_MEMORY_LIMIT_MB` | Process VRAM ceiling in MiB when no CUDA-specific ceiling is set. |
| `KAPSL_PROVIDER_MEMORY_LIMITS` | Hard limits for non-CPU/non-CUDA provider domains as `provider[:device]=size` entries, e.g. `metal=8g,directml:0=6g`. Exact-device entries override provider-wide values. |
| `KAPSL_GGUF_DISABLE_SHARED_KV` | Set to `1` to force llama.cpp native KV for GGUF diagnosis or rollback. |
| `KAPSL_VLLM_PYTHON` | Development override pointing at the exact certified managed-vLLM Python executable. Packaged installs discover the verified lazy cache and legacy beside-binary bundle automatically. |
| `KAPSL_VLLM_BUNDLE` | Development/package-layout override pointing at a bundle root containing `bin/python`. |
| `KAPSL_VLLM_MEMORY_MODE` | Managed-vLLM KV policy override. Omitted, `exact`, or `auto` preserves the package's exact policy; `legacy-fraction` (also `legacy`/`legacy_fraction`) is the explicit compatibility rollback. Exact cannot override an explicitly authored legacy policy. |
| `KAPSL_VLLM_PROCESS_OVERHEAD_BYTES` | GPU memory charged for each managed-vLLM process on each of its devices, on top of weights, KV cache, workspace and CUDA graphs. It covers the CUDA context and what the process keeps outside those. Default `768m`; accepts a byte count or a `k`/`m`/`g` suffix, and `0` removes the charge. Raise it if a model is admitted and then fails with `exceeded its safe memory budget after backend load`. |
| `KAPSL_VLLM_BRIDGE_MODE` | Managed OpenAI bridge mode. Omitted or `wire` uses the typed byte relay; `async-translated`, `translated`, or `legacy` retains response translation for rollback. |
| `KAPSL_SGLANG_PYTHON` | Override pointing at the Python executable of an operator-provided managed-SGLang environment (SGLang `0.5.23` with `kapsl-sglang-adapter` `0.3.0`). When set, Kapsl validates and uses it instead of the signed `sglang/cu130` pack and never installs that pack. Packaged installs discover the verified lazy cache automatically. |
| `KAPSL_SGLANG_BUNDLE` | Package-layout override pointing at an unpacked managed-SGLang backend root containing `bin/python`. |
| `KAPSL_GPU_DEVICE_POOL_DISABLED` | Internal process override. It has highest precedence and keeps admission accounting active without a physical pool. |
| `KAPSL_ISOLATED_WORKER_GPU_POOL` | `true` attests that each isolated worker owns an exclusive GPU/MIG boundary. |

Implicit automatic allocation failure logs a sizing breakdown and continues
without a runtime-owned pool. Explicit `auto` and every `fixed` configuration
fail fast. Isolated workers disable inherited pooling unless an exclusive
GPU/MIG attestation or explicit process memory boundary is present. Pool mode,
bytes, and reserve settings alone never qualify as that boundary. An isolated
model targeting a device also suppresses a new implicit parent pool there, so
the parent cannot reserve most VRAM before the child loads; explicit operator
pool modes retain their stated behavior.
Mode and byte settings are one configuration contract: a global byte override
still conflicts with a per-device `auto` or `off` mode instead of being
silently ignored.

Every live backend is resampled on the two-second runtime monitor cadence.
Changes to backend-owned host, CUDA, Metal/CoreML, DirectML, ROCm, or custom
provider allocations atomically resize the owning memory lease. If physical
usage has already crossed a hard limit, Kapsl retains the over-limit observed
value in the authority snapshot, closes further admission, and enters the
normal pressure policy rather than reverting to a stale reservation.

### Serving backend policy

The package field `metadata.serving.backend` selects a deployment target, not
a CUDA execution provider. Use `kapsl backend-plan <MODEL>` to resolve it for
the current host. GGUF selects llama.cpp; an explicitly policy-tagged
SafeTensors causal-LM generation package may select managed vLLM on CUDA; all
other `auto` cases retain the built-in backend factory. A built-in SafeTensors
decision requires a binary compiled with the `native` feature; otherwise the
load is rejected before ONNX Runtime is constructed. Packages without the
field retain their legacy selection, subject to the same backend-availability
check.

For a vLLM package, the normal command is:

```bash
kapsl run ./qwen.aimod
```

Kapsl creates a private KV control socket, installs the certified shared-pool
profile, starts vLLM on an ephemeral loopback port, waits for readiness, routes
the existing Kapsl and OpenAI-compatible APIs to it, supervises bounded
restarts, and stops the complete vLLM process group when the model is unloaded
or Kapsl exits. The vLLM endpoint is an implementation detail and is not
exposed as a second public server.

This path requires a Linux `gpu-device-pool` build. On the first eligible run,
Kapsl performs preliminary GPU admission and then installs the certified
managed-vLLM pack from the signed backend index if it is not cached. The CUDA
installer no longer downloads this multi-gigabyte pack by default; pass
`--prefetch-backends vllm` to retain eager installation. Kapsl validates the
complete binary tuple before starting vLLM:
Python `3.12.3`, PyTorch `2.13.0+cu130`, torchvision `0.28.0+cu130`, torchaudio
`2.11.0+cu130`, CUDA runtime `13.0`, vLLM
`0.26.1rc1.dev1130+g2ec6f0d71`, and `kapsl-vllm-connector` `0.7.3` with KV ABI
`1.5`. Fixed pools use profile
`vllm-v1-packed-cuda-ipc/flash-attn`; live-resizable pools use
`vllm-v1-packed-cuda-vmm/flash-attn-blnhc`. A missing or different bundle fails
closed; Kapsl never falls back to ONNX Runtime, native SafeTensors, or another
attention implementation. Source/development builds can point to the same
certified environment with `KAPSL_VLLM_PYTHON=/path/to/venv/bin/python`.
See [Lazy Backend Packs](./backend-packs.md) for cache, offline, and trust
configuration.

Optional package-level settings live under `metadata.serving.vllm`:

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
        live_resize:
          maximum_concurrency: 32
          grow_utilization_percent: 80
          shrink_utilization_percent: 25
          shrink_idle_seconds: 60
      startup_timeout_seconds: 600
      enforce_eager: false
```

The defaults are a 1,024-token context, exact `auto` sizing, 20% bounded KV
headroom, the resolved per-replica batch/concurrency target, compiled
execution, and a 600-second startup timeout (300 seconds with
`enforce_eager: true`). The certified planner loads the pinned vLLM configuration,
derives the packed cache geometry without allocating the final KV cache, and
asks `MemoryAuthority` for an exact single-use grant before the serving child
starts. If the full target does not fit, Kapsl first sheds optional headroom and
then reduces concurrency to the largest whole-sequence capacity that fits;
`strict: true` rejects that reduction. `min_bytes` and `max_bytes` are optional
exact limits, and `mode: fixed` accepts one exact `bytes` value. Every exact
grant must remain block-aligned and large enough for one full maximum-length
sequence on every tensor-parallel rank.

The pinned vLLM build still evaluates `gpu_memory_utilization` as a
whole-device free-memory startup guard even when `kv_cache_memory_bytes`
supplies the exact cache size. Exact Kapsl launches pass a certified positive
`0.000000001` compatibility sentinel solely to neutralize that unrelated
upstream guard for co-resident replicas. The sentinel is not a KV sizing input:
the authority grant and `--kv-cache-memory-bytes` remain the physical cache
decision, and normal CUDA allocation failure still fails the child closed.

`live_resize` is optional and valid only with `mode: auto`. It reserves a
certified BLNHC virtual address range sized for `maximum_concurrency`, while
initially mapping only the exact admitted physical prefix. At or above the grow
threshold Kapsl admits and maps aligned, zeroed CUDA VMM segments before
publishing new native vLLM blocks. It grows the same way as soon as a
request's reservation does not fit the mapped pool, without waiting for the
threshold or the next supervision tick; that request stays in vLLM's waiting
queue until the new blocks are active. Below the shrink threshold for the idle
interval, vLLM first retires the physical tail and workers then unmap it
before Kapsl lowers the authority charge. vLLM places request blocks itself
and cycles through the whole pool, so a running sequence can own blocks in the
tail. Connector `0.7.3` drains the tail instead of waiting for all of it to be
free (`kapsl_vllm_connector.LIVE_RESIZE_DRAINS_TAIL`): free tail blocks leave
vLLM's free queue at once, and each block a running request holds leaves as
that request frees it. With such a connector Kapsl admits a shrink while
requests run, as long as the blocks they hold fit in the smaller pool, and
hands out nothing from the tail while the shrink is pending. A drain that has
not finished within 120 seconds is cancelled and the tail goes back into use;
so is a drain during which a request is turned away for lack of space. With an
older connector Kapsl admits a shrink only at a moment when the replica holds
no sequence lease, and retries every supervisor tick until it finds one, so a
replica under continuous load keeps its capacity. The stable tensor address,
one-sequence physical minimum, native block-table ownership, and per-rank
geometry do not change.

A live-resizable replica runs with vLLM's default scheduling. On the pinned
build that is async scheduling: vLLM schedules the next model batch while the
previous one is still running, so two batches are in flight. A physical tail
may be unmapped only when no batch scheduled earlier can still write it. The
connector therefore takes the tail out of vLLM's free blocks first, and
acknowledges the retirement to Kapsl only after every worker has reported
running every batch scheduled up to that point. Kapsl leaves async scheduling
on only if the installed connector declares that it does this
(`kapsl_vllm_connector.LIVE_RESIZE_ASYNC_SCHEDULING`, connector `0.7.2`). For
a connector that does not, Kapsl starts vLLM with `--no-async-scheduling`,
which keeps one batch in flight and on an RTX 3090 costs about 30% of output
throughput. The planner resolves cache geometry for the same scheduling mode
as the launch. Fixed pools always run with vLLM's default scheduling.

A growth adds room for one more request of `max_model_len` tokens, or a
quarter of the pool when that is more. A reservation that needs more than that
gets what it needs. If the GPU has no room for that step, Kapsl grows by only
what the waiting reservation needs, and if that does not fit either, asks for
that much from other models (see "Releasing memory when it is short"). Growth
at the grow threshold, with no reservation waiting, never takes memory from
another model.

A shrink takes the pool to what its running requests hold plus room: enough
that use sits halfway between the two thresholds, and at least one more
request of `max_model_len` tokens. A pool with no running request shrinks to
its smallest size. Memory is mapped one segment per growth and released in
whole segments, so a shrink ends at the end of a segment at or below that
size. The segment mapped at startup covers the whole initial grant above the
smallest size and is released in one piece, once what the running requests
hold fits in the smallest size.

The defaults are 80% grow utilization, 25% shrink utilization, and 60 seconds
of low utilization before shrink. `maximum_concurrency` is required and cannot
be below the initial target. Set `live_resize.enabled: false` alone to retain a
fixed exact pool. An incomplete acknowledgement, a timeout other than a
cancelled drain, a CUDA release failure, or an ambiguous detach fences the
replica and retains or quarantines the affected charge; it is never reassigned
speculatively. A shrink admitted without draining that still finds a
referenced tail block waits for it until the 30-second acknowledgement
deadline.

`enforce_eager` defaults to `false`: vLLM runs with its own compiled defaults,
`torch.compile` and CUDA graphs. On an RTX 3090 the pinned build decoded a 1.5B
model about three times faster at one concurrent request and about twice as
fast at sixteen than with eager execution, under Kapsl as well as on its own;
the gap narrows as models grow. Set `enforce_eager: true` to launch vLLM with
`--enforce-eager` instead, which starts faster and holds no CUDA graph memory.

The compiled path costs more at startup: `torch.compile` and graph capture
took about 25 seconds per 1.5B model with a cold compile cache, which is why
the default startup timeout is longer. vLLM also keeps a CUDA graph pool for
the life of the process. Admission charges it on every device before the
child starts, as 24 MiB per decoder layer (`num_hidden_layers` in
`config.json`, or in its `text_config`) with a 512 MiB floor, or 2 GiB when
the config does not say. The pinned build used 0.40 GiB for a 24-layer model
and 0.48 GiB for 28-layer models. The charge shows up as the `model-session`
class of `kapsl_memory_authority_bytes`. After startup Kapsl logs the figure
vLLM reported next to the charge at info level (for example
`RUST_LOG=warn,kapsl_engine_core::runtime::managed=info`), and warns at the default level
when vLLM used more.

The deprecated top-level `gpu_memory_utilization` field and
`kv_cache.mode: legacy_fraction` remain available only as explicit compatibility
paths and conflict with an exact `kv_cache` object. Kapsl never reinterprets an
exact byte grant as a fraction. `KAPSL_VLLM_MEMORY_MODE=legacy-fraction` forces a
fresh legacy generation for rollback; `exact` cannot silently reinterpret an
explicitly authored legacy package. Tensor-parallel replicas receive an exact
per-rank device grant. Use `CUDA_VISIBLE_DEVICES` to select or isolate the
physical GPUs visible to Kapsl.

The default protocol-native OpenAI path runs after
authentication, model resolution, pressure admission, priority selection, and
session scoping. The route normalizes the model alias once, forwards the JSON
body to the private managed process, and relays vLLM's status, allowlisted
headers, JSON body, or SSE bytes without reconstructing completion events.
Client authorization is never forwarded. Set
`KAPSL_VLLM_BRIDGE_MODE=async-translated` (or `legacy`) only to roll a replica
back to the translated compatibility path.

### Managed SGLang

A SafeTensors causal-LM generation package built with
`--serving-backend sglang` is served by SGLang. `auto` never selects SGLang.
Kapsl launches it the way it launches vLLM: a supervised child on a loopback
port, reached through the same Kapsl and OpenAI-compatible APIs, restarted
within bounds, and stopped as a process group when the model is unloaded.

By default SGLang joins as an **opaque** KV participant. It keeps its own KV
pool and allocates all of it at startup, so the accounting differs from
managed vLLM (`live_resize` below selects an elastic pool Kapsl owns instead):

- Kapsl bounds the pool with `--max-total-tokens` and admits the server's
  whole static footprint at model load: SafeTensors weights, a workspace
  estimate, and the pool. The pool is sized from `config.json` (two 16-bit
  vectors per layer and KV head, per token).
- Each request then takes a capacity lease through the KV control socket
  before SGLang gives it KV memory. A lease is charged against the device
  budget on top of the admitted pool, so the device needs headroom beyond the
  static footprint for requests to be admitted. A request Kapsl cannot admit
  yet stays queued inside SGLang.
- The replica becomes routable when SGLang answers `/health` and its
  participant has registered a pool no larger than the one admitted. A larger
  pool keeps it unroutable.

Kapsl installs the certified managed-SGLang pack, `sglang/cu130`, from the
signed backend index on first use if it is not cached, and the backend manager
re-validates a cached pack on every start, as for managed vLLM. The pack
carries Python `3.12.3`, PyTorch `2.14.1`, torchvision `0.29.2`, torchaudio
`2.11.0` (CUDA `13.0` wheels), SGLang `0.5.23`, and `kapsl-sglang-adapter`
`0.3.0`, whose opaque tier speaks KV ABI `1.5` and whose shared-pool tier
speaks `1.6`. Before starting SGLang, Kapsl checks the SGLang and adapter
versions, both KV ABIs, the shared-pool profile, and the configuration
variable; any other version fails at startup. `kapsl backend ensure` and `kapsl bundle`
prepare the pack ahead of time, and with `--offline` or
`KAPSL_LAZY_BACKENDS=0` it must already be installed. To use an environment
of your own instead, set `KAPSL_SGLANG_PYTHON` to its Python executable; Kapsl
then never installs the pack. Kapsl starts the adapter's launcher from it (`python -m
kapsl_sglang_adapter.launch`, the module behind `kapsl-sglang-serve`), which
refuses to start SGLang unless the adapter will govern it. The participant's
identity reaches the adapter as one JSON document in
`KAPSL_KV_PARTICIPANT_CONFIG`. The path requires a Linux `gpu-device-pool`
build, one CUDA device, and one scheduler rank. Each SGLang model runs exactly
one replica: the autoscaler never adds a second one, whatever the scaling
policy says, and logs a warning once when a policy asks for more.

Optional package-level settings live under `metadata.serving.sglang`; an
unknown key is an error:

```yaml
metadata:
  serving:
    backend: sglang
    sglang:
      max_total_tokens: 16384       # KV pool size in tokens
      context_length: 8192          # passed as --context-length
      kv_pool_bytes: 268435456      # admit this instead of the estimate
      startup_timeout_seconds: 300  # 30 to 1800
      live_resize: false            # true, or an object (below)
```

`max_total_tokens` defaults to 4096 tokens for each unit of `--batch-size`.
Set `kv_pool_bytes` when the model's KV geometry cannot be read from
`config.json`. Kapsl sets `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=false` for
the child: SGLang's default health probe generates a token, which needs a lease
like any request, so an exhausted device budget would otherwise look like a
dead server.

#### Elastic SGLang KV pool

`live_resize` runs the adapter's shared-pool tier: Kapsl owns SGLang's KV
memory as a CUDA VMM pool and resizes it while the server runs, as it does for
managed vLLM with `kv_cache.live_resize`.

```yaml
metadata:
  serving:
    backend: sglang
    sglang:
      context_length: 8191          # longest request; sets the smallest pool
      max_total_tokens: 65535       # the most the pool may grow to
      live_resize:
        grow_utilization_percent: 80    # default 80
        shrink_utilization_percent: 25  # default 25
        shrink_idle_seconds: 60         # default 60, at most 3600
```

`live_resize: true` uses the defaults. In this mode:

- Model load admits only the weights and workspace. Before each start, Kapsl
  reserves a provisioning grant for the smallest pool, one full context plus
  SGLang's padding token, and provisions it when the adapter registers. The
  pool has one stripe per K or V buffer, so twice the layer count; models with
  more than 126 layers are refused.
- Both ends of the pool are rounded up so that every stripe covers whole CUDA
  VMM granules. SGLang is started with `--max-total-tokens` one below the
  rounded maximum, `--context-length`, and `--max-running-requests` set to the
  package's batch size, because SGLang would otherwise size its request table
  from the smallest pool.
- `context_length` defaults to `max_position_embeddings` from `config.json`.
  Set it lower when that context is larger than the pool should ever shrink
  to: SGLang fixes its longest request at startup, so the pool never shrinks
  below one full context.
- The supervisor sizes the pool with the same rules as managed vLLM, counting
  one token as one block: it grows when a request is turned away for lack of
  KV capacity or leased utilization reaches `grow_utilization_percent`, by one
  full context or a quarter of the pool, or by the shortfall when that is
  more. As for vLLM, if the GPU has no room, Kapsl grows by only what the
  waiting request needs, and if that does not fit either, asks for that much
  from other models (see "Releasing memory when it is short").
- It shrinks after utilization has stayed at or below
  `shrink_utilization_percent` for `shrink_idle_seconds`, and only while the
  server holds no lease: SGLang places tokens anywhere in the pool and cannot
  drain its tail while requests run. An idle pool therefore shrinks straight
  to its smallest size. The same rule applies when another model needs the
  memory: Kapsl trims the pool, by the weights in "Which models give up
  memory", only while the server holds no lease.
- `kv_pool_bytes` sizes the opaque pool only and is refused with
  `live_resize`.

The elastic tier needs SGLang's multi-head attention pool with page size 1 and
16-bit KV, which the adapter checks at startup. It has not yet been verified
on a GPU end to end.

### External KV participants

`--kv-control-socket <PATH>` enables the versioned local control plane used by
independently managed out-of-process KV participants. Managed vLLM configures
this listener automatically; users do not need this flag for
`kapsl run --model`. When supplied explicitly, the path must be absolute, its
parent directory must already exist, and it must differ from the inference
`--socket`. On Unix, the runtime creates it with mode `0600` and refuses to
replace a non-socket path or an active listener.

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

The profile flag is required only for `shared_pool` and is repeatable. Its four
comma-separated fields are the exact adapter ID, adapter version, backend
version, and compatibility profile emitted by a conformance-tested adapter.
Do not add a tuple merely to make registration pass: it is the deployment
allowlist for builds whose backend-native attention write/read probes passed.
The participant declares this tuple in registration, so a mismatch is rejected
before the provisioner allocates or exports a device region.
An empty allowlist still permits opaque `kv_connected` participants but rejects
every external `shared_pool` registration.

The vLLM tuple must come from the opt-in **vLLM Shared-Pool Conformance** GPU
workflow. That job uses an exact vLLM wheel and the connector built from the
`kapsl-integrations` commit in `.github/vllm-integration.lock`, invokes the
production CUDA IPC allocator seam on every requested rank, and tests native
FlashAttention writes, causal reads, guards, reuse, exhaustion, and synchronized
detach. It uploads a JSON report on every run but creates the plain-text
allowlist value only after every gate passes. Its temporary runtime necessarily
uses the candidate tuple as a local provisional allowlist; this permits the
test allocation and is not itself evidence of conformance.

Opaque `kv_connected` registrations use backend-owned KV. Every advertised
cache pool must name a bounded physical host, CUDA, or provider domain.
Reservations enter the same `MemoryAuthority` as built-in engines; admission
is rejected before backend allocation when the domain budget is unavailable or
exhausted. CUDA domains require a build with the CUDA memory authority
(`gpu-device-pool`) enabled.

ABI 1.5 retains two provisioned, runtime-owned `shared_pool` allocation modes.
`runtime_leased` publishes epoch/generation-checked block handles, zeros blocks
before assignment, requires synchronized release, and quarantines an unfenced
expiry. `participant_managed` exports the whole isolated backing while leaving
block-index selection to the backend; Kapsl still grants aggregate request
capacity, but those leases contain no physical block handles.

The fail-closed activation lifecycle first introduced in ABI 1.3 remains
mandatory. Registration only provisions
the isolated bindings. Every backend worker must then report its exact
epoch-bound binding, shard, adapter profile, imported byte size, and bounded
cache-layer views. The runtime accepts those attachments only when their exact
profile is allowlisted and all bindings have distinct expected ranks. An
explicit activation succeeds only after every receipt binding is attached;
request reservations are rejected before that point. Detach requires no live
leases plus backend-synchronized completion, and the backing is released only
after the coordinator lock is dropped.

ABI 1.4 adds the single-use, generation-bound provisioning grant. The serving
child must register the exact participant/model/profile, rank/device map,
geometry digest, and bytes selected during the pre-start authority transaction.
Registration atomically adopts that precharged lease; it never releases and
re-admits or creates a second charge. Expired, replayed, or mismatched grants
are rejected before physical allocation.

ABI 1.5 adds synchronized live-pool resize operations and CUDA VMM segment
descriptors. Growth maps workers before increasing the scheduler block count.
Shrink retires a native free tail before workers unmap it and before physical
segments or authority bytes are released. Actor, shard, generation, stage,
block count, VMM alignment, and transferred file descriptors are validated at
every acknowledgement. A timeout advances the readiness fence and retains the
ambiguous backing.

On Linux builds with `gpu-device-pool`, enabling the control socket
automatically installs the CUDA IPC provisioner. It synchronously allocates and
zeros a dedicated exportable region for each participant/pool/device, charges
that physical region once through `MemoryAuthority`, and never exports the
runtime's general CUDA allocator slab. The elastic allowlisted profile instead
reserves one stable CUDA virtual range and maps individually owned physical
segments behind it. Other builds retain opaque support and reject external
`shared_pool` registration rather than accepting an unprovisioned data plane.

Participants heartbeat active leases. A requested TTL may be shorter than the
runtime maximum but never longer. When heartbeats stop, an opaque lease returns
its capacity to the authority. Blocks from an expired shared-pool lease are
quarantined because timeout alone does not prove that another process has
stopped using the mapping. The listener is supervised: if it exits unexpectedly
while configured, the runtime fails rather than silently continuing in
unmanaged mode.

`/metrics` samples the live allocator at scrape time. Pool-wide series are
`kapsl_gpu_device_pool_allocated_bytes`, `_live_allocations`, `_free_bytes`,
`_free_ranges`, `_largest_free_range_bytes`, and `_fragmentation_ratio`, each
labelled by `device`. Per-owner usage, guaranteed/max quota, admission state,
and immediately allocatable bytes use the same prefix plus an `owner` label
(`onnx`, `gguf_kv:<model-id>`, or `native_kv:<model-id>`). Unloaded owner rows
are removed on the next scrape. `kapsl_device_memory_pooled_bytes` remains the
fixed backing capacity, not current usage.

Managed-vLLM series separately expose requested, granted, minimum, physical,
logical, active, idle, and quarantined capacity; provisional reservation
state/age; effective concurrency; planning reductions/rejections; and restart
generation. Bridge histograms and counters distinguish scheduler queue,
upstream dispatch/headers/first byte, relayed bytes/chunks, active streams,
connections, cancellations, upstream errors, and wire versus compatibility
mode. Device-wide NVML usage remains separate: an idle mapped block is reusable
by its participant but is not device-free.

### Observability

| Variable | Description |
|----------|-------------|
| `KAPSL_LOG_SENSITIVE_IDS` | Set to `1` to include full request IDs in logs (off by default for privacy). Session IDs and OpenAI `user` values are never logged |
| `RUST_LOG` | Shared runtime and dependency log filter (default `warn`); e.g. `warn,kapsl::access=info` |
| `KAPSL_LOG_FORMAT` | Shared stderr format: `text` (default) or `json`; see [Logging](logging.md) |

## Example: production deployment

```bash
export KAPSL_API_TOKEN_ADMIN="$(openssl rand -hex 32)"
export KAPSL_API_TOKEN_WRITER="$(openssl rand -hex 32)"
export KAPSL_API_TOKEN_READER="$(openssl rand -hex 32)"
export KAPSL_ALLOW_INSECURE_HTTP=1          # TLS handled upstream by nginx
export KAPSL_MODEL_CACHE_MAX_MIB=10240      # 10 GiB cache
export KAPSL_MODEL_CACHE_RESERVED_FREE_MIB=2048  # Keep 2 GiB free
export KAPSL_EXTENSIONS_ROOT=/var/lib/kapsl/extensions
export KAPSL_RAG_STORAGE_ROOT=/var/lib/kapsl/rag

kapsl \
  --model /opt/models/primary.aimod \
  --http-host 0.0.0.0 \
  --http-port 9095
```

## Example: local development

```bash
# No auth, default socket, loopback HTTP
kapsl --model ./models/test.aimod
```

The dashboard is accessible at `http://127.0.0.1:9095` without a token.
