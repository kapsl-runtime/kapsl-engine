# Model Packaging

Models are served from `.aimod` archives: model weights, a manifest, and
optional metadata in one file. `kapsl run` loads `.aimod` packages and
`.kapsl-bundle` offline bundles, not raw weight files.

## Build a package

```bash
# A bare model file, or a model directory (with an optional metadata.json)
kapsl build ./model.onnx --output ./model.aimod
kapsl build ./models/gpt-llm
```

The output defaults to `<project_name>.aimod` in the build context. Useful
options: `--model <PATH>` (the file to package when the context holds several;
it must be inside the context), `--project-name`,
`--version`, `--format` (`onnx`, `gguf`, `safetensors`), `--model-type`
(`causal-lm`, `embedding`, `seq-classifier`, `seq2seq`, `opaque`), `--task`
(`generate`, `embed`, `classify`, `rerank`, `forward`), `--serving-backend`
(below), and `--metadata-json` (merged into the manifest metadata).
`--framework` is the deprecated combined tag. A running server builds packages
with `POST /api/engine/package` ([HTTP API](http-api.md#package-management)).

| Format | Extension | Notes |
|--------|-----------|-------|
| ONNX | `.onnx` | Widest backend support |
| GGUF | `.gguf` | LLMs and pooled tasks through llama.cpp |
| SafeTensors | `.safetensors` | Managed vLLM or SGLang on Linux CUDA, or a binary built with the `native` feature |

PyTorch (`.pt`, `.pth`), TensorFlow (`.pb`), and unknown model extensions are
rejected at build and load; Kapsl never treats them as ONNX. Export to a
supported format first.

## Registry

```bash
kapsl login                                   # browser; --device-code for SSH
kapsl push acme/gpt2:prod ./model.aimod
kapsl pull acme/gpt2:prod --destination-dir ./models
kapsl pull qwen3-4b                           # same as kapsl/qwen3-4b:latest
```

A target is `[<repo>/]<model>[:<label>]`; the repo defaults to the official
`kapsl` library and the label to `latest`. `--remote-url` overrides
`KAPSL_REMOTE_URL` (default `https://api.kapsl.net/v1`) and `--remote-token`
overrides `KAPSL_REMOTE_TOKEN` and the saved login. The same operations are
available as `POST /api/engine/push` and `/api/engine/pull`.

## Serving backend policy

`metadata.serving.backend` is a deployment-time policy: `auto`, `llama_cpp`,
`vllm`, or `sglang`. Without it Kapsl uses its built-in backend factory and
never moves a package to vLLM just because the host has CUDA. There is no
`onnx` value: ONNX Runtime is the only engine for ONNX packages, so the
policy never changes how they are served. ONNX packages
may instead pin a signed-pack backend ID at `metadata.serving.backend_pack`
(omitted or `auto` means capability-based selection; an unsupported pin is an
error and never falls back):

```yaml
metadata:
  serving:
    backend_pack: vendor.backend-1
```

`kapsl build --serving-backend` writes the policy without touching other
metadata:

```bash
# A GGUF package that must use llama.cpp
kapsl build ./model.gguf \
  --format gguf --model-type causal-lm --task generate \
  --serving-backend llama_cpp

# Portable policy: managed vLLM on a CUDA host with the certified pack,
# otherwise a native-enabled binary
kapsl build ./model.safetensors \
  --format safetensors --model-type causal-lm --task generate \
  --serving-backend auto
```

| Policy | Package and host | Selected target |
|--------|------------------|-----------------|
| omitted | any | Built-in backend factory |
| omitted or `auto` | ONNX | ONNX Runtime from the signed `onnx/*` pack. The package's preferred and fallback providers and `KAPSL_PROVIDER_POLICY` choose CPU, CUDA or TensorRT |
| `llama_cpp` | GGUF | llama.cpp; other formats are rejected |
| `vllm` | CUDA, explicit SafeTensors / causal-lm / generate | Managed vLLM; other contracts are rejected |
| `sglang` | CUDA, explicit SafeTensors / causal-lm / generate | Managed SGLang from the signed `sglang/cu130` pack (or `KAPSL_SGLANG_PYTHON`); other contracts are rejected. Never chosen by `auto` |
| `auto` | GGUF | llama.cpp |
| `auto` | CUDA, explicit SafeTensors / causal-lm / generate | Managed vLLM |
| `auto` | SafeTensors without a matching external target | Built-in native backend when compiled; otherwise rejected before ONNX Runtime |
| `auto` | anything else | Built-in backend factory |

A load can choose instead of the package, for example for a pulled package
that names no backend: `kapsl run`, `kapsl add-model`, `kapsl backend-plan`
and `kapsl backend ensure` take `--serving-backend`, and
`POST /api/models/start` takes `serving_backend`. The request replaces the
package's policy (a requested `auto` included) and is checked against the
same table; `metadata.serving.backend_pack` still applies. An idle reload or
a scaled-out replica keeps the request.

A value outside the table names a backend by the ID, or an alias, that its
signed pack declares. The pack's manifest is checked against the model's
format, model type and task and against the host, and the load is refused
with the reason when they do not fit. Settings for that pack are an object
under `metadata.serving.<backend id>`; `kapsl run --pack-setting
<key>=<value>`, the same flag on `kapsl add-model`, and `pack_settings` in
`POST /api/models/start` change them for one load:

```yaml
metadata:
  serving:
    backend: vendor.backend-1
    vendor.backend-1:
      threads: 4
```

Inspect the decision for this host, or for another host with `--cuda`:

```bash
kapsl backend-plan ./model.aimod
kapsl backend-plan ./model.aimod --cuda true
kapsl backend-plan ./model.aimod --serving-backend vllm --cuda true
```

The JSON output includes `policy`, `policy_source` (`package` or
`load_request`), `selected_backend`, `profile`, `installed`,
`download_required`, `download_bytes`, `memory_admission`, `execution_mode`,
`external_process`, `onnx_route`, `reason`, and `serving_reason`.
`external_process` is true for vLLM and SGLang because Kapsl supervises a
separate Python process; you never start or address it yourself. Run the
package with `kapsl run ./model.aimod`; Kapsl keeps its own HTTP and native
endpoints in front. Pinned versions and package settings are in
[Configuration](configuration.md#managed-vllm), offline bundles in
[Lazy Backend Packs](backend-packs.md#offline-bundles).

## Load a model at runtime

```bash
curl -X POST "http://127.0.0.1:9095/api/models/start?wait=true" \
  -H "Authorization: Bearer <admin-token>" \
  -H "Content-Type: application/json" \
  -d '{"model_path": "/path/to/model.aimod", "model_id": 1}'
```

`kapsl add-model -m /path/to/model.aimod` does the same from the command line.
Fields and responses are in [HTTP API](http-api.md#models). A loaded model
can be stopped (`POST /api/models/:id/stop`, it stays registered and can be
started again) or removed (`POST /api/models/:id/remove`, or
`kapsl remove-model <id>`).

## Auto-scaling policy

```bash
curl -X POST http://127.0.0.1:9095/api/models/0/scaling \
  -H "Authorization: Bearer <admin-token>" \
  -H "Content-Type: application/json" \
  -d '{"min_replicas": 1, "max_replicas": 4, "target_queue_depth": 5, "scale_down_threshold": 2, "cooldown_seconds": 300}'
```

| Field | Default | Description |
|-------|---------|-------------|
| `min_replicas` | `1` | Replicas always running |
| `max_replicas` | `4` | Upper replica limit |
| `target_queue_depth` | `5` | Scale up when the average queue depth exceeds this |
| `scale_down_threshold` | `2` | Scale down when the queue stays below this for the cooldown |
| `cooldown_seconds` | `300` | Minimum time before scaling down |

CPU models are also limited by the CPU thread budget
([CPU threads](configuration.md#cpu-threads)), and managed SGLang models run
one replica.

## Model cache

Unpacked weights go to a content-addressed cache, `.kapsl-model-cache/` next
to the `.aimod` by default. `KAPSL_MODEL_CACHE_DIR`, the size limits, and the
free-space reserve are in
[Configuration](configuration.md#storage-registry-and-extensions).
