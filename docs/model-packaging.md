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
(below), `--placement` (`native`, `process` or `container`, stored as
`metadata.serving.placement`, see
[Where a backend runs](configuration.md#where-a-backend-runs)), and
`--metadata-json` (merged into the manifest metadata). `--framework` is the
deprecated combined tag. At a terminal, `kapsl build` asks for what these
options and the context's `metadata.json` leave open, offering only the
backends with a pack that serves the model and the placements that backend
runs in; `--yes` asks nothing
([CLI user guide](kapsl-cli-user-guide.md#build-packages-kapsl-build)).
A running server builds packages with `POST /api/engine/package`
([HTTP API](http-api.md#package-management)).

A GGUF model built without `--model-type` and `--task` is packaged for text
generation. For a GGUF embedding, rerank or classification model, name the
task, for example `--task embed`.

| Format | Extension | Notes |
|--------|-----------|-------|
| ONNX | `.onnx` | Widest backend support |
| GGUF | `.gguf` | LLMs and pooled tasks through llama.cpp |
| SafeTensors | `.safetensors` | A backend pack that serves it: vLLM or SGLang on Linux CUDA for generation, the Transformers pack on Linux x86_64 for embedding, classification and rerank models |

PyTorch (`.pt`, `.pth`), TensorFlow (`.pb`), and unknown model extensions are
rejected at build and load; Kapsl never treats them as ONNX. Export to a
supported format first.

## Package contents

An `.aimod` file is a `tar.gz` archive that holds the model file, the other
files of the build directory, and the manifest, `metadata.json`. `kapsl build`
writes the manifest. To set more than its options do, put a `metadata.json` in
the build directory first; every field is optional there:

```json
{
  "project_name": "my-llm",
  "version": "1.0.0",
  "model_file": "model.gguf",
  "format": "gguf",
  "model_type": "causal-lm",
  "task": "generate",
  "hardware_requirements": {
    "preferred_provider": "cuda",
    "fallback_providers": ["cpu"],
    "min_vram_mb": 8192
  },
  "metadata": {
    "serving": {"backend": "llama-cpp"}
  }
}
```

The other examples on these pages show the same keys as YAML; in
`metadata.json` they have to be JSON.

| `hardware_requirements` | Meaning |
|-------------------------|---------|
| `preferred_provider`, `fallback_providers` | The providers the model may run on, in order, such as `cuda`, `tensorrt` or `cpu`. See [Lazy Backend Packs](backend-packs.md#online-use). |
| `min_memory_mb` | Total memory the host must have, in MiB |
| `min_vram_mb` | Total memory a GPU must have, in MiB |
| `min_cuda_version` | Lowest CUDA version the NVIDIA driver must support, such as `12.4` |
| `device_id` | The GPU to use. Without it Kapsl picks the one with the most room. |
| `strategy` | `pool`, `round-robin`, `data-parallel`, `pipeline-parallel`, `tensor-parallel` or `auto` lets the model use several GPUs. Without it the model runs on one. |

A load is refused when the host has less memory than `min_memory_mb`, or meets
the requirements of none of the providers. `graph_optimization_level`,
`required_precision` and `optimized_for`, which older packages may have, change
nothing.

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

Every model is served by a signed backend pack. `metadata.serving.backend`
is a deployment-time policy: `auto`, or the ID or an alias of a backend pack
such as `onnx`, `llama-cpp`, `vllm` or `sglang`. Without it, or with `auto`,
Kapsl picks the pack whose manifest fits the model's format, model type and
task and the host: the `onnx` pack for ONNX, the `llama-cpp` pack for GGUF,
and for SafeTensors whichever pack fits. `llama_cpp` and `llama.cpp`, as
0.3.2 packages write it, are aliases of the `llama-cpp` pack. ONNX packages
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
  --serving-backend llama-cpp

# Portable policy: whichever signed pack serves SafeTensors generation on
# the host that runs it
kapsl build ./model.safetensors \
  --format safetensors --model-type causal-lm --task generate \
  --serving-backend auto
```

| Policy | Package and host | Selected target |
|--------|------------------|-----------------|
| omitted or `auto` | ONNX | ONNX Runtime from the signed `onnx` pack. TensorRT only when the package names it |
| omitted or `auto` | GGUF | llama.cpp from the signed `llama-cpp` pack |
| omitted or `auto` | SafeTensors | The signed pack whose manifest fits the model's format, model type and task and the host; between backends the pack's `priority` decides. Rejected when none fits |
| a pack ID or alias such as `llama-cpp`, `vllm` or `sglang` | any | That backend's pack; rejected with the reason when its manifest does not fit the model or the host |

Where the chosen backend has several builds (CPU, CUDA, TensorRT), the
package's preferred and then fallback providers choose among the ones the
host runs, in that order; without them, the best build the host runs. A
Kapsl build without GPU support, or a host without a usable CUDA device,
runs the CPU build.

A load can choose instead of the package, for example for a pulled package
that names no backend: `kapsl run`, `kapsl add-model`, `kapsl backend-plan`
and `kapsl backend ensure` take `--serving-backend`, and
`POST /api/models/start` takes `serving_backend`. The request replaces the
package's policy (a requested `auto` included) and is checked against the
same table; `metadata.serving.backend_pack` still applies. An idle reload or
a scaled-out replica keeps the request.

A named backend is matched against the ID and the aliases that signed packs
declare. The pack's manifest is checked against the model's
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
`external_process`, `reason`, and `serving_reason`.
`external_process` is true for a pack that runs as its own process, such as
vLLM and SGLang: Kapsl supervises the pack's adapter and the server it starts,
and you never start or address them yourself. Run the package with
`kapsl run ./model.aimod`; Kapsl keeps its own HTTP and native endpoints in
front. Package settings are in
[Configuration](configuration.md#vllm), offline bundles in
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
([CPU threads](configuration.md#cpu-threads)), and a backend pack's
`limits.replicas` bounds the replicas of the models it serves.

## Model cache

Unpacked weights go to a content-addressed cache, `.kapsl-model-cache/` next
to the `.aimod` by default. `KAPSL_MODEL_CACHE_DIR`, the size limits, and the
free-space reserve are in
[Configuration](configuration.md#storage-registry-and-extensions).

The first load of a model unpacks its `.aimod`. Later loads of the same model
read the files from the cache instead: an idle reload, a reload after memory
reclaim, and a new replica. They unpack the archive again only when its size
or modification time changed, or when files of it are gone from the cache.

A load fails with `insufficient disk space for model cache` when removing old
entries does not make enough room under these limits. Point
`KAPSL_MODEL_CACHE_DIR` at a larger disk, raise the size limit, or lower the
free-space reserve.
