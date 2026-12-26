# Lazy backend packs

Kapsl picks a model's backend from the package contract and the detected host.
Clients never install or start a backend themselves, and an `.aimod` package
cannot name a download URL or an executable.

## Online use

```bash
kapsl run model.aimod
```

Before loading a model, Kapsl validates the package contract, selects the
backend, and runs preliminary memory admission. If the backend is a pack that
is not cached yet, Kapsl downloads the artifact for this runtime version,
verifies the signed index, the artifact signature and checksum, platform,
accelerator, ABI, and installed files, and activates it atomically. Later runs
use the verified cache.

Packs are published for Linux x86_64:

| Pack | Used for |
|------|----------|
| `llama-cpp/cpu` | GGUF without a usable CUDA device (the portable build, or a CUDA build on a host without one), and every pooled GGUF task (embed, rerank, classify) |
| `llama-cpp/cuda12` | GGUF generation on a CUDA build with a usable CUDA device |
| `onnx/cpu` | ONNX models on the CPU |
| `onnx/cuda12` | ONNX models on the CUDA execution provider |
| `onnx/tensorrt10` | ONNX models that name `tensorrt` as their preferred provider or an allowed fallback; never an automatic upgrade |
| `vllm/cu130-flash-attn` | vLLM, as a managed pack |
| `sglang/cu130` | SGLang, as a managed pack, for a package or load that asks for `sglang` |
| `transformers/cpu` | SafeTensors embedding, classification and rerank models with PyTorch, on the CPU (since 0.3.4) |
| `transformers/cu130` | The same models on one CUDA device, with PyTorch's CUDA 13.0 build (since 0.3.4) |
| `transformers/cpu-container`, `transformers/cu130-container` | The same two in their container image, for a load that asks for `--placement container` (since 0.3.4) |

Where a backend has several builds, the package's `preferred_provider` and then
its `fallback_providers` choose among the ones this host can run, in that order:
a package that asks for `cpu` first gets the CPU build on a GPU host. Provider
names Kapsl does not know are skipped. A package without them gets the best
build the host runs.

Stable (since 0.3.2) and beta releases also publish `onnx/cpu` and
`llama-cpp/cpu` for Linux aarch64, macOS on Apple silicon, and Windows x86_64,
each built natively on that platform. The macOS packs run on macOS 13.4 or
later, and the macOS llama.cpp pack runs on the CPU only (no Metal). The
Windows packs need the Visual C++ runtime, as Kapsl itself does.

Stable releases ship the three Linux x86_64 ONNX packs named in
`.github/ort-release.lock.json`; beta releases build them from
`.github/ort-integration.lock`, and both channels build the other platforms'
`onnx/cpu` packs from it. The llama.cpp, vLLM, SGLang, and Transformers packs
are built from the `kapsl-integrations` commits in
`.github/llama-cpp-integration.lock`, `.github/vllm-integration.lock`,
`.github/sglang-integration.lock`, and `.github/transformers-integration.lock`:
the adapter, its pack manifest (formats, tasks, capabilities, settings), and
for vLLM and SGLang the connector or plugin wheel.

How packs run:

- vLLM, SGLang, and Transformers packs are managed packs: an adapter and a
  certified Python environment. The pack's `bootstrap.sh` installs the
  environment from the pack's offline wheelhouse, checks every pinned version,
  and puts the adapter next to it (`bin/python`). Kapsl starts the adapter as
  a supervised child process and talks to it over `kapsl-managed-v1`. The vLLM
  and SGLang adapters start the server; the Transformers adapter runs the
  model itself, with PyTorch.
- A `-container` pack runs a managed pack in that pack's container image,
  `ghcr.io/kapsl-runtime/kapsl-backend`, which the signed index names by
  digest. The image holds the pack as its `bootstrap.sh` installs it; the
  container pack holds only an entrypoint that starts it, its manifest and the
  notices. Installing the pack pulls the image. It needs Docker on Linux, and
  a load gets it when the load or its package asks for a container
  ([Where a backend runs](configuration.md#where-a-backend-runs)). If Kapsl is
  killed, its containers can go on running. The next start removes those whose
  engine is proven gone. It leaves any other alone and names it in a warning,
  for example when Kapsl itself runs in a container.
- ONNX Runtime and llama.cpp packs run inside the Kapsl process. Kapsl loads
  the pack's versioned C entrypoint from the pack directory and never changes
  `LD_LIBRARY_PATH` or `PATH`; on Windows the pack directory is searched for
  the entrypoint's DLLs before the system directories. Tensors cross the
  boundary as borrowed views, and CUDA
  memory (ONNX CUDA and TensorRT allocations, `llama-cpp/cuda12` KV blocks)
  comes from the same Kapsl-owned GPU device pool, with no second process or
  allocator.
- Pack archives carry their non-driver CUDA, cuDNN, and TensorRT libraries; the
  NVIDIA driver comes from the host. The CPU packs contain no CUDA libraries.

Selection rules:

- An ONNX model resolves exactly one execution provider. The resolver matches
  model format, type, task, provider, platform, architecture, ABI, and required
  capabilities before downloading anything; an ambiguous choice or an
  unsupported explicit pin (`metadata.serving.backend_pack`) is an error.
- llama.cpp and ONNX Runtime packs are published for Linux x86_64 (CPU, CUDA
  and TensorRT) and for Linux arm64, macOS arm64 and Windows x86_64 (CPU only).
  On the CPU-only platforms a model is served from the CPU pack whatever GPU
  the host has, so an ONNX package there must allow the `cpu` provider, and a
  `-cuda` or `-tensorrt` target for them is an error.
- Kapsl has no ONNX Runtime or llama.cpp of its own: ONNX and GGUF models run
  only on these signed packs, so on any other platform they are refused.
- GGUF models never install ONNX or vLLM packs, and ONNX models never install
  vLLM.

Inspect a decision without running the model, or prepare and maintain the
cache:

```bash
kapsl backend-plan model.aimod
kapsl backend ensure model.aimod
kapsl backend install onnx    # one backend's pack, by id or alias; no model needed
kapsl backend list            # --json for every field
kapsl backend prune           # --old-versions also removes other runtime versions' caches
```

These commands see the host as `kapsl run` does. When the process can use
none of the host's GPUs, for example with `CUDA_VISIBLE_DEVICES=` set to
nothing, they plan, ensure and install the CPU packs that `kapsl run` then
serves with. To prepare for another host, pass `--cuda true` to
`backend-plan` or `--target` to `backend ensure` and `backend install`.

`backend-plan` reports obvious GPU overcapacity without fetching the pack; its
fields are listed in [Model Packaging](model-packaging.md#serving-backend-policy).
`backend install` takes a backend by the id or an alias of its packs
(`onnx`, `llama-cpp`, `vllm`, `sglang`, `transformers`, or any other backend of the signed
index) and fetches the build a load on this host would use: the one for the
host's accelerator, else its CPU build. A backend without a CPU build, such
as vLLM or SGLang, is refused on a CPU target, and a build of Kapsl without
CUDA support installs CPU builds. The
installer's `--prefetch-backends` runs it for each listed backend with the
installed accelerator as `--target`. It is an explicit request, so it
ignores `KAPSL_LAZY_BACKENDS`. On a terminal `kapsl backend list` prints a table with
readable sizes; piped or redirected it prints tab-separated rows with sizes in
bytes.

### Installing a pack for a host you are not on

`--target` selects the pack for a runtime family instead of probing hardware,
so a GPU-less image build can pre-install the CUDA pack:

```bash
KAPSL_BACKEND_CACHE_DIR=/opt/kapsl/backends \
  kapsl backend ensure model.aimod --target linux-x86_64-cuda
KAPSL_BACKEND_CACHE_DIR=/opt/kapsl/backends \
  kapsl backend install onnx --target linux-x86_64-tensorrt
```

Targets are `<os>-<architecture>-cpu`, `-cuda`, or `-tensorrt`; for
`backend install`, `-tensorrt` takes a backend's TensorRT build, else its
CUDA build. Signature and
hash checks are unchanged. The command prints the installed path and the pack's
`accelerator`, `minimum_cuda`, and `minimum_driver`; these minimums and memory
admission are not checked on the build host, so compare them with the serving
host. Like `kapsl bundle --target`, an explicit target ignores
`KAPSL_LAZY_BACKENDS`.

## Cache and installation safety

The default cache is `<local data dir>/kapsl/backends/<runtime-version>/<backend>/<profile>`
(`~/.local/share` on Linux, `~/Library/Application Support` on macOS,
`%LOCALAPPDATA%` on Windows).

A filesystem lock serializes installation. Downloads go to a staging
directory, are bounded by their signed sizes, and are verified before an atomic
rename makes the pack visible, so an interrupted, corrupt, or concurrent
install never leaves a usable partial pack. Kapsl fails closed and never
substitutes a different backend.

Official binaries embed the Ed25519 public keys of the backend index, and only
HTTPS artifact URLs from the signed index are accepted.

## Offline bundles

Prepare a bundle on a connected machine, optionally for another target or for
several models (each pack is stored once):

```bash
kapsl bundle model.aimod --output model.kapsl-bundle
kapsl bundle model.aimod --target linux-x86_64-cuda --output model.kapsl-bundle
kapsl bundle model-a.aimod model-b.aimod --output production.kapsl-bundle
```

If the signed release files are already on the preparation host, bundle them
without downloading again:

```bash
KAPSL_BACKEND_INDEX_PATH=/release/backend-index.json \
KAPSL_BACKEND_PUBLIC_KEYS="$PUBLIC_KEYS" \
kapsl bundle model.aimod \
  --backend-artifacts-dir /release \
  --target linux-x86_64-cpu \
  --output model.kapsl-bundle
```

Kapsl maps each filename from the signed index entry, confines it to that
directory, and checks the signed size and digest before copying it. Local
artifacts are accepted only for bundle creation, never during a model run.

On the offline host, run the bundle directly, or only populate and validate
the backend cache:

```bash
kapsl run model.kapsl-bundle
kapsl backend ensure model.kapsl-bundle --offline
```

Kapsl verifies the bundle checksums, signed index, signed pack artifacts,
runtime version, target, model contracts, and that every required pack is
present, installs the packs through the normal backend manager, and then starts
the embedded `.aimod` packages through the usual admission and startup flow.
The bundle's index is anchored in the backend cache, so later offline checks
need no network; a different signed index for the same runtime release is
rejected.

For an ordinary `.aimod` run without network access, use `--offline` or
`KAPSL_OFFLINE=1`. If the pack is not cached, Kapsl names the missing backend
and suggests `kapsl bundle` or `kapsl backend ensure` on a connected machine.

## Operator overrides

| Variable | Purpose |
|----------|---------|
| `KAPSL_BACKEND_CACHE_DIR` | Backend cache root |
| `KAPSL_BUNDLE_CACHE_DIR` | Cache for verified, extracted bundles |
| `KAPSL_OFFLINE=1` | No network access for the backend index or artifacts |
| `KAPSL_LAZY_BACKENDS=0` | No automatic installs: a model loads only from packs already installed (by `kapsl backend install` or `ensure`, a bundle, or an earlier run), and a missing pack is an error |
| `KAPSL_BACKEND_INDEX_URL` | Signed index URL, for a private mirror |
| `KAPSL_BACKEND_INDEX_PATH` | Local signed index with its adjacent `.sig` file |
| `KAPSL_BACKEND_PUBLIC_KEYS` | Extra trusted raw Ed25519 public keys, for development or key rotation |
| `KAPSL_VLLM_PYTHON`, `KAPSL_SGLANG_PYTHON` | Read by the vLLM and SGLang packs' adapters: a Python environment to use instead of the pack's. It must still match the versions the pack pins |

## Installed-file verification diagnostics

For a manual diagnostic run, set `KAPSL_PACK_VERIFICATION_PROFILING=1` with
info logging. Each installed-file verification then logs one
`KAPSL_PACK_VERIFICATION_PROFILE` JSON record after its workers finish. Leave
it unset for performance measurements, since the extra clocks add work.

The record names the process, validation call, cache root, hash algorithm,
expected file count, and outcome. Each attempted file has its manifest-relative
path, worker, start and finish offsets, bytes read, and open, read, and hash
times in nanoseconds. Group records by `(process_id, validation_id)` to spot
repeated validation. Worker intervals overlap, so do not add them up as
startup time, and read times include page-cache effects. The verification
itself, its checksums, and its fail-closed behavior are the same with or
without profiling. Records contain cache paths and filenames, never file
contents.
