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
| `llama-cpp/cpu` | GGUF on the portable core, and every pooled GGUF task (embed, rerank, classify) |
| `llama-cpp/cuda12` | GGUF on a CUDA build that does not use its compiled-in llama.cpp (see `KAPSL_LAZY_LLAMA_CPP_PACKS`) |
| `onnx/cpu` | ONNX models on the CPU |
| `onnx/cuda12` | ONNX models on the CUDA execution provider |
| `onnx/tensorrt10` | ONNX models that name `tensorrt` as their preferred provider or an allowed fallback; never an automatic upgrade |
| `vllm/cu130-flash-attn` | Managed vLLM |
| `sglang/cu130` | Managed SGLang, only for a package whose serving backend is `sglang` |

Stable releases ship the three ONNX packs named in
`.github/ort-release.lock.json`; beta releases build only `onnx/cpu`, from
`.github/ort-integration.lock`. The llama.cpp, vLLM connector, and SGLang packs
are built from the `kapsl-integrations` commits in
`.github/llama-cpp-integration.lock`, `.github/vllm-integration.lock`, and
`.github/sglang-integration.lock`.

How packs run:

- vLLM and SGLang packs carry a Python environment that Kapsl starts as a
  supervised child process.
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
- Signed ONNX packs are the default ONNX route on those platforms, and the
  embedded ONNX Runtime is the default elsewhere. Once the signed route is
  selected, failures never fall back to embedded ORT.
- GGUF models never install ONNX or vLLM packs, and ONNX models never install
  vLLM.

Inspect a decision without running the model, or prepare and maintain the
cache:

```bash
kapsl backend-plan model.aimod
kapsl backend ensure model.aimod
kapsl backend install llama-cpp   # or onnx, vllm, sglang: one backend's pack, no model needed
kapsl backend list            # --json for every field
kapsl backend prune           # --old-versions also removes other runtime versions' caches
```

`backend-plan` reports obvious GPU overcapacity without fetching the pack; its
fields are listed in [Model Packaging](model-packaging.md#serving-backend-policy).
`backend install` fetches the pack a load on this host would use: llama.cpp or
ONNX Runtime for the host's accelerator, or the one CUDA pack of vLLM or
SGLang, which a CPU target or a build without CUDA support refuses. The
installer's `--prefetch-backends` runs it for each listed backend with the
installed accelerator as `--target`. It is an explicit request, so it
ignores the `KAPSL_LAZY_BACKENDS` switches; whether a load then uses the cached
pack still follows them. On a terminal `kapsl backend list` prints a table with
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
`backend install` of llama-cpp, vllm or sglang, `-tensorrt` means the CUDA
pack. Signature and
hash checks are unchanged. The command prints the installed path and the pack's
`accelerator`, `minimum_cuda`, and `minimum_driver`; these minimums and memory
admission are not checked on the build host, so compare them with the serving
host. Like `kapsl bundle --target`, an explicit target ignores the
`KAPSL_LAZY_BACKENDS` switches.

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
| `KAPSL_LAZY_BACKENDS=0` | No automatic installs: vLLM and SGLang packs must already be installed, llama.cpp packs are not used (only a compiled-in llama.cpp), and where ONNX packs are published ONNX models are refused unless `KAPSL_GENERIC_NATIVE_PACKS=0` |
| `KAPSL_LAZY_ONNX_PACKS=0` | No ONNX pack installs. This does not enable embedded ORT: ONNX loads fail while the signed route is selected |
| `KAPSL_GENERIC_NATIVE_PACKS` | `0` selects the embedded ONNX Runtime, `1` insists on signed packs. Unset: signed packs where they are published, embedded ORT elsewhere. Any other value is an error |
| `KAPSL_LAZY_LLAMA_CPP_PACKS` | `1` uses llama.cpp packs, `0` the compiled-in llama.cpp. Default where the packs are published: packs when the build has no compiled-in llama.cpp, or is a CUDA build that can use no CUDA device (for example `CUDA_VISIBLE_DEVICES=`) |
| `KAPSL_LLAMA_CPP_ALLOW_NATIVE_KV=1` | Allow a CUDA llama.cpp pack whose signed `kv_mode` is `native` (backend-owned KV). Published CUDA packs use `shared_pool` and do not need it |
| `KAPSL_PROVIDER_PATH` | Extra Kapsl provider-manifest roots. Verified ONNX pack roots are added automatically; this is not a library search path |
| `KAPSL_BACKEND_INDEX_URL` | Signed index URL, for a private mirror |
| `KAPSL_BACKEND_INDEX_PATH` | Local signed index with its adjacent `.sig` file |
| `KAPSL_BACKEND_PUBLIC_KEYS` | Extra trusted raw Ed25519 public keys, for development or key rotation |
| `KAPSL_VLLM_PYTHON`, `KAPSL_VLLM_BUNDLE` | Development overrides for the vLLM environment; it must still match the certified Python, PyTorch, CUDA, vLLM, and connector versions |
| `KAPSL_SGLANG_PYTHON`, `KAPSL_SGLANG_BUNDLE` | The same for SGLang; the environment must match the certified SGLang and adapter versions and KV ABI |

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
