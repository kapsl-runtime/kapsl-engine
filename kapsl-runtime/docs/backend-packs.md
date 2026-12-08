# Lazy backend packs

Kapsl resolves deployment backends from the model contract and the detected
host. Clients do not install or start a backend directly, and an `.aimod`
package cannot provide a download URL or executable path.

## Online use

```bash
curl -fsSL https://downloads.kapsl.net/install-beta.sh | sh
kapsl run model.aimod
```

Before model initialization, Kapsl validates the package contract, selects the
backend, and performs preliminary memory admission. If the selected backend is
a lazy pack, Kapsl then downloads its runtime-version-specific artifact,
verifies the signed index, artifact signature, checksum, platform, accelerator,
ABI, and installed files, and atomically activates it. A second run uses the
validated cache.

The bridge rollout publishes managed vLLM, managed SGLang, three standard-ABI
ORT profiles, and two in-process llama.cpp profiles:

```text
llama-cpp/cpu
llama-cpp/cuda12
onnx/cpu
onnx/cuda12
onnx/tensorrt10
sglang/cu130
vllm/cu130-flash-attn
```

The managed vLLM and SGLang packs use external execution: each carries a
Python environment that Kapsl launches as a supervised child process. SGLang is
installed only for a package that names `sglang` as its serving backend. Stable
and beta releases both publish the SGLang pack. Before a stable release is
published, the release GPU gate installs that exact pack from the release
candidate's offline bundle and serves a model through it. Its greedy outputs
must match plain SGLang run from the same environment. It must also complete
concurrent and over-capacity load without a restart, and give the device memory
back when stopped.

An ONNX model resolves exactly one execution provider after provider policy and
declared fallbacks are resolved. The CPU pack contains and activates no CUDA
libraries. Every ORT pack declares `adapter_abi: kapsl-backend-v1`, model and
task support, execution-provider requirements, memory behavior, and callable
capabilities in its signed manifest. Signed packs are the primary ONNX route
on platforms where they are published (today `linux-x86_64`). Elsewhere, and
with the explicit `KAPSL_GENERIC_NATIVE_PACKS=0` rollback, the embedded ORT
implementation is used.
TensorRT is never an automatic fastest-provider upgrade: the package must name
`tensorrt` as its preferred provider or an allowed fallback.
GGUF models never trigger lazy ONNX or vLLM pack installation, and ONNX models
never download vLLM.

GGUF models resolve a llama.cpp pack only when requested. Kapsl loads its
versioned C function table from a canonical pack-local absolute path; Rust
trait objects never cross the library boundary. ABI v1 covers initialization,
load/unload, inference and streaming, cancellation, memory/allocation reports,
metrics, logging, shared-pool callbacks, and shutdown. The CPU pack is the
default lazy profile for the portable Linux x86_64 core.

During the CUDA beta transition, the established eager
`gguf-cuda-shared-kv` build remains the certified reference and rollback path.
The shared-pool `llama-cpp/cuda12` candidate calls the versioned host callback
table and allocates KV blocks and its device block table from the same
Kapsl-owned `GpuDevicePool` used by in-process ONNX. The pack wraps that raw
descriptor inside llama.cpp; it does not create another pool, CUDA process, or
tensor-IPC path. Its signed manifest declares `kv_mode: shared_pool`, and core
and pack both fail closed if either the callbacks or capability bit are absent.

A separately signed `kv_mode: native` CUDA pack remains available as the
backend-owned-KV rollback. It is rejected unless an operator explicitly sets
`KAPSL_LLAMA_CPP_ALLOW_NATIVE_KV=1`; that override cannot authorize a pack
whose signed mode is `shared_pool`. The public-candidate GPU gate
then checks first-use download/cache reuse, allocation ownership and cleanup,
single-process CUDA participation, and the 2% throughput / 5% latency budgets
before the shared pack is promoted.
The CUDA archive carries its resolved non-driver CUDA dependency closure and
redistribution notices beside the entrypoint with an `$ORIGIN` runpath; host
NVIDIA driver libraries are explicitly excluded.

The llama.cpp pack source lives in `kapsl-integrations` (`integrations/llama-cpp`)
and resolves only published SDK crates. Release jobs check out the exact
integrations commit in `.github/llama-cpp-integration.lock` and verify that the
checkout is clean. They then build both profiles with that repository's
committed Rust toolchain and `Cargo.lock`. Packaging, the dependency-closure
checks, and signing remain in the engine. The packager checks each binary's
`KAPSL_LLAMA_CPP_KV_MODE` marker against its manifest's `kv_mode`, and the
backend-index publisher signs the archives.

ONNX Runtime remains in the Kapsl process. The generic native host opens the
verified entrypoint from a canonical pack-local absolute path and retains it
for the process lifetime; Kapsl does not modify process-wide
`LD_LIBRARY_PATH`. The pack carries a versioned native entrypoint, ORT
libraries, the selected execution provider, its user-space accelerator
dependency closure, compatibility and memory metadata, and license notices.
Linux x86_64 is the first published ONNX pack platform. ONNX loads on other
platforms fail closed unless the operator explicitly selects embedded rollback.

The backend-neutral native-pack host is the default ONNX route. Only a pack
whose signed `adapter_abi` is `kapsl-backend-v1` is eligible. The resolver
matches model format, model type, task, selected execution provider, target
platform and architecture, ABI, and required capabilities before download. It
fails unresolved equal-rank choices and unsupported explicit backend pins. The
pack must export the published ABI v1 entrypoint, and Kapsl will not construct
the embedded ORT backend if selection, loading, or initialization fails. CUDA
and TensorRT adapters must use scoped runtime-owned `GpuDevicePool` callbacks
and synchronize governed allocations before release.

The selected signed identity includes backend ID, profile, and pack version and
is carried unchanged from model admission to every replica constructor. No
request can re-resolve onto embedded ORT. Provider aliases are normalized only
at the engine policy boundary. Activation rejects a descriptor unless its
identity, profiles, formats, tasks, ABI, wire format, execution mode, and
capability table match the signed manifest and static function table.

This path stays in-process: tensor buffers cross the adapter boundary as
borrowed views, and ORT's allocator forwards directly to the same Kapsl-owned
pool. It introduces no backend RPC, CUDA IPC, tensor serialization, or second
GPU allocation authority. The host supplies the canonical signed-pack root and
the resolved per-model ORT tuning in initialization options, so the adapter can
resolve only pack-local runtime libraries and does not reread competing process
configuration. The signed route defaults on. Embedded ORT remains available
only through the explicit rollback switch until the packaged accelerator route
passes official stable-release qualification. An invalid switch value is an
error rather than a request to fall back.

Release jobs build the CPU candidate from the exact `kapsl-integrations`
commit in `.github/ort-integration.lock`. The adapter's committed Rust
toolchain is installed and verified independently of the engine toolchain;
the resulting archive records its source commit and is accepted only after the
engine validates its payload, provenance, file hashes, and standard ABI marker.
The same exact checkout now exposes a prepared accelerator handoff for
`cuda12` and `tensorrt10`. It authenticates Microsoft's official ORT GPU
archive, closes and normalizes every non-driver CUDA/TensorRT dependency, and
emits the same standard-ABI manifest/provenance contract. Release workflows
continue publishing the legacy accelerator rollback until an official stable
release completes real GPU ownership, unload, reproducibility, and teardown
qualification; preparing an archive does not promote it.
The engine's existing Ed25519 backend-index publisher remains the sole owner of
official release signing.

The managed-vLLM pack takes its connector the same way. Release jobs build the
`kapsl-vllm-connector` wheel from the exact `kapsl-integrations` commit in
`.github/vllm-integration.lock` and record that commit as `integrations_ref`
in the pack's installed manifest. The packager, the pack's bootstrap, and the
engine each pin the connector version, so a lock file that names a commit with
a different version fails the build before anything is signed. No repository
variable or workflow input selects the connector.

Host CI pins the canonical integrations-owned parity entrypoint by path and
SHA-256, plus its tiny ONNX model source, in
`.github/ort-cpu-parity.lock.json`. The exact integrations commit in
`.github/ort-integration.lock` supplies both the adapter and that
conformance contract. CI builds the pack, constructs a signed offline bundle,
preinstalls that bundle through the normal backend manager, and runs two full
ABBA embedded/candidate blocks. Four captures per route make the startup median
resistant to one host-scheduler outlier without weakening its gate. The
dedicated ORT CPU conformance workflow
builds the adapter once for both release-handoff validation and the longer
performance comparison; installer smoke remains a separate quick job with no
performance thresholds. This CPU-only forward-path conformance does not
provision a GPU and does not by itself authorize removing embedded ORT. The
broader retirement gate still requires every supported CPU task class plus the
separate CUDA/TensorRT memory ownership and lifecycle suites.

When a native adapter advertises ABI v1 cancellation, Kapsl bridges each
request's `CancellationToken` to the adapter's `cancel(request_id)` hook on one
process-wide event-driven cancellation runtime. This does not poll and does not
create an operating-system thread per request. The borrowed request callback
remains available for cancellation that races initial dispatch, while the
explicit hook can interrupt a backend run already in progress. Model load,
unload, and shutdown take an exclusive cancellation guard so a late task
cannot race lifecycle mutation or call a retired adapter handle.

Inspect a decision without running the model:

```bash
kapsl backend-plan model.aimod
```

The JSON result includes `selected_backend`, `profile`, `installed`,
`download_required`, `download_bytes`, `memory_admission`, and
`execution_mode`. Obvious GPU overcapacity is reported without fetching the
backend artifact or starting a backend process.

Administrative commands are available for deterministic preparation and cache
maintenance:

```bash
kapsl backend ensure model.aimod
kapsl backend list
kapsl backend list --json
kapsl backend prune
kapsl backend prune --old-versions
```

On a terminal, `kapsl backend list` prints a table with readable sizes and a
summary. Piped or redirected, it prints tab-separated rows with sizes in
bytes, as it always has; `--json` prints every field.

### Installing a pack for a host you are not on

`--target` selects the pack for a runtime family instead of probing hardware,
so a GPU-less image build can pre-install the CUDA pack into
`KAPSL_BACKEND_CACHE_DIR`:

```bash
KAPSL_BACKEND_CACHE_DIR=/opt/kapsl/backends \
  kapsl backend ensure model.aimod --target linux-x86_64-cuda
```

Targets are `<os>-<architecture>-cpu`, `-cuda`, or `-tensorrt`. Signature and
hash verification are unchanged. The command prints the installed path and the
constraints the pack declares (`accelerator`, `minimum_cuda`,
`minimum_driver`). The pack's minimums are not checked against the build host;
compare the printed values with the serving host. Preliminary memory admission
is also deferred to the serving host. Like `kapsl bundle --target`, an explicit
target ignores the `KAPSL_LAZY_BACKENDS` switches and only requires that the
target platform supports packaged adapters.

## Cache and installation safety

The default cache is:

```text
~/.local/share/kapsl/backends/
└── <runtime-version>/
    └── <backend>/<profile>/
```

Installation is serialized by a filesystem lock. Downloads enter a staging
directory, are bounded by their signed sizes, and are verified before an atomic
rename makes the pack visible. Interrupted, corrupt, mismatched, or concurrent
installs cannot leave a usable partial pack. Kapsl fails closed; it does not
silently substitute a different backend.

Official binaries embed one or more Ed25519 backend-index public keys. The
release pipeline confirms that the private signing key matches an embedded
public key before publishing an index. Only HTTPS artifact URLs from that
signed index are accepted in production.

## Offline bundles

Prepare a bundle on a connected machine:

```bash
kapsl bundle model.aimod --output model.kapsl-bundle
```

Prepare for a different deployment target:

```bash
kapsl bundle model.aimod \
  --target linux-x86_64-cuda \
  --output model.kapsl-bundle
```

Multiple models share one copy of each required backend pack:

```bash
kapsl bundle model-a.aimod model-b.aimod \
  --output production.kapsl-bundle
```

If the signed release files are already on the preparation host, bundle them
without downloading the archives again:

```bash
KAPSL_BACKEND_INDEX_PATH=/release/backend-index.json \
KAPSL_BACKEND_PUBLIC_KEYS="$PUBLIC_KEYS" \
kapsl bundle model.aimod \
  --backend-artifacts-dir /release \
  --target linux-x86_64-cpu \
  --output model.kapsl-bundle
```

The local directory is only a source for offline-bundle creation. Kapsl maps
the filename from the signed HTTPS index entry, confines it to that directory,
and verifies the signed size and digest before copying it into the bundle. It
does not permit local artifacts during an ordinary online or offline model
run.

Copy the resulting file to the offline host and run it directly:

```bash
kapsl run model.kapsl-bundle
```

To populate and validate the backend cache without starting a server, use the
same verified activation path:

```bash
kapsl backend ensure model.kapsl-bundle --offline
```

Kapsl verifies the bundle checksums, signed backend index, signed pack
artifacts, runtime version, target, model contracts, and required-pack closure.
It installs included packs through the same atomic backend manager, then passes
the embedded `.aimod` paths to the normal memory-admission and startup flow.
The bundle's verified index is anchored into the ordinary backend cache, so a
subsequent offline validation never needs to fetch the index. A different
signed index claiming the same immutable runtime release is rejected.
There is no weaker raw-archive import path.

For an ordinary `.aimod` run that must not use the network, use `--offline` or
set `KAPSL_OFFLINE=1`. If its pack is not already cached, Kapsl reports the
missing backend and suggests `kapsl bundle` or `kapsl backend ensure` on a
connected machine.

## Operator overrides

| Variable | Purpose |
|----------|---------|
| `KAPSL_BACKEND_CACHE_DIR` | Override the backend cache root. |
| `KAPSL_BUNDLE_CACHE_DIR` | Override the verified extracted-bundle cache. |
| `KAPSL_OFFLINE=1` | Disable backend-index and artifact network access. |
| `KAPSL_LAZY_BACKENDS=0` | Disable automatic lazy installation and require a preinstalled backend. |
| `KAPSL_LAZY_ONNX_PACKS=0` | Disable automatic ONNX pack activation. This does not authorize embedded fallback; ONNX loads fail closed while the signed route is selected. |
| `KAPSL_GENERIC_NATIVE_PACKS=0` | Explicitly select the embedded ORT rollback. The signed `kapsl-backend-v1` route is the default where signed ONNX packs are published (today `linux-x86_64`) and embedded ORT is the default elsewhere; set `1` to insist on signed packs. On a host using the signed route, failures never cross to embedded ORT. |
| `KAPSL_LAZY_LLAMA_CPP_PACKS=0` | Keep the eager/compiled llama.cpp layout. The portable Linux x86_64 core defaults to lazy CPU packs when no eager GGUF feature is compiled, and so does a CUDA build that can use no CUDA device (for example with `CUDA_VISIBLE_DEVICES=`). |
| `KAPSL_LLAMA_CPP_ALLOW_NATIVE_KV=1` | Explicitly allow a signed CUDA pack whose `kv_mode` is `native`. Shared-pool packs and the eager shared-KV profile do not require or consume this rollback override. |
| `KAPSL_PROVIDER_PATH` | Additional Kapsl provider-manifest roots. Verified lazy ONNX pack roots are appended automatically; this is not a loader search path. |
| `KAPSL_BACKEND_INDEX_URL` | Override the signed index URL for a private mirror. |
| `KAPSL_BACKEND_INDEX_PATH` | Read a local signed index and adjacent `.sig` file. |
| `KAPSL_BACKEND_PUBLIC_KEYS` | Add trusted raw Ed25519 public keys for development or controlled key rotation. Official release keys are embedded. |

`KAPSL_VLLM_PYTHON` and `KAPSL_VLLM_BUNDLE` remain development and legacy
layout overrides. Every discovered vLLM environment still has to match the
certified Python, PyTorch, CUDA, vLLM, connector, and shared-pool profile tuple.
`KAPSL_SGLANG_PYTHON` and `KAPSL_SGLANG_BUNDLE` are the equivalent SGLang
overrides; a discovered SGLang environment has to match the certified SGLang
and adapter versions, KV ABI, and adapter configuration variable.

## Installed-file verification diagnostics

For a manual diagnostic launch, set `KAPSL_PACK_VERIFICATION_PROFILING=1`
and enable info logging. Each installed-file verification emits one
`KAPSL_PACK_VERIFICATION_PROFILE` JSON record after its workers have joined.
Normal verification does not collect these measurements. Leave this variable
unset for performance qualification; the diagnostic clocks and report add work.

The record identifies the process, validation call, cache root, hash algorithm,
expected file count and overall outcome. Each attempted file includes its
manifest-relative path, worker identity, start/finish offsets, bytes actually
read, and separate open, read and hash wall times in nanoseconds. Hash time
includes finalization and digest encoding. The same read buffers, worker limit,
checksums and fail-closed behavior apply in both modes. Missing entries can fail
metadata preflight before any file record exists; an incomplete or empty file
list is not a successful verification unless the overall outcome is `valid`.

Group records by `(process_id, validation_id)` to identify repeated validation.
Worker start/finish intervals show overlap and idle gaps; do not add overlapping
worker durations to total startup time. Read time includes kernel and page-cache
behavior, and is not a physical-disk or CPU-time measurement. Collect CPU quota,
I/O and cache-state evidence separately. These reports contain cache paths and
filenames, but no file contents. Verification still occurs on the ordinary
launch-to-ready path and every load still checks file contents.
