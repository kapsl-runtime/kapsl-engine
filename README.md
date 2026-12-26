# kapsl-engine

`kapsl-engine` is the runtime repository in the Kapsl split-repo layout.

This repo owns the `kapsl` runtime CLI and local inference server.

The runtime serves an OpenAI-compatible API at `/v1` alongside its native
`/api` routes, so existing OpenAI clients work by changing only their base URL.
See [`docs/openai-compatible-api.md`](docs/openai-compatible-api.md).

Online runs resolve, verify, and cache a required lazy backend automatically:

```bash
curl -fsSL https://downloads.kapsl.net/install-beta.sh | sh
kapsl run model.aimod
```

Every model runs on a signed backend pack from the verified lazy cache: ONNX
Runtime and llama.cpp packs (CPU on Linux x86_64 and arm64, macOS arm64 and
Windows x86_64; also CUDA 12, and TensorRT 10 for ONNX, on Linux x86_64), and
the managed vLLM, SGLang and Transformers packs. On Linux the runtime and its
llama.cpp and ONNX Runtime packs need glibc 2.34 and the libstdc++ of GCC 11 or
newer: Ubuntu 22.04, Debian 12, RHEL, Rocky Linux and AlmaLinux 9, and later
releases. Kapsl compiles in neither ONNX Runtime nor
llama.cpp. The ORT CPU pack is built from an exact out-of-tree integrations
commit and is distinguished from the legacy accelerator bundles by its signed
standard-ABI marker. The managed vLLM, SGLang and Transformers packs carry the
adapters of the exact `kapsl-integrations` commits in
`.github/vllm-integration.lock`, `.github/sglang-integration.lock` and
`.github/transformers-integration.lock`. Provider
fallback remains package-controlled, and TensorRT is selected only when the
model contract explicitly permits it.

For a no-network host, prepare one verified bundle on a connected machine and
run it directly after transfer:

```bash
kapsl bundle model.aimod --output model.kapsl-bundle
kapsl run model.kapsl-bundle
```

Release engineers can build the same bundle from an already-downloaded,
signed release directory with `--backend-artifacts-dir`. Kapsl still verifies
the signed index entry, archive size, SHA-256 digest, and Ed25519 signature;
the option does not enable `file://` artifacts in ordinary runtime startup.

See [Lazy Backend Packs](kapsl-runtime/docs/backend-packs.md) for the trust,
cache, administration, and cross-target bundle model.

Shared Rust libraries are maintained in [`kapsl-sdk`](https://github.com/kapsl-runtime/kapsl-sdk).
The runtime binary depends on those crates through normal Cargo dependencies.

## Repository Layout

- `kapsl-runtime/`: main Rust workspace for the runtime binary
- `kapsl-runtime/crates/kapsl-cli/`: `kapsl` CLI, server orchestration, the gRPC, MCP and native transport adapters, and runtime entry point
- `kapsl-runtime/crates/kapsl-engine-core/`: the runtime (model lifecycle, memory authority, KV control, serving) that the executable is built on
- `kapsl-runtime/crates/kapsl-managed-host/`: the managed backends: the host of managed backend packs, and vLLM and SGLang run as supervised child servers
- `kapsl-runtime/crates/kapsl-docker/`: the `docker` command line, for container packs: their containers and, at install, their images (Linux)
- `kapsl-runtime/crates/kapsl-backend-host/`: the host of signed backend packs: pack management, the native pack host, the llama.cpp and ONNX pack routes, and offline bundles
- `kapsl-runtime/crates/kapsl-http/`: the HTTP adapter: REST and OpenAI-compatible API and the embedded dashboard
- `kapsl-runtime/crates/kapsl-auth/`: API authentication, authorization and access management, used by every protocol adapter
- `kapsl-runtime/crates/kapsl-mcp/`: optional backend-neutral MCP Streamable HTTP adapter
- `kapsl-runtime/crates/kapsl-packaging/`: packaging: building `.aimod` packages, registry login, push and pull
- `kapsl-runtime/crates/kapsl-retrieval/`: retrieval: the RAG store that prompts are augmented from, and the extensions whose connectors fill it
- `kapsl-runtime/crates/kapsl-terminal/`: terminal presentation for the command line: ANSI styling, the loading spinner, terminal detection
- `kapsl-runtime/ui/`: embedded web dashboard assets
- `kapsl-runtime/docs/`: runtime-specific user and API docs
- `kapsl-runtime/patches/`: active third-party crate patches used only by this workspace
- `installers/`: source scripts published at the stable and beta installer URLs
- `docker/`: Dockerfiles for CPU and CUDA images
- `docs/`: runtime-specific documentation

## Architecture Boundary

`kapsl-engine` should stay thin around product runtime concerns:

- CLI commands, installer/runtime packaging, and runtime process startup
- HTTP API, embedded dashboard, auth, metrics, and operational control loops
- Wiring shared SDK crates into a runnable local inference server

Reusable Rust libraries, client bindings, transports, schedulers, backend abstractions,
RAG primitives, and Python packaging belong in `kapsl-sdk`.

The [GPU memory pool design](docs/gpu-memory-pool-design.md) describes the
per-device pool over local, IPC, and VMM backing regions.

The optional MCP adapter is a northbound runtime protocol and remains in this
repository. It calls the same governed inference service as HTTP and native
transports and has no dependency on a concrete inference backend. See
[MCP Server](kapsl-runtime/docs/mcp.md).

## Requirements

- Rust `1.98.0` (pinned by `rust-toolchain.toml`); the runtime workspace MSRV
  remains Rust `1.92.0`
- platform build tools for your target OS
- optional accelerator toolchains depending on which runtime backends you enable

## Local Development

Build the runtime:

```bash
cargo build --manifest-path kapsl-runtime/Cargo.toml -p kapsl
```

Run the runtime:

```bash
cargo run --manifest-path kapsl-runtime/Cargo.toml -p kapsl -- --help
```

Run workspace checks:

```bash
cargo check --manifest-path kapsl-runtime/Cargo.toml --workspace
```

When developing `kapsl-engine` and `kapsl-sdk` together, prefer a local Cargo
override in your own checkout instead of committing local paths to this repo.

## Release Flow

Runtime installers are built by GitHub Actions from:

- `.github/workflows/release-runtime-installers.yml`

Supported outputs:

- Linux: `.deb`
- macOS: `.pkg`
- Windows: `.msi`

macOS and Windows signing are optional in CI. If the Apple or Windows
certificate secrets are not configured, the workflow still produces
unsigned installers instead of failing.

Backend-pack publication is fail-closed and requires both
`KAPSL_BACKEND_SIGNING_KEY_B64` (a base64-encoded Ed25519 PEM private key) and
`KAPSL_BACKEND_PUBLIC_KEYS` (one or more raw 32-byte public keys in base64).
The latter is embedded in every runtime binary; the release job proves the key
pair matches before it signs or uploads `backend-index.json`.

Publishing flow:

1. Publish a beta from the commit to release and run the GPU tests on it by hand; no workflow uses a GPU
2. Create a version tag such as `v0.1.1`
3. Push the tag to GitHub
4. The installer workflow builds platform installers and uploads them to the matching GitHub Release

Example:

```bash
git tag v0.1.1
git push origin v0.1.1
```

`workflow_dispatch` remains available for manual test runs without creating a release tag.

## Related Repositories

- [kapsl-sdk](https://github.com/kapsl-runtime/kapsl-sdk) — shared Rust crates and Python package
- [kapsl-extensions](https://github.com/kapsl-runtime/kapsl-extensions) — runtime extensions (RAG connectors, prompt transformer)
- [kapsl-benchmarks](https://github.com/kapsl-runtime/kapsl-benchmarks) — benchmarks and inference test harnesses
- [kapsl-lite](https://github.com/kapsl-runtime/kapsl-lite) — lightweight runtime distribution
- [kapsl-desktop](https://github.com/kapsl-runtime/kapsl-desktop) — desktop application and bundled installer flow
- [penasys](https://github.com/kapsl-runtime/penasys) — Go backend and Kubernetes deployment assets
