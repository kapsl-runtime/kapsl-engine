# kapsl-runtime

The Rust workspace for the `kapsl` runtime binary.

For full runtime documentation, see `FULL_DOCUMENTATION.md`.
User guides and API pages are in [`docs/`](../docs/index.md).

## Prerequisites

- Rust 1.98.0 (installed automatically by `rustup` from the repository's
  `rust-toolchain.toml`); the workspace MSRV is Rust 1.92.0
- (Optional) CUDA Toolkit for NVIDIA GPU support

## Layout

- `Cargo.toml`: runtime workspace manifest
- `crates/kapsl-cli/`: `kapsl` CLI, server orchestration, the gRPC, MCP and native transport adapters, and runtime entry point
- `crates/kapsl-engine-core/`: the runtime (model lifecycle, memory authority, KV control, serving)
- `crates/kapsl-managed-host/`: the managed backends: the host of managed backend packs, and vLLM and SGLang run as supervised child servers
- `crates/kapsl-docker/`: the `docker` command line, for container packs: their containers and, at install, their images (Linux)
- `crates/kapsl-backend-host/`: the host of signed backend packs: pack management, native pack host, pack routes, offline bundles
- `crates/kapsl-http/`: the HTTP adapter: REST and OpenAI-compatible API, embedded dashboard
- `crates/kapsl-auth/`: API authentication, authorization and access management, used by every protocol adapter
- `crates/kapsl-mcp/`: optional MCP Streamable HTTP adapter
- `crates/kapsl-packaging/`: packaging: building `.aimod` packages, registry login, push and pull
- `crates/kapsl-retrieval/`: retrieval: the RAG store that prompts are augmented from, and the extensions whose connectors fill it
- `crates/kapsl-terminal/`: terminal presentation for the command line: ANSI styling, loading spinner, terminal detection
- `ui/`: embedded web dashboard assets
- `patches/`: active third-party patches used by this workspace

Shared Rust crates such as `kapsl-core`, `kapsl-backends`, `kapsl-llm`,
`kapsl-scheduler`, and `kapsl-communication` live in `kapsl-sdk`.

## Building

```bash
./scripts/build-with-embedded-ui.sh --release
```

The wrapper explicitly invalidates the dashboard embedding module before an
incremental build. Use it for deployment builds, especially after a source sync
that preserves timestamps (for example `rsync -a`). Plain `cargo build` remains
appropriate for normal local edits and clean builds.

## Runtime Release Artifacts

Standalone `kapsl` runtime installers are published by CI using:

- `.github/workflows/release-runtime-installers.yml`

Behavior:

- `workflow_dispatch`: builds and uploads runtime installer artifacts to the workflow run
- `release.published`: builds and attaches runtime installer artifacts to the GitHub Release

Installers are produced for Linux/macOS/Windows (`.deb`, `.pkg`, `.msi`) with SHA256 checksum files.

## Quick Start

### 1. Run the Runtime

Execute the CLI with an `.aimod` model package:

```bash
cargo run -p kapsl -- --model /path/to/model.aimod
```

You can also specify a custom socket path for the IPC server:

```bash
cargo run -p kapsl -- --model /path/to/model.aimod --socket /tmp/kapsl.sock
```

## Package Structure

A `.aimod` package is a `tar.gz` archive containing:

- `metadata.json`: Package manifest
- `model.onnx`: The model file (or other supported format)

### Example `metadata.json`

```json
{
  "project_name": "mnist-demo",
  "framework": "onnx",
  "version": "1.0.0",
  "created_at": "2023-10-27T10:00:00Z",
  "model_file": "mnist.onnx",
  "hardware_requirements": {
    "preferred_provider": "cpu",
    "fallback_providers": ["cuda"]
  }
}
```

## Supported Backends

- **CPU**: Default fallback, works everywhere.
- **CUDA**: For NVIDIA GPUs.
- **TensorRT**: Optimized inference on NVIDIA GPUs (requires `tensorrt` provider in metadata).

CUDA and TensorRT need Linux x86_64. macOS, Windows and Linux arm64 run models
on the CPU.
