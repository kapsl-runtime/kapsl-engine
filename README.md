# Kapsl

**Run many AI models on one GPU, with on-demand memory**

Kapsl is a multi-model inference server written in Rust. It is a layer on top of inference backends like vLLM, SGLang, llama.cpp, ONNX Runtime or Transformers, governing, managing and dividing the GPU's memory between them. It also handles the routing of requests to the right model.

## Features

- **On-demand memory.** Models take GPU memory when their requests need it,
  instead of holding a fixed share, and give back what they no longer use. This
  covers the KV cache of vLLM, llama.cpp and SGLang
  ([under some conditions](docs/configuration.md#elastic-sglang-kv-pool)) models,
  and the working memory of ONNX models (since 0.3.4).
- **Model priorities.** Give each model a weight. When memory is short, Kapsl
  first takes back memory that models hold but do not use, then stops idle
  models, lowest weight first. It never takes memory from a model with a higher
  weight.
- **Memory check before loading.** A model that does not fit is refused. The
  error says how much memory was missing, and the other models keep running.
- **Idle unloading.** With `--idle-unload-seconds` and `--idle-reload`, Kapsl
  stops a model after a time without requests and loads it again when the next
  one arrives.
- **One API for every model.** Requests name the model they want, and existing
  OpenAI clients work.
- **Backends on first use.** Kapsl downloads the backend a model needs and
  verifies its signature before running it.
- **Backends in containers.** On Linux with Docker, vLLM, SGLang and
  Transformers can each run in a container of their own
  ([`--placement container`](docs/configuration.md#where-a-backend-runs), since
  0.3.4).
- **Dashboard and metrics.** A web dashboard and Prometheus metrics are built in.

[Releasing memory when it is short](docs/configuration.md#releasing-memory-when-it-is-short)
has the exact rules, and the
[GPU memory pool design](docs/design/gpu-memory-pool.md) explains how it works
inside.

## Quickstart

```bash
curl -fsSL https://downloads.kapsl.net/install.sh | sh   # Linux and macOS
kapsl pull qwen3-4b                                      # saves ./qwen3-4b.aimod
kapsl run ./qwen3-4b.aimod
```

On Windows, install with `irm https://downloads.kapsl.net/install.ps1 | iex` in
PowerShell. `kapsl pull` may open a browser login. The first run downloads and
verifies the backend the model needs, then serves on `http://127.0.0.1:9095`.
In another shell:

```bash
kapsl chat
```

Prefer Docker? See [Docker images](docs/deployment.md#docker-images).

To serve your own model, package it first: `kapsl build ./model.gguf --output ./model.aimod`.
The [CLI quickstart](docs/kapsl-cli-quickstart.md) goes on from here.

### Several models on one GPU

On Linux x86_64 with an NVIDIA GPU, install the CUDA build and name every model
you want to serve:

```bash
curl -fsSL https://downloads.kapsl.net/install-cuda.sh | sh
kapsl pull qwen3-4b
kapsl pull qwen2.5-coder-1.5b-instruct
kapsl run ./qwen3-4b.aimod ./qwen2.5-coder-1.5b-instruct.aimod
```

Both answer at the same address, and `model` picks one. Existing OpenAI clients
work once their base URL is `http://127.0.0.1:9095/v1`:

```bash
curl http://127.0.0.1:9095/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"qwen3-4b","messages":[{"role":"user","content":"Say hello in five words."}]}'
```

While they run:

```bash
kapsl list                              # each model, its backend and its memory
kapsl add-model --model ./other.aimod   # load one more without a restart
```

Models get the IDs 0, 1, 2 in the order you name them, and every model starts
with weight 1. To make the first one more important, give it a higher weight:

```bash
KAPSL_MODEL_PRIORITY_WEIGHTS=0=10 \
  kapsl run ./qwen3-4b.aimod ./qwen2.5-coder-1.5b-instruct.aimod
```

The same address also serves a web dashboard, the native [HTTP API](docs/http-api.md)
under `/api`, and Prometheus metrics at `/metrics`.

## What it runs, and where

| Backend | Models | Runs on |
|---------|--------|---------|
| vLLM | SafeTensors LLMs | NVIDIA GPU, Linux x86_64 |
| SGLang | SafeTensors LLMs, when you ask for it | NVIDIA GPU, Linux x86_64 |
| llama.cpp | GGUF: text generation, embedding, rerank, classification | CPU on every platform; NVIDIA GPU on Linux x86_64 for text generation |
| ONNX Runtime | ONNX | CPU on every platform; NVIDIA GPU (CUDA or TensorRT) on Linux x86_64 |
| Transformers (since 0.3.4) | SafeTensors embedding, rerank, classification | CPU or one NVIDIA GPU, Linux x86_64 |

The platforms are Linux on x86_64 and arm64, macOS on Apple silicon, and
Windows on x86_64. Linux needs glibc 2.34 and the libstdc++ of GCC 11 or newer:
Ubuntu 22.04, Debian 12, RHEL 9 and its rebuilds, or later. On a GPU the only
other requirement is the NVIDIA driver. It must support CUDA 13.0 for vLLM,
SGLang and Transformers, and CUDA 12 for the rest.

Good to know before you start:

- macOS and Windows run models on the CPU only.
- Memory that grows and shrinks covers models on one GPU. SGLang has it
  [under some conditions](docs/configuration.md#elastic-sglang-kv-pool). ONNX
  models that generate text or run on TensorRT share a pool that keeps its size
  while they run.

Backends are signed packs. Kapsl downloads the one a model needs on first use
and verifies its signature and checksum. For a machine without network access,
prepare one file on a connected machine:

```bash
kapsl bundle model.aimod --output model.kapsl-bundle
kapsl run model.kapsl-bundle   # on the offline machine
```

[Lazy Backend Packs](docs/backend-packs.md) covers how packs are chosen,
verified and cached.

## Documentation

- [CLI user guide](docs/kapsl-cli-user-guide.md): every command and option
- [Model packaging](docs/model-packaging.md): build `.aimod` packages
- [OpenAI-compatible API](docs/openai-compatible-api.md) and [HTTP API](docs/http-api.md)
- [Deployment](docs/deployment.md): installers, Docker images, running as a service
- [Configuration](docs/configuration.md): flags, environment variables, memory settings
- [Everything else](docs/index.md)

## Build from source

You need the platform's build tools and Rust `1.98.0`, which
`rust-toolchain.toml` pins. The oldest Rust the workspace supports is `1.92.0`.

```bash
cargo build --manifest-path kapsl-runtime/Cargo.toml -p kapsl
cargo run --manifest-path kapsl-runtime/Cargo.toml -p kapsl -- --help
cargo check --manifest-path kapsl-runtime/Cargo.toml --workspace
```

To work on `kapsl-engine` and `kapsl-sdk` together, use a local Cargo override
in your own checkout and do not commit local paths.

## Repository layout

This repository holds the `kapsl` command line and the server. Libraries that
other programs can use (client bindings, transports, schedulers, hardware
access) live in [`kapsl-sdk`](https://github.com/kapsl-runtime/kapsl-sdk), and
the adapters of the backend packs in
[`kapsl-integrations`](https://github.com/kapsl-runtime/kapsl-integrations).

The crates, in `kapsl-runtime/crates/`:

| Crate | What it does |
|-------|--------------|
| `kapsl-cli` | The `kapsl` command, process startup, and the gRPC, MCP and native transport adapters |
| `kapsl-engine-core` | The runtime: model lifecycle, memory admission and budgets, KV memory, serving |
| `kapsl-backend-host` | Signed backend packs: install and verify them, and run those that load into the engine (llama.cpp, ONNX Runtime); offline bundles |
| `kapsl-managed-host` | Backend packs that run as a program of their own, in a process or a container (vLLM, SGLang, Transformers) |
| `kapsl-docker` | The `docker` command line, for packs that run in a container (Linux) |
| `kapsl-http` | The HTTP adapter: REST and OpenAI-compatible API, and the web dashboard |
| `kapsl-auth` | Authentication and authorization, used by every protocol adapter |
| `kapsl-mcp` | The optional [MCP server](docs/mcp.md) |
| `kapsl-packaging` | Building `.aimod` packages; registry login, push and pull |
| `kapsl-retrieval` | Retrieval-augmented prompts, and the [extensions](https://github.com/kapsl-runtime/kapsl-extensions) that feed them |
| `kapsl-terminal` | Terminal output: styling, tables, questions, the loading spinner |

Next to them:

- `kapsl-runtime/ui/`: the web dashboard
- `kapsl-runtime/patches/`: patched third-party crates, used only by this workspace
- `installers/`: the scripts behind `downloads.kapsl.net`
- `docker/`: Dockerfiles of the CPU and CUDA images, and of the backend images
- `docs/`: the documentation, with design pages in `docs/design/`

## Releasing

For maintainers. `.github/workflows/release-runtime-installers.yml` builds the
installers (`.deb` for Linux, `.pkg` for macOS, `.msi` for Windows) and uploads
them to the GitHub release.

1. Publish a beta from the commit to release, and run the GPU tests on it by
   hand. No workflow uses a GPU.
2. Tag the commit and push the tag:

   ```bash
   git tag vX.Y.Z
   git push origin vX.Y.Z
   ```

`workflow_dispatch` runs the workflow without a tag, for tests.

macOS and Windows signing is optional: without the certificate secrets the
workflow builds unsigned installers. Backend packs are never published
unsigned. They need `KAPSL_BACKEND_SIGNING_KEY_B64` (an Ed25519 PEM private key
in base64) and `KAPSL_BACKEND_PUBLIC_KEYS` (one or more raw 32-byte public keys
in base64), which is built into every `kapsl` binary. The release job checks
that the pair matches before it signs or uploads `backend-index.json`.

## License

[Apache License 2.0](LICENSE)
