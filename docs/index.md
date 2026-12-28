# Kapsl documentation

`kapsl-runtime` is an AI model inference server written in Rust. It loads
`.aimod` model packages (ONNX, GGUF, or SafeTensors weights) and serves them
over native transports (Unix socket or Windows named pipe, TCP, shared memory,
and their hybrid), an HTTP API with OpenAI-compatible routes, a web dashboard,
and Prometheus metrics. gRPC and MCP listeners are optional build features.
Raw PyTorch and TensorFlow weights are rejected; export them to a supported
format first ([Model Packaging](model-packaging.md)).

## Backends

| Backend | Hardware | Used for |
|---------|----------|----------|
| ONNX Runtime (signed pack) | CPU everywhere; NVIDIA CUDA and TensorRT 10 on Linux x86_64 | ONNX models |
| llama.cpp (signed pack) | CPU everywhere; NVIDIA CUDA on Linux x86_64 | GGUF generation and pooled tasks (embed, rerank, classify) |
| Managed vLLM | NVIDIA GPU, Linux | SafeTensors causal-LM generation |
| Managed SGLang | NVIDIA GPU, Linux | The same, only when the package asks for `sglang` |
| Transformers (managed pack, since 0.3.4) | CPU or one NVIDIA GPU, Linux x86_64 | SafeTensors embedding, classification and rerank models, run with PyTorch |

## Start here

| Page | Description |
|------|-------------|
| [CLI Quickstart](kapsl-cli-quickstart.md) | Install Kapsl and run a first model |
| [CLI User Guide](kapsl-cli-user-guide.md) | Every `kapsl` command and its options |
| [Model Packaging](model-packaging.md) | Build `.aimod` packages, registry, serving-backend policy |

## Run and operate

| Page | Description |
|------|-------------|
| [Deployment](deployment.md) | Install, build, and run the runtime |
| [Configuration](configuration.md) | CLI flags, environment variables, memory and backend settings |
| [Lazy Backend Packs](backend-packs.md) | Signed backend packs, cache, and offline bundles |
| [Authentication](authentication.md) | Roles, API keys, native-transport and priority rules |
| [Web Dashboard](web-dashboard.md) | The browser interface |
| [Logging](logging.md) | Log format, access and authorization records |

## APIs

| Page | Description |
|------|-------------|
| [OpenAI-compatible API](openai-compatible-api.md) | `/v1` chat completions, responses, embeddings, rerank, models |
| [HTTP API](http-api.md) | REST routes, inference payloads, metrics |
| [gRPC](grpc.md) | Optional KServe V2 and streaming gRPC listener |
| [MCP](mcp.md) | Optional Model Context Protocol endpoint |
| [Extensions & RAG](extensions.md) | Connectors and retrieval-augmented inference |

## Design

How GPU memory works inside Kapsl, for readers who want the reasons behind it.

| Page | Description |
|------|-------------|
| [GPU memory pool](design/gpu-memory-pool.md) | One pool per device over several kinds of GPU memory |
| [Memory release levels](design/memory-release-levels.md) | What Kapsl frees, and in which order, when memory is short |
| [Managed vLLM memory and bridge](design/vllm-memory-and-bridge.md) | How vLLM takes its KV memory from Kapsl |
| [SGLang shared pool](design/sglang-shared-pool.md) | How SGLang takes its KV memory from Kapsl |

## Development

For people who work on Kapsl or its backend packs.

| Page | Description |
|------|-------------|
| [Native request diagnosis](development/native-request-profiling.md) | Per-request timing inside the engine and native packs |
| [Native host tests](development/native-host-tests.md) | Black-box tests of the native-pack host |
| [Backend pack checksums](development/backend-pack-checksums.md) | How the files of an installed pack are verified |

For architecture and internals, see
[FULL_DOCUMENTATION.md](../kapsl-runtime/FULL_DOCUMENTATION.md) and
[DEVELOPER_GUIDE.md](../kapsl-runtime/DEVELOPER_GUIDE.md).
