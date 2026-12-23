# kapsl-runtime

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
| Native | NVIDIA GPU, builds with the `native` feature | SafeTensors |

## Pages

| Page | Description |
|------|-------------|
| [Deployment](deployment.md) | Install, build, and run the runtime |
| [Configuration](configuration.md) | CLI flags, environment variables, memory and backend settings |
| [Model Packaging](model-packaging.md) | Build `.aimod` packages, registry, serving-backend policy |
| [Lazy Backend Packs](backend-packs.md) | Signed backend packs, cache, and offline bundles |
| [HTTP API](http-api.md) | REST routes, inference payloads, metrics |
| [OpenAI-compatible API](../../docs/openai-compatible-api.md) | `/v1` chat completions, responses, embeddings, rerank, models |
| [Authentication](authentication.md) | Roles, API keys, native-transport and priority rules |
| [gRPC](grpc.md) | Optional KServe V2 and streaming gRPC listener |
| [MCP](mcp.md) | Optional Model Context Protocol endpoint |
| [Extensions & RAG](extensions.md) | Connectors and retrieval-augmented inference |
| [Web Dashboard](web-dashboard.md) | The browser interface |
| [Logging](logging.md) | Log format, access and authorization records |
| [Native host tests](native-host-tests.md) | Black-box tests of the native-pack host |

For architecture and internals, see [FULL_DOCUMENTATION.md](../FULL_DOCUMENTATION.md)
and [DEVELOPER_GUIDE.md](../DEVELOPER_GUIDE.md).
