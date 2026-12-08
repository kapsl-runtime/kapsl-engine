# gRPC API

The gRPC listener needs a build with the optional `grpc-server` feature (the
installer builds do not enable it) and is off unless `--grpc-port` is given:

```sh
cargo build --locked -p kapsl --features grpc-server
RUST_LOG=info target/debug/kapsl run --grpc-port 9097 --model model.aimod
```

| Flag | Default |
|------|---------|
| `--grpc-port` | none (listener disabled) |
| `--grpc-bind` | `127.0.0.1` |
| `--grpc-max-message-bytes` | `16777216` (16 MiB), for requests and each response message |

The listener speaks plaintext HTTP/2. A non-loopback bind requires
`KAPSL_ALLOW_INSECURE_GRPC=1`; for external serving, terminate TLS at an
HTTP/2-capable reverse proxy that forwards plain gRPC (not gRPC-Web). Browser
clients can use the HTTP API's Server-Sent Events instead.

## Services

- KServe V2: health, metadata, and unary `ModelInfer`.
- `kapsl.v1.KapslInference`: `ListModels`, and `InferStream`, which takes one
  inference request and returns typed response packets until EOF or a gRPC
  error.

Tensor datatypes are FP16, FP32, FP64, INT32, INT64, UINT8, and scalar UTF-8
BYTES. Only single-output models are supported. Unknown versions, unsupported
types or options, and malformed tensors are rejected. Triton's bidirectional
streaming and management extensions are not implemented.

The protobuf schemas, generated clients, and reusable server are in the SDK
crate `kapsl-grpc` (0.4.0 from crates.io); see the SDK's `docs/grpc.md` and
proto files for client generation and parameters. The engine side,
`crates/kapsl-cli/src/transport/grpc.rs`, supplies model and replica-pool
discovery, the shared inference service (scheduler and memory-pressure policy),
authorization, and supervised shutdown.

## Authorization and logging

Send `authorization: Bearer <token>` metadata with a role token or API key.
Every RPC needs reader access and the `api:read` scope; with authentication
disabled, only loopback peers are accepted. Revocation, expiry, role, and scope
changes apply to the next RPC on an existing connection, while an active stream
keeps its admission until it ends. Session IDs are scoped to the caller's
principal, as over HTTP and MCP. See [Authentication](authentication.md).

`RUST_LOG=kapsl::access=info` logs one record per completed handler with the
method, gRPC status, and elapsed time (through stream end). Credentials, tensor
data, model names, and request and session IDs are never logged, and backend
error details are not returned to clients. See [Logging](logging.md).

## Python SDK

Python `kapsl-sdk` 0.2.0 and later include `KapslGrpcClient` and
`AsyncKapslGrpcClient` behind the `grpc` extra: discovery, unary inference,
typed server streaming, deadlines, and cancellation, without generating protos
yourself. Point them at the gRPC port.

The same SDK versions speak the engine's native transports (`kapsl-communication`
0.6.1): request envelope version 1 (`KIRQ`) and shared-memory protocol version
3. Older encodings are rejected before any metadata is decoded. Native TCP
authentication is described in
[Authentication](authentication.md#native-transports); the SDK's
`docs/python-sdk-0.2.md` has the version matrix and streaming examples.
