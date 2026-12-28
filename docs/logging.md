# Logging

The `kapsl` executable, for `run` and every other subcommand, installs one
process-wide `tracing` subscriber that also bridges `log` records. HTTP, gRPC,
MCP, native transports, scheduling, memory governance, and backend lifecycle
events all go through the same filter and formatter to stderr.

| Setting | Values |
|---------|--------|
| `KAPSL_LOG_FORMAT` | `text` (default) or `json` (one JSON object per event). In JSON mode the startup banner and progress spinners are logged as events instead of terminal text |
| `RUST_LOG` | Levels and targets (default `warn`) |

Invalid values fail startup. Use your process supervisor or log collector for
retention and rotation.

## Access and authorization records

```bash
KAPSL_LOG_FORMAT=json \
RUST_LOG=warn,kapsl::access=info,kapsl::authorization=debug \
kapsl run model.aimod 2>>kapsl.jsonl
```

- `kapsl::access` (info): one record per completed HTTP or MCP request with
  `protocol`, `method`, `status`, and `elapsed_us`; for gRPC, the method, gRPC
  status, and elapsed time through stream end ([gRPC](grpc.md)). Paths, query
  strings, headers, credentials, and bodies are never logged.
- `kapsl::authorization` (debug): each policy evaluation with the required
  role, scope, and outcome. Native-transport evaluations carry
  `transport="native"`. Warp can evaluate several role groups while choosing an
  HTTP route, so count requests from the access records, not these.

These records are diagnostics, not a durable or tamper-resistant audit store.

## Managed backend output

The stdout and stderr of managed vLLM and SGLang processes are drained in
bounded 8 KiB chunks, including unterminated lines, and appended raw to the
per-model `vllm.log` or `sglang.log` (created owner-only on Unix). To also send
them to the central log:

```bash
RUST_LOG=warn,kapsl::backend_output=debug KAPSL_LOG_FORMAT=json kapsl run model.aimod
```

Records carry `backend`, `stream`, and `output`. This is raw backend text and
may contain model inputs or credentials the backend printed, as may debug and
trace logs of dependencies; enable it only where that is acceptable.

## Request timing

For timing inside the engine and its native backend packs, see
[Native request diagnosis](development/native-request-profiling.md). It is a
diagnosis tool for people who work on Kapsl, and is off by default.
