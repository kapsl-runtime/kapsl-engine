# Logging

The `kapsl` executable, for `run` and every other subcommand, installs one
process-wide `tracing` subscriber that also bridges `log` records. HTTP, gRPC,
MCP, native transports, scheduling, memory governance, and backend lifecycle
events all go through the same filter and formatter to stderr.

| Setting | Values |
|---------|--------|
| `KAPSL_LOG_FORMAT` | `text` (default) or `json` (one JSON object per event). In JSON mode the startup banner and progress spinners are logged as events instead of terminal text |
| `RUST_LOG` | Levels and targets (default `warn`). When it is set, a text line also names the target of its event, for example `kapsl_engine_core::runtime::model`. JSON records always have `target` |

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

## Backend output

A backend that runs outside the Kapsl process (vLLM, SGLang, Transformers, and
any pack placed in a process or container of its own) writes its output to
files, not to the Kapsl log. Each replica has a directory for them,
`model-<id>-replica-<id>/`, in `<state-dir>/managed-packs/<Kapsl process ID>/`.
Without `--state-dir` it is in `kapsl-managed-packs-<Kapsl process ID>/` in the
system's temporary directory.

| File | Contents |
|------|----------|
| `adapter.log` | Standard error of the pack's adapter, the program Kapsl starts. A pack that runs no separate server has only this file |
| `vllm.log` or `sglang.log` | Output of the vLLM or SGLang server that the adapter starts |
| `kv-planner.log` | vLLM only: output of the KV planner, which runs before the server |

On Unix only the user Kapsl runs as can open them. Kapsl does not rotate or
delete them. With `info` logging it prints the path of `adapter.log` when it
starts an adapter.

To also send the adapter's output to the central log:

```bash
RUST_LOG=warn,kapsl::backend_output=debug KAPSL_LOG_FORMAT=json kapsl run model.aimod
```

Records carry `backend`, `stream`, and `output`. The output of the vLLM and
SGLang servers is never sent there; read it in their files. All of this is raw
backend text and may contain model inputs or credentials the backend printed,
as may debug and trace logs of dependencies; enable it only where that is
acceptable.

## Request timing

For timing inside the engine and its native backend packs, see
[Native request diagnosis](development/native-request-profiling.md). It is a
diagnosis tool for people who work on Kapsl, and is off by default.
