# Web Dashboard

The runtime serves a browser dashboard on the HTTP port,
`http://127.0.0.1:9095/` by default. While authentication is disabled it opens
without a sign-in for loopback clients. Otherwise it asks for an API key or
role token, which the browser keeps in local storage until you sign out.

## Views

**Dashboard**

- Start Model: a model path on the server (with a file browser and recent
  paths), an optional model ID, topology (data, tensor, pipeline parallel, or
  mixed), and tensor-parallel degree.
- Hardware: CPU, memory, GPUs, and execution providers.
- Remote Artifacts: list, push, and pull registry models. The registry URL is
  optional and stored in the browser.
- Running Models: each model's status, with a details window that includes its
  auto-scaling policy, and stop and remove actions.

**System**: live charts of runtime RSS, memory-authority model memory, GPU
utilization and memory, throughput, active inferences, and queue depth; the
Model Memory Share chart (replicas rolled up to their model); and process
details from `/api/system/stats` (PID, pressure state, process and system
memory, authority use and headroom, GPU and co-tenant GPU memory).

**Extensions**: search the marketplace (optionally another marketplace URL),
install, configure, launch, and sync installed connectors per workspace, tenant,
and source. **Install Local** installs from a server directory and appears only
for admin sessions that turn on the **Developer Features** toggle. See
[Extensions & RAG](extensions.md).

**Access Control**: the session token, auth status (enabled, users, active
keys, active admin keys), a role summary, users, and API keys. Managing users
and keys needs an admin session; see [Authentication](authentication.md).

Actions follow the same role rules as the [HTTP API](http-api.md#routes).

## Session modes

The status bar shows the session's role, mode, and scopes.

| Mode | Meaning |
|------|---------|
| `local-loopback` | Authentication disabled; the loopback client has admin access |
| `api-key` | Signed in with a user API key |
| `role-token` | Signed in with a role token (`KAPSL_API_TOKEN_*`) |

Prometheus metrics are served at `/metrics`; see
[HTTP API](http-api.md#get-metrics).
