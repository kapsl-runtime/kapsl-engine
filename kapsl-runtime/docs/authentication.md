# Authentication

`kapsl-runtime` supports role-based access control. Protected `/api` endpoints,
`/metrics`, gRPC, MCP and the native transports use one engine-owned
authorization module. The public `/api/auth/login` route validates credentials
through that same module.

The shared policy enforces roles, API-key scopes, expiry, revocation, suspended
users, and the authentication-disabled loopback fallback. Adapters supply the
credential and actual socket peer address; forwarded address headers do not
establish local trust. Policy changes apply to subsequent requests without a
restart. No backend implements this policy.

## Roles

| Role | Inference | Model management | Admin operations |
|------|-----------|-----------------|-----------------|
| `reader` | Yes | No | No |
| `writer` | Yes | Extensions, RAG sync | No |
| `admin` | Yes | Yes (all) | Yes (auth, metrics) |

## Enabling authentication

By default, the runtime only accepts connections from loopback (`127.0.0.1` / `::1`). To enable token-based auth for remote access:

### Option 1 — Environment variables (recommended for production)

Set tokens before starting the runtime:

```bash
export KAPSL_API_TOKEN_ADMIN="your-admin-secret"
export KAPSL_API_TOKEN_WRITER="your-writer-secret"
export KAPSL_API_TOKEN_READER="your-reader-secret"

kapsl --model model.aimod
```

### Option 2 — CLI flag at startup

```bash
kapsl --model model.aimod --admin-token "your-admin-secret"
```

### Option 3 — Auth store (persistent, managed via API)

The runtime stores users and API keys in `~/.kapsl/auth-store.json` (override with `KAPSL_AUTH_STORE_PATH`). Manage them via the web dashboard or the API (see below).

## Using a token in requests

### HTTP API

```bash
curl http://127.0.0.1:9095/api/models \
  -H "Authorization: Bearer your-token"
```

### MCP server

When the runtime is built with `--features mcp-server` and started with
`--mcp-port`, the Streamable HTTP endpoint uses the same bearer credentials.
All currently exposed MCP tools require reader access and `api:read` scope.
Inference session IDs are scoped to the authorizing credential, so a key sees
the same sessions over MCP as over HTTP and gRPC.

### kapsl-sdk (Python)

```python
from kapsl_sdk import KapslClient

client = KapslClient("tcp://127.0.0.1:9096", api_token="your-token")
```

The SDK attaches the token to every inference request automatically.

### Native transports

The native transports are the Unix socket or Windows named pipe, shared memory,
their hybrid, and native TCP. The transport server asks the engine's auth
module about every request before it is dispatched, protocol-native OpenAI
requests included. The module decides from the request's credential and peer:

| Peer | `KAPSL_TCP_AUTH_TOKEN` | Admitted |
|------|------------------------|----------|
| Unix socket, named pipe, shared memory | not used | always; the operating system's permissions decide who can connect |
| TCP | set | that token, or an API token or key with reader access and `api:read` scope |
| TCP | not set | as the HTTP API: an API token or key with reader access and `api:read` scope; while API authentication is disabled, any loopback client |

Native TCP on loopback is therefore open only while API authentication is
disabled. Once a role token or an active API key exists, a loopback client
must send one too (the Python SDK's `api_token`), exactly as over HTTP and
gRPC. Earlier releases admitted every local process on loopback native TCP
regardless of API authentication.

Without `KAPSL_TCP_AUTH_TOKEN` the TCP listener only binds loopback: a
non-loopback bind is refused at startup unless the token is nonempty. Raw TCP
is plaintext, so carry it over a trusted network or a TLS tunnel.

A native request is served as the principal of the credential it presented,
and as the local principal when it presented none. Its session IDs are scoped
to that principal, so a client that sends its API key sees the same sessions
over a native transport as over HTTP, gRPC and MCP, and nobody else's. A
credential presented on a Unix socket, named pipe or shared memory never
refuses the request, because the peer is already admitted. It selects the
session namespace, and when it is an API credential with reader access it also
decides the request's priority as it would over HTTP (see
[Choosing the latency-critical queue](#choosing-the-latency-critical-queue)).
The dedicated `KAPSL_TCP_AUTH_TOKEN` is shared by everyone who holds it, so it
neither raises priority nor gets a latency budget of its own.

Authorization evaluations and completed HTTP/MCP requests use the shared
logging pipeline. See [Logging](logging.md) for filtering and JSON output.

## Choosing the latency-critical queue

Requests go to a latency-critical or a throughput scheduler queue (see
[Request priority](../../docs/openai-compatible-api.md#request-priority)). Any
client may put its request in the throughput queue (`metadata.priority: 1`,
`X-Kapsl-Priority: throughput`). Asking for the latency-critical queue
(`metadata.priority: 0`, `X-Kapsl-Priority: latency`, native priority `0`)
counts only for:

- an admin role token, or an API key with admin access;
- an API key with the `priority:latency` scope (or the `*` wildcard);
- a loopback client while API authentication is disabled.

For everyone else the runtime decides the queue from the request itself, as if
no priority had been sent. The `priority:latency` scope grants no API access
on its own; give the key `read` as well:

```bash
curl -X POST http://127.0.0.1:9095/api/auth/access/users/{user_id}/keys \
  -H "Authorization: Bearer <admin-token>" \
  -H "Content-Type: application/json" \
  -d '{"name": "interactive-frontend", "scopes": ["read", "priority:latency"]}'
```

Each client that sends its own API key or role token may have at most
`KAPSL_LATENCY_SLOTS_PER_CALLER` latency-critical requests in flight across all
models (default 16, `0` for no limit), whoever chose the queue. Its further
requests are served as throughput until one finishes; a stream holds its slot
until it ends or the client disconnects. Requests without a credential of
their own (API authentication disabled, local native clients without an API
credential, the shared `KAPSL_TCP_AUTH_TOKEN`) have no such limit.

## Managing users and API keys

The auth management API requires an admin token.

### List users

```bash
curl http://127.0.0.1:9095/api/auth/access/users \
  -H "Authorization: Bearer <admin-token>"
```

### Create a user

```bash
curl -X POST http://127.0.0.1:9095/api/auth/access/users \
  -H "Authorization: Bearer <admin-token>" \
  -H "Content-Type: application/json" \
  -d '{"username": "alice", "role": "reader"}'
```

### Create an API key for a user

```bash
curl -X POST http://127.0.0.1:9095/api/auth/access/users/{user_id}/keys \
  -H "Authorization: Bearer <admin-token>" \
  -H "Content-Type: application/json" \
  -d '{"name": "my-service-key", "role": "reader"}'
```

The response includes the generated key. Store it securely — it cannot be retrieved again.

### Revoke an API key

```bash
curl -X POST http://127.0.0.1:9095/api/auth/access/keys/{key_id}/revoke \
  -H "Authorization: Bearer <admin-token>"
```

## Auth status

```bash
curl http://127.0.0.1:9095/api/auth/access/status \
  -H "Authorization: Bearer <admin-token>"
```

Returns a summary: auth enabled/disabled, number of users, and role-token configuration.

## Local (unauthenticated) mode

When no auth tokens are configured, the runtime runs in loopback-only mode. All `/api` endpoints accept connections from `127.0.0.1` / `::1` without a token. This is the default for local development.

The web dashboard detects this and authenticates automatically when accessed from the local machine.

## Security recommendations

- Do not expose the HTTP port to the internet without TLS and authentication
- Use `KAPSL_ALLOW_INSECURE_HTTP=1` only when behind a TLS-terminating reverse proxy
- Prefer per-user API keys over role tokens in production
- Rotate keys by creating a replacement, updating your services, then revoking the old key
