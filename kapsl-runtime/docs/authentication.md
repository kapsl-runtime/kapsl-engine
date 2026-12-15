# Authentication

Protected `/api` routes, `/metrics`, gRPC, MCP, and the native transports use
one authorization module (crate `kapsl-auth`), and `POST /api/auth/login`
checks credentials through it. It enforces roles, API-key scopes, expiry,
revocation, suspended users, and the loopback fallback while authentication is
disabled. Adapters pass it the credential and the real socket peer; forwarded
address headers never establish local trust. Changes apply to the next request
without a restart.

## Roles

| Role | Inference and reads | Extensions and RAG sync | Model management, packaging, access control, metrics |
|------|---------------------|-------------------------|------------------------------------------------------|
| `reader` | Yes | No | No |
| `writer` | Yes | Yes | No |
| `admin` | Yes | Yes | Yes |

[HTTP API](http-api.md#routes) lists the role each route needs.

## Enabling authentication

Authentication is off until a role token is configured or an API key is
active. While it is off, `/api` routes, gRPC, MCP, and native TCP accept only
loopback clients (`127.0.0.1`, `::1`) without a token, and the dashboard opens
without a sign-in on the local machine.

Role tokens come from the environment:

```bash
export KAPSL_API_TOKEN_ADMIN="$(openssl rand -hex 32)"
export KAPSL_API_TOKEN_WRITER="$(openssl rand -hex 32)"
export KAPSL_API_TOKEN_READER="$(openssl rand -hex 32)"
kapsl run model.aimod
```

`POST /api/auth/roles` replaces them in memory until the next restart; the
body is `{"reader_token": ..., "writer_token": ..., "admin_token": ...}`, and
`admin_token` is required whenever any token is set. `GET /api/auth/roles`
reports which ones are configured, never their values.

Users and API keys live in the auth store, `~/.kapsl/auth-store.json` by
default (`KAPSL_AUTH_STORE_PATH`, or `auth-store.json` under `--state-dir`).
Manage them from the dashboard's Access Control view or the API below. Creating
the first active key turns authentication on.

## Using a credential

HTTP and MCP take `Authorization: Bearer <token>`; gRPC takes the same value
as `authorization` metadata:

```bash
curl http://127.0.0.1:9095/api/models -H "Authorization: Bearer <token>"
```

The Python SDK sends its `api_token` with every request:

```python
from kapsl_sdk import KapslClient

client = KapslClient("tcp://127.0.0.1:9096", api_token="<token>")
```

Every exposed MCP tool and gRPC RPC needs reader access and the `api:read`
scope; see [MCP](mcp.md) and [gRPC](grpc.md). Session IDs are scoped to the
credential, so a key sees the same sessions over HTTP, gRPC, MCP, and the
native transports, and no one else's.

### Native transports

The native transports are the Unix socket or Windows named pipe, shared
memory, their hybrid, and native TCP. The transport server asks the auth module
about every request before dispatch, protocol-native OpenAI requests included:

| Peer | `KAPSL_TCP_AUTH_TOKEN` | Admitted |
|------|------------------------|----------|
| Unix socket, named pipe, shared memory | not used | always; operating-system permissions decide who can connect |
| TCP | set | that token, or an API token or key with reader access and `api:read` scope |
| TCP | not set | as the HTTP API: an API token or key with reader access and `api:read` scope; while API authentication is disabled, any loopback client |

So loopback native TCP is open only while API authentication is disabled; once
a role token or active key exists, local clients must send one too (the Python
SDK's `api_token`). Without `KAPSL_TCP_AUTH_TOKEN`, a non-loopback `--bind` is
refused at startup. Raw TCP is plaintext: use a trusted network or a TLS
tunnel.

A native request runs as the principal of the credential it presented, or as
the local principal when it presented none, and its session IDs are scoped to
that principal. A credential sent over a Unix socket, named pipe, or shared
memory never causes a refusal, because the peer is already admitted; it picks
the session namespace and, for an API credential with reader access, the
request's priority as over HTTP (see
[Choosing the latency-critical queue](#choosing-the-latency-critical-queue)).
`KAPSL_TCP_AUTH_TOKEN` is shared by everyone who holds it, so it neither raises
priority nor gets its own latency budget.

Authorization evaluations and completed requests are logged through the shared
pipeline; see [Logging](logging.md).

## Choosing the latency-critical queue

Requests go to a latency-critical or a throughput scheduler queue (see
[Request priority](../../docs/openai-compatible-api.md#request-priority)). Any
client may choose the throughput queue (`metadata.priority: 1`,
`X-Kapsl-Priority: throughput`). Asking for the latency-critical queue
(`metadata.priority: 0`, `X-Kapsl-Priority: latency`, native priority `0`)
counts only for:

- an admin role token, or an API key with admin access;
- an API key with the `priority:latency` scope (or the `*` wildcard);
- a loopback client while API authentication is disabled.

For everyone else the runtime decides from the request itself, as if no
priority had been sent. `priority:latency` grants no API access on its own, so
give the key `read` as well:

```bash
curl -X POST http://127.0.0.1:9095/api/auth/access/users/{user_id}/keys \
  -H "Authorization: Bearer <admin-token>" \
  -H "Content-Type: application/json" \
  -d '{"name": "interactive-frontend", "scopes": ["read", "priority:latency"]}'
```

Each client that sends its own API key or role token may have at most
`KAPSL_LATENCY_SLOTS_PER_CALLER` latency-critical requests in flight across all
models (default 16, `0` for no limit), whoever chose the queue. Further
requests are served as throughput until one finishes; a stream holds its slot
until it ends or the client disconnects. Requests without a credential of
their own (authentication disabled, local native clients without an API
credential, the shared `KAPSL_TCP_AUTH_TOKEN`) have no limit.

## Managing users and API keys

These routes need the admin role. Create a user (`role` is `reader`, `writer`,
or `admin`; optional `display_name` and `status`, `active` or `suspended`):

```bash
curl -X POST http://127.0.0.1:9095/api/auth/access/users \
  -H "Authorization: Bearer <admin-token>" \
  -H "Content-Type: application/json" \
  -d '{"username": "alice", "role": "reader"}'
```

Create a key for that user. The key has the user's role; optional `scopes`
narrow it (`read`, `write`, `admin` or their `api:` forms, `api:*`,
`priority:latency`, `*`; none means the role's full access) and `expires_in_days` sets an expiry:

```bash
curl -X POST http://127.0.0.1:9095/api/auth/access/users/{user_id}/keys \
  -H "Authorization: Bearer <admin-token>" \
  -H "Content-Type: application/json" \
  -d '{"name": "my-service-key", "expires_in_days": 90}'
```

The response holds the key once, in `raw_key`; it cannot be read again.

| Route | Purpose |
|-------|---------|
| `GET /api/auth/access/users` | List users |
| `PATCH /api/auth/access/users/{user_id}` | Change `display_name`, `role`, or `status` |
| `GET /api/auth/access/keys?user_id=` | List keys (prefix, scopes, last use, expiry, revocation) |
| `POST /api/auth/access/keys/{key_id}/revoke` | Revoke a key |
| `GET /api/auth/access/roles` | Users and active keys per role |
| `GET /api/auth/access/status` | `auth_enabled`, `role_token_auth_enabled`, `store_path`, and user and key counts |

## Security recommendations

- Do not expose the HTTP port without TLS and authentication. Set
  `KAPSL_ALLOW_INSECURE_HTTP=1` only behind a TLS-terminating reverse proxy.
- Prefer per-user API keys over shared role tokens.
- Rotate a key by creating its replacement, updating your services, then
  revoking the old one.
