# MCP Server

`kapsl-runtime` can expose a Model Context Protocol (MCP) Streamable HTTP
endpoint. Requests go through the same scheduler, memory-pressure policy, and
inference service as HTTP and native requests; the adapter does no backend
selection of its own.

MCP needs a build with the `mcp-server` feature and is off unless an MCP port
is given:

```bash
cargo build -p kapsl --features mcp-server
kapsl run model.aimod --mcp-port 9097
```

The endpoint is `http://127.0.0.1:9097/mcp`. It listens on the HTTP API's
`--http-bind` address with the same exposure rule: a non-loopback bind requires
`KAPSL_ALLOW_INSECURE_HTTP=1` and belongs behind a TLS-terminating reverse
proxy. The transport validates `Host` headers against DNS rebinding; add
reverse-proxy authorities with `KAPSL_MCP_ALLOWED_HOSTS` (comma-separated).

## Tools

- `kapsl_list_models` lists registered models that have a live replica pool.
- `kapsl_infer` takes a numeric `model_id` and a tensor or media inference
  envelope, as in the [HTTP API](http-api.md#inference).

A `session_id` in the `kapsl_infer` envelope is scoped to the credential that
authorized the request, as over HTTP and gRPC: the same API key and session ID
reach the same session from every protocol, and two keys never share one.
Without authentication, loopback clients share one local namespace.

## Authorization

Every MCP request needs the same credential as the HTTP inference routes
(`Authorization: Bearer <token>`, reader role, `api:read` scope). With
authentication disabled, only loopback clients are accepted. The shared auth
module issues the caller's principal (a hash of the credential, never the
credential itself), which scopes sessions. See
[Authentication](authentication.md); completed requests are logged as
described in [Logging](logging.md).
