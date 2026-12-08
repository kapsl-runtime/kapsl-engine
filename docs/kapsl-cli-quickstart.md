# Kapsl CLI Quickstart

`kapsl` is the command-line tool for packaging and serving AI models with Kapsl Runtime.

Use it to:

- run `.aimod` model packages
- add models to a running runtime without restarting
- list models loaded in a running runtime
- remove models from a running runtime
- build `.aimod` packages from model files
- push/pull packages from a remote backend

## Install

Pre-built binary:

```bash
curl -fsSL https://downloads.kapsl.net/install.sh | sh
```

From source:

```bash
cd kapsl-runtime
cargo build --release -p kapsl
```

Run with Cargo in dev:

```bash
cargo run -p kapsl -- --help
```

## 60-Second Start

Package a GGUF model you already have and serve it:

```bash
# 1) Build an .aimod package from the model file
kapsl build ./qwen2.5-7b-instruct-q4_k_m.gguf --output ./qwen.aimod

# 2) Start the runtime (any required lazy pack is installed automatically)
kapsl run ./qwen.aimod
```

Then talk to it with any OpenAI client — no Kapsl-specific code:

```bash
curl http://127.0.0.1:9095/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"Say hello in five words."}]}'
```

`GET /v1/models` lists the names you can put in that `model` field.

Runtime endpoints (defaults):

- OpenAI-compatible API: `http://127.0.0.1:9095/v1` — see
  [OpenAI-Compatible API](./openai-compatible-api.md)
- Native API: `http://127.0.0.1:9095/api`
- Metrics: `http://127.0.0.1:9095/metrics`

### Non-LLM start

For a non-LLM smoke test from a source checkout:

```bash
cd kapsl-runtime
./scripts/packages/mnist/create_package.sh
cargo run -p kapsl -- --model models/mnist/mnist.aimod
```

## Core Commands

Run model package:

```bash
kapsl run ./model.aimod
```

Prepare the same model for a no-network machine:

```bash
kapsl bundle ./model.aimod --output ./model.kapsl-bundle
kapsl run ./model.kapsl-bundle
```

`--model ./model.aimod` remains supported for existing scripts.

Add a model to an already-running runtime (no restart needed):

```bash
kapsl add-model --model ./model.aimod
```

Add to a specific port or authenticated runtime:

```bash
kapsl add-model --model ./model.aimod --http-port 9100 --auth-token "$KAPSL_API_TOKEN_ADMIN"
```

List loaded models:

```bash
kapsl list
```

Target another runtime or print the complete API response:

```bash
kapsl list --http-url http://192.168.1.10:9095 --auth-token "$KAPSL_API_TOKEN_READER"
kapsl list --json
```

Chat with a loaded model to try it out, or answer one prompt and exit:

```bash
kapsl chat qwen3-4b
kapsl chat qwen3-4b "Why is the sky blue?"
```

`/help` lists the session commands, and Ctrl+C stops a reply.

Try an embedding, rerank or classification model the same way:

```bash
kapsl try bge-small "a cat" "a kitten" "a car"
kapsl try bge-reranker --query "what is a panda?" "hi" "The giant panda is a bear."
```

Remove a loaded model by the ID shown in `kapsl list`:

```bash
kapsl remove-model 2
```

For an authenticated or remote runtime:

```bash
kapsl remove-model 2 --http-url http://192.168.1.10:9095 --auth-token "$KAPSL_API_TOKEN_ADMIN"
```

This unloads the model and unregisters its replicas. It does not delete the
`.aimod` package from disk.

Build package from model file:

```bash
kapsl build ./model.onnx --output ./model.aimod
```

Build from context directory:

```bash
kapsl build ./models/my-model-context
```

Or from inside the context directory:

```bash
cd ./models/my-model-context
kapsl build
```

Push package:

```bash
kapsl push alice/model:prod ./model.aimod
```

Authenticated push:

```bash
kapsl login --remote-url https://your-registry.example.com/v1
kapsl push alice/model:prod ./model.aimod --remote-url https://your-registry.example.com/v1
```

After first successful login, `kapsl login` reuses the last remote URL automatically.

Headless/SSH login (no localhost callback required):

```bash
kapsl login --remote-url https://your-registry.example.com/v1 --device-code
```

In SSH sessions, plain `kapsl login` automatically prefers device-code flow (GitHub).

If no token is available, `kapsl push`/`kapsl pull` will automatically open browser login on a 401 response and retry once.

Or from inside a directory with a single `.aimod` file:

```bash
cd ./models/mnist
kapsl push alice/mnist:prod
```

Pull a model from the official Kapsl library (the repo defaults to `kapsl` and the label to
`latest`):

```bash
kapsl pull qwen3-4b --destination-dir ./models
```

Pull package:

```bash
kapsl pull alice/model:prod --destination-dir ./models
```

Authenticated pull:

```bash
kapsl pull alice/model:prod --destination-dir ./models --remote-url https://your-registry.example.com/v1
```

Or pull into the current directory:

```bash
cd ./models
kapsl pull alice/model:prod
```

## Most Useful Flags

- `--transport <socket|tcp|shm|hybrid|auto>`
- `--kv-control-socket <absolute-path>` (optional external KV participant control plane)
- `--kv-control-lease-ttl-ms <milliseconds>` (default: `30000`)
- `--http-bind <ip>`
- `--metrics-port <port>`
- `--state-dir <dir>`
- `--performance-profile <standard|balanced|throughput|latency>`

`hybrid` is the same-host Unix socket + SHM mode. It does not expose TCP.
Non-loopback `tcp` requires `KAPSL_TCP_AUTH_TOKEN` and should be carried over a
trusted network or TLS tunnel because the native protocol is plaintext.

Example:

```bash
kapsl run \
  --model ./model.aimod \
  --transport hybrid \
  --performance-profile balanced
```

## Typical Team Workflow

Producer machine:

```bash
kapsl login --remote-url https://your-registry.example.com/v1
kapsl build ./model.onnx --output ./model.aimod
kapsl push alice/model:prod ./model.aimod --remote-url https://your-registry.example.com/v1
```

Consumer machine:

```bash
kapsl login --remote-url https://your-registry.example.com/v1
kapsl pull alice/model:prod --destination-dir ./models --remote-url https://your-registry.example.com/v1
kapsl run --model ./models/model.aimod
```

## Authentication (API)

When API auth is enabled, calls to `/api/*` and `/metrics` must include a bearer token.

Common env vars:

- `KAPSL_API_TOKEN_READER`
- `KAPSL_API_TOKEN_WRITER`
- `KAPSL_API_TOKEN_ADMIN`

The commands that call a running runtime (`list`, `chat`, `add-model`,
`remove-model`, `extension install`) read the same variables when
`--auth-token` is not given. Each sends the least-privileged token that is
enough for it: `list` and `chat` the reader token (else writer, else admin),
`extension install` the writer token (else admin), `add-model` and
`remove-model` the admin token. So in the shell that started `kapsl run` they
need no flag:

```bash
export KAPSL_API_TOKEN_READER="reader-token"
export KAPSL_API_TOKEN_ADMIN="admin-token"
kapsl run ./model.aimod &

kapsl list              # sends the reader token
kapsl chat              # sends the reader token
kapsl try               # sends the reader token
kapsl remove-model 2    # sends the admin token
```

Setting any of these variables in a shell also turns API authentication on for
a runtime started from that shell.

Calling the API directly:

```bash
export KAPSL_API_TOKEN_ADMIN="your-token"

curl http://127.0.0.1:9095/api/models \
  -H "Authorization: Bearer $KAPSL_API_TOKEN_ADMIN"
```

If auth is disabled, API is loopback-only by default.

## Extensions

Install an extension from Kapsl Hub into a running local engine:

```bash
kapsl extension install connector.echo
```

If runtime API authentication is enabled:

```bash
kapsl extension install connector.echo --auth-token "$KAPSL_API_TOKEN_ADMIN"
```

The runtime API remains available for the rest of the extension lifecycle.

List installed extensions:

```bash
curl http://127.0.0.1:9095/api/extensions \
  -H "Authorization: Bearer $KAPSL_API_TOKEN_ADMIN"
```

Install from local directory:

```bash
curl -X POST http://127.0.0.1:9095/api/extensions/install \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $KAPSL_API_TOKEN_ADMIN" \
  -d '{"path":"./extensions/my-extension"}'
```

Set workspace config:

```bash
curl -X POST http://127.0.0.1:9095/api/extensions/connector.echo/config \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $KAPSL_API_TOKEN_ADMIN" \
  -d '{"workspace_id":"default","config":{"api_key":"...","project":"..."}}'
```

Launch connector and sync data into local RAG index:

```bash
curl -X POST http://127.0.0.1:9095/api/extensions/connector.echo/launch \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $KAPSL_API_TOKEN_ADMIN" \
  -d '{"workspace_id":"default"}'

curl -X POST http://127.0.0.1:9095/api/extensions/connector.echo/sync \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $KAPSL_API_TOKEN_ADMIN" \
  -d '{"workspace_id":"default"}'
```

## Need Full Docs?

For complete command coverage and advanced options, see:

- `docs/kapsl-cli-user-guide.md`
