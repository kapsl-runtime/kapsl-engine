# Extensions & RAG

Extensions are connectors that sync documents from an external source into
the runtime's retrieval-augmented generation (RAG) store. Inference requests
can then ask for retrieved context to be added to their prompt.

```
Data source ──sync──▶ Connector (sidecar or Wasm) ──▶ RAG store ──retrieval──▶ Inference prompt
```

All extension routes need the `writer` role; RAG queries and inference need
`reader` ([routes](http-api.md#routes)). Storage locations and the marketplace
URL are in [Configuration](configuration.md#storage-registry-and-extensions).

## Install

```bash
# Search the marketplace (optional marketplace_url overrides the configured one)
curl "http://127.0.0.1:9095/api/extensions/marketplace?q=s3" \
  -H "Authorization: Bearer <writer-token>"

# Install from the marketplace
curl -X POST http://127.0.0.1:9095/api/extensions/install \
  -H "Authorization: Bearer <writer-token>" \
  -H "Content-Type: application/json" \
  -d '{"extension_id": "connector.s3"}'

# Install from a local directory
curl -X POST http://127.0.0.1:9095/api/extensions/install \
  -H "Authorization: Bearer <writer-token>" \
  -H "Content-Type: application/json" \
  -d '{"path": "/path/to/extension-dir"}'
```

The install body takes `extension_id` (with an optional `marketplace_url`) or
`path`. Marketplace archives are checked against the catalog's SHA-256 pin. In
the dashboard, local installs sit behind the admin-only **Developer Features**
toggle.

`GET /api/extensions` lists installed extensions, and
`POST /api/extensions/:id/uninstall` removes one.

## Configure, launch, and sync

Configuration is stored per workspace. A connector must be configured, then
launched for that workspace, before it can sync:

```bash
curl -X POST http://127.0.0.1:9095/api/extensions/connector.s3/config \
  -H "Authorization: Bearer <writer-token>" \
  -H "Content-Type: application/json" \
  -d '{"workspace_id": "my-workspace", "config": {"bucket": "my-bucket", "region": "us-east-1", "prefix": "docs/"}}'

curl -X POST http://127.0.0.1:9095/api/extensions/connector.s3/launch \
  -H "Authorization: Bearer <writer-token>" \
  -H "Content-Type: application/json" \
  -d '{"workspace_id": "my-workspace"}'

curl -X POST http://127.0.0.1:9095/api/extensions/connector.s3/sync \
  -H "Authorization: Bearer <writer-token>" \
  -H "Content-Type: application/json" \
  -d '{"workspace_id": "my-workspace"}'
```

`GET /api/extensions/:id/config?workspace_id=` returns the stored
configuration. Launching a connector that is already running for the workspace,
or syncing one that is not running, returns `409`. The sync body also accepts
optional `source_id`, `cursor`, and `tenant_id`.

## Query augmented inference

Add a `rag` object to an inference request. It works only for `string` inputs,
whose `data` is the UTF-8 prompt bytes:

```bash
curl -X POST http://127.0.0.1:9095/api/models/0/infer \
  -H "Authorization: Bearer <reader-token>" \
  -H "Content-Type: application/json" \
  -d '{
    "input": {"shape": [1, 5], "dtype": "string", "data": [72, 101, 108, 108, 111]},
    "rag": {"workspace_id": "my-workspace", "top_k": 4, "min_score": 0.1, "max_context_tokens": 768}
  }'
```

| Field | Default | Description |
|-------|---------|-------------|
| `workspace_id` | required | Workspace to search |
| `enabled` | `true` | `false` skips retrieval |
| `top_k` | `4` | Chunks to retrieve |
| `min_score` | none | Minimum similarity score |
| `max_context_tokens` | `768` | Context budget added to the prompt |
| `max_chunks`, `max_per_source` | none | Limits on the chunks used |
| `source_id`, `source_ids`, `tenant_id` | none | Filters |

Retrieved chunks are inserted as a `[Retrieved Context]` block before the
prompt, or inside the last user turn of a Gemma-style chat prompt. To search
without inference, use [`POST /api/rag/query`](http-api.md#rag-query).

Kapsl compares the words of the query with the words of each chunk (as a hashed
vector), not their meaning, and uses no embedding model. A query finds chunks
that use the same words, but not synonyms or another language.

The store is under the RAG root (`rag-data/` by default): the documents in
`docs/`, and their vectors in `vectors.sqlite3`.

## Extension manifest

An extension directory holds `rag-extension.toml` (or `rag-extension.json`)
next to its entrypoint:

```toml
id = "connector.my-source"
name = "My Data Source"
version = "1.0.0"
description = "Syncs documents from My Data Source"
runtime = "sidecar"          # or "wasm"
entrypoint = "connector"     # default: connector, or connector.wasm for wasm
capabilities = ["sync"]      # sync, on-demand, prompt-transform
auth = ["api-key"]           # see below
permissions = []
```

`id`, `name`, `version`, `runtime`, `capabilities`, `auth`, and `permissions`
are required; `description`, `entrypoint`, and `config_schema` are optional.
`auth` values are `none`, `api-key`, `o-auth-device-code`,
`o-auth-authorization-code`, `aws-access-key`, and `aws-assume-role` (the OAuth
spellings are what the manifest parser accepts).
