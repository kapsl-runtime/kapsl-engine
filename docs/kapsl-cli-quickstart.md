# Kapsl CLI Quickstart

`kapsl` packages AI models as `.aimod` files and serves them. This page gets a
model running; the [CLI user guide](./kapsl-cli-user-guide.md) covers every
command and option.

## Install

```bash
curl -fsSL https://downloads.kapsl.net/install.sh | sh        # Linux and macOS
curl -fsSL https://downloads.kapsl.net/install-cuda.sh | sh   # Linux x86_64 with CUDA 12
```

On Windows, run `irm https://downloads.kapsl.net/install.ps1 | iex` in
PowerShell. Installer options and building from source are in the
[user guide](./kapsl-cli-user-guide.md#install).

## Serve a model

Package a GGUF model you already have and serve it:

```bash
kapsl build ./qwen2.5-7b-instruct-q4_k_m.gguf --project-name qwen --output ./qwen.aimod
kapsl run ./qwen.aimod
```

At a terminal, the build asks what the command line leaves open (model type,
task, serving backend and where it runs), each question with its usual answer marked, and saves
the answers in `metadata.json` next to the model; `--yes` takes the marked
answers. Or pull a ready-made package
from the Kapsl library (`kapsl pull` opens a browser login when the registry
asks for one):

```bash
kapsl pull qwen3-4b            # saves ./qwen3-4b.aimod
kapsl run ./qwen3-4b.aimod
```

A run that names its model, as above, asks nothing. At a terminal,
`kapsl run` with no model offers the packages in the current directory and
asks the same way what the one picked leaves open (serving backend, where it
runs, HTTP port); `--yes` asks nothing.

On first use, `kapsl run` downloads, verifies and caches the backend the model
needs. The runtime then listens on `http://127.0.0.1:9095`:

- `/v1`: the [OpenAI-compatible API](./openai-compatible-api.md)
- `/api`: the native [HTTP API](../kapsl-runtime/docs/http-api.md)
- `/metrics`: Prometheus metrics

Any OpenAI client works:

```bash
curl http://127.0.0.1:9095/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"Say hello in five words."}]}'
```

`GET /v1/models` lists the names you can put in `model`. For a host without
network access, see [offline bundles](./kapsl-cli-user-guide.md#backends-and-offline-bundles).

## Use it from the terminal

In another shell:

```bash
kapsl list                                  # loaded models and their IDs
kapsl chat qwen                             # chat session; /help lists the commands
kapsl chat qwen "Why is the sky blue?"      # one answer, then exit
kapsl try bge-small "a cat" "a kitten"      # embedding, rerank or classification models
kapsl add-model --model ./other.aimod       # load another model without a restart
kapsl remove-model 2                        # unload by ID; the .aimod file stays
```

## Share packages

```bash
kapsl login
kapsl push alice/qwen:prod ./qwen.aimod
kapsl pull alice/qwen:prod --destination-dir ./models
```

A target is `[<repo>/]<model>[:<label>]`. Without a repo it means the official
`kapsl` library, which only Kapsl maintainers can publish to, so push to your
own repo. The default registry is `https://api.kapsl.net/v1`; `--remote-url`
or `KAPSL_REMOTE_URL` selects another.

## API authentication

Setting `KAPSL_API_TOKEN_READER`, `KAPSL_API_TOKEN_WRITER` or
`KAPSL_API_TOKEN_ADMIN` before `kapsl run` turns API authentication on.
Clients then send `Authorization: Bearer <token>`, and the commands above pick
the right token from the same variables. See
[Authentication](./kapsl-cli-user-guide.md#authentication-api).
