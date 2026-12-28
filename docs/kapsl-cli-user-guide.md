# Kapsl CLI User Guide

Reference for every `kapsl` command. For a first run, see the
[quickstart](./kapsl-cli-quickstart.md).

## Install

```bash
curl -fsSL https://downloads.kapsl.net/install.sh | sh        # Linux and macOS
curl -fsSL https://downloads.kapsl.net/install-cuda.sh | sh   # Linux x86_64 with CUDA 12
```

On Windows, run `irm https://downloads.kapsl.net/install.ps1 | iex` in
PowerShell.

The shell installer puts `kapsl` in `~/.local/bin` and prints the `PATH` line
to add when that directory is not on your `PATH`. Pass options after
`sh -s --`, or set the environment variable shown in brackets on the `sh`
side of the pipe (`curl ... | KAPSL_CHANNEL=beta sh`):

| Option | Meaning |
| --- | --- |
| `--accelerator cpu\|cuda\|tensorrt` (`KAPSL_ACCELERATOR`) | Build to install (default `cpu`). CUDA and TensorRT are Linux x86_64 only. |
| `--channel stable\|beta` (`KAPSL_CHANNEL`) | Release channel (default `stable`) |
| `--version VERSION` (`KAPSL_VERSION`) | Exact version (default: the latest) |
| `--install-dir DIR` (`KAPSL_INSTALL_DIR`) | Install directory |
| `--base-url URL` (`KAPSL_BASE_URL`) | Download server, for example a local staging copy |
| `--prefetch-backends LIST` (`KAPSL_PREFETCH_BACKENDS`) | Download and verify backend packs now instead of on first use. A comma-separated list of `llama-cpp` and `onnx` (every platform), `vllm` and `sglang` (CUDA or TensorRT installs), or `all` |

```bash
curl -fsSL https://downloads.kapsl.net/install.sh | sh -s -- --version 0.3.4
```

### Build from source

```bash
cd kapsl-runtime
cargo build --release -p kapsl
cargo install --path crates/kapsl-cli --locked   # or install it to ~/.cargo/bin
```

This needs Rust 1.92 or newer; `rust-toolchain.toml` at the repository root
pins the exact toolchain. `--features cuda` builds the Linux CUDA runtime, and
`grpc-server` and `mcp-server` add the gRPC and MCP endpoints, which release
binaries do not include.

## Commands

| Command | What it does |
| --- | --- |
| [`run`](#run-models-kapsl-run) | Start the runtime and load model packages or bundles |
| [`add-model`](#add-a-model-to-a-running-runtime-kapsl-add-model) | Load models into a running runtime without a restart |
| [`list`](#list-models-kapsl-list) | List the models in a running runtime |
| [`show`](#show-one-model-kapsl-show) | Show one model: its package, backend pack and where the backend runs |
| [`chat`](#chat-with-a-model-kapsl-chat) | Chat with a model, or answer one prompt |
| [`try`](#try-embedding-rerank-and-classification-models-kapsl-try) | Send inputs to an embedding, rerank or classification model |
| [`remove-model`](#remove-a-model-kapsl-remove-model) | Unload and unregister a model |
| [`build`](#build-packages-kapsl-build) | Build an `.aimod` package from a model file or directory |
| [`push`, `pull`, `login`](#push-pull-and-log-in) | Share packages through a registry |
| [`bundle`, `backend-plan`, `backend`](#backends-and-offline-bundles) | Prepare backends and offline bundles |
| [`extension install`](#extensions) | Install an extension from Kapsl Hub into a running runtime |

`kapsl <command> --help` lists every option.

## Run models (`kapsl run`)

```bash
kapsl run ./model.aimod
kapsl run ./a.aimod ./b.aimod          # several models
kapsl run ./model.kapsl-bundle         # an offline bundle
```

`kapsl --model ./model.aimod` (no subcommand) and the repeatable `--model`
option work too; `kapsl` alone at a terminal prints the help. By default the
runtime serves the HTTP API, the OpenAI-compatible API, the dashboard and
metrics on `http://127.0.0.1:9095`, and the native inference protocol on the
Unix socket `/tmp/kapsl.sock` (the named pipe `\\.\pipe\kapsl` on Windows).

At a terminal, `kapsl run` with no model asks which to start, one question at
a time, as `kapsl build` does: a `.aimod` package or `.kapsl-bundle` in the
current directory, all of them, or none, to add models later with
`kapsl add-model`. For the packages picked it then asks the serving backend
(`auto` or a backend with a signed pack that serves the model) when the
package does not name one, where it runs when the backend runs in more than
one place, and the HTTP port. An option answers before the package's
`metadata.serving`; a question either answers, or with only one answer, is
not asked. With several models the backend and placement are asked for all of
them together, since `--serving-backend` and `--placement` apply to each. Esc
or Ctrl-C stops before anything starts. The run then shows what it starts and
the command line that starts the same runtime without questions.

A run that names its model asks nothing: what the package leaves open is
`auto`. `--yes` asks nothing either, also typed before the command
(`kapsl --yes run`), as the Docker images start every command. In a pipe, on
CI or under a service nothing is asked.

If a startup model fails to load, the runtime serves the others and lists the
failed one as inactive, with the reason, in `GET /api/models`; it can be
started again with `POST /api/models/start`. `--fail-fast` stops the runtime
instead. The runtime always stops when no model loads.

### Run options

The options used most often:

| Option | Default | Meaning |
| --- | --- | --- |
| `[MODEL_OR_BUNDLE]...`, `-m, --model <PATH>` | | Packages or bundles to load |
| `--offline` | off | No network access; backend packs must be cached or come from a bundle |
| `--serving-backend <B>` | package's | Backend for the models given here, in place of the package's `metadata.serving.backend`: `auto`, or a backend by the ID or an alias of its pack, such as `llama-cpp`, `onnx`, `vllm` or `sglang` (see [Backends and offline bundles](#backends-and-offline-bundles)) |
| `--pack-setting <KEY=VALUE>` | none | One setting of the backend pack that serves these models, on top of the package's; repeat for more (see [Backends and offline bundles](#backends-and-offline-bundles)) |
| `--placement <P>` | pack's | Where the backends of the models given here run, in place of the package's `metadata.serving.placement`: `native` (inside the engine), `process` or `container` (see [Where a backend runs](../kapsl-runtime/docs/configuration.md#where-a-backend-runs)) |
| `--transport <MODE>` | `socket` | `socket`, `tcp`, `shm`, `hybrid` or `auto` (see [Transports](#transports)) |
| `--http-bind <IP>` | `127.0.0.1` | HTTP server address; a non-loopback address needs `KAPSL_ALLOW_INSECURE_HTTP=1` and belongs behind a TLS proxy |
| `--metrics-port <PORT>` | `9095` | HTTP server port (API, dashboard and metrics) |
| `--state-dir <DIR>` | | Root for RAG data, extensions and the auth store |
| `--performance-profile <P>` | `auto` | `auto`, `standard`, `balanced`, `throughput` or `latency`; tunes batching, transport and scheduler together, and explicit flags win |
| `--fail-fast` | off | Stop when any startup model fails to load |
| `--max-queue-wait-seconds <S>` | off | Load shedding: refuse a request that waits longer than this for its turn, with `503` and `Retry-After` (see [Load shedding](../kapsl-runtime/docs/configuration.md#load-shedding)) |
| `--idle-unload-seconds <S>`, `--idle-reload` | off | Stop idle models to free memory, and reload them on the next request |
| `-y`, `--yes` | off | Ask nothing at a terminal; also taken before the command, as in `kapsl --yes run` |

[CLI flags](../kapsl-runtime/docs/configuration.md#cli-flags) lists every
`kapsl run` option, and the rest of that page covers the environment
variables, idle unloading and memory reclaim.

### Transports

- `socket`: Unix socket (named pipe on Windows), same host.
- `tcp`: TCP, for other hosts. A non-loopback `--bind` needs
  `KAPSL_TCP_AUTH_TOKEN`. The protocol is plaintext, so use it only on a
  trusted network or through a TLS tunnel.
- `shm`: shared memory, same host.
- `hybrid`: Unix socket plus shared-memory tensor transfer; it opens no TCP
  listener.
- `auto`: picks the best available transport.

```bash
export KAPSL_TCP_AUTH_TOKEN="replace-with-a-dedicated-token"
kapsl run ./model.aimod --transport tcp --bind 0.0.0.0 --port 9096
```

TCP clients send that token, or an API token or key with reader access.
Loopback TCP needs no token while API authentication is off; once it is on,
loopback clients need an API token or key too. See
[Native transports](../kapsl-runtime/docs/authentication.md#native-transports).

### Backends and offline bundles

Kapsl chooses the backend from the package and the host. When that backend
is a signed pack, Kapsl downloads, verifies and caches it on first use:

- ONNX models use an `onnx` pack: `onnx/cpu` on every platform, or
  `onnx/cuda12` or `onnx/tensorrt10` on Linux x86_64. Fallbacks declared in
  the package are followed exactly, and TensorRT is used only when the package
  names it.
- GGUF models use the `llama-cpp` pack, which runs inside the Kapsl process
  unless `--placement` asks for another place. Models that generate text use
  its `cuda12` build on Linux x86_64 with a CUDA build of Kapsl and a usable
  CUDA device, and its `cpu` build otherwise. Embedding, rerank and
  classification models always use the `cpu` build.
- SafeTensors LLM packages can be served by managed vLLM or SGLang, on Linux
  x86_64 with CUDA. Embedding, rerank and classification packages are served
  by the Transformers pack (since 0.3.4), on Linux x86_64 with or without a
  GPU. These backends run as supervised child processes (see
  [Serving backend policy](../kapsl-runtime/docs/configuration.md#serving-backend-policy)).

The package's `metadata.serving.backend` names the engine when it has one.
`--serving-backend` on `kapsl run`, `add-model`, `backend-plan` and
`backend ensure` chooses for that load instead, for example to serve a
pulled SafeTensors package with vLLM:

```bash
kapsl run model.aimod --serving-backend vllm
```

The choice must suit the model: `llama-cpp` needs a GGUF package, `onnx` an
ONNX package, `vllm` and `sglang` a SafeTensors causal-lm package and a CUDA
build, and `transformers` a SafeTensors embedding, rerank or classification
package. `add-model` can load a vLLM or SGLang model only when the runtime
started with a model on either of them, or with `--kv-control-socket <PATH>`.

Any other value names a backend by the ID, or an alias, that its signed pack
declares in the backend index. The engine checks the pack's manifest against
the model and the host, and refuses the load with the reason when they do
not fit. `--pack-setting` on `kapsl run` and `add-model` sets one setting of
that pack for the load, on top of the object the package holds under
`metadata.serving.<backend id>`:

```bash
kapsl run model.aimod --serving-backend vendor.backend-1 \
  --pack-setting threads=8 --pack-setting mode=fast
```

A value that is JSON keeps its type (`8`, `true`, `[1, 2]`), anything else is
text, and `null` removes a setting of the package. The engine refuses
settings that the pack's settings schema does not accept before it starts
the backend, and the pack checks them again when it loads the model. A load
that is not served by such a pack is refused when it is given pack settings.

```bash
kapsl backend-plan model.aimod                       # backend, download and memory decision
kapsl backend ensure model.aimod                     # download and verify ahead of time
kapsl backend install llama-cpp                      # one backend's pack (or onnx, vllm, sglang, transformers), no model needed
kapsl backend list                                   # installed packs (--json for scripts)
kapsl backend prune --old-versions                   # remove staging data and other versions' caches
kapsl bundle model.aimod --output model.kapsl-bundle # one file for a host without network
```

Copy the bundle to the offline host and `kapsl run model.kapsl-bundle`. For a
plain `.aimod`, `--offline` (or `KAPSL_OFFLINE=1`) forbids network access, so
its packs must already be cached. [Lazy backend packs](../kapsl-runtime/docs/backend-packs.md)
covers the cache, the trust model, bundles for another target (`--target`)
and the override variables.

### GPU memory

The CUDA build admits a model only when its memory fits; `kapsl add-model` and
`kapsl list` show the result per model. By default, these models get memory of
their own that grows and shrinks with use:

- vLLM (on one GPU) and llama.cpp models, for their KV memory; SGLang models
  too, under [some conditions](../kapsl-runtime/docs/configuration.md#elastic-sglang-kv-pool);
- ONNX models that do not generate text, on the `onnx/cuda12` pack.

ONNX models on TensorRT or that generate text, and llama.cpp and ONNX models
with `live_resize: false`, share one pool per device instead, which keeps its
size while models use it. Pool sizing and limits
(`KAPSL_GPU_DEVICE_POOL_*`, `CUDA_DEVICE_MEMORY_LIMIT`,
`KAPSL_GPU_MEMORY_LIMIT_MB`, `KAPSL_PROVIDER_MEMORY_LIMITS`) and the pool
metrics are described in
[GPU memory and shared KV](../kapsl-runtime/docs/configuration.md#gpu-memory-and-shared-kv).

## Add a model to a running runtime (`kapsl add-model`)

```bash
kapsl add-model --model ./model.aimod
kapsl add-model --model ./a.aimod --model ./b.aimod
kapsl add-model --model ./model.aimod --http-url http://192.168.1.10:9095
```

By default the command waits for the memory authority's decision and prints
one line per model:

```text
  ✓  summarizer.aimod (id=2)  granted · 0.98 GB
  ✗  assistant-7b.aimod  denied · needs 5.30 GB, 1.09 GB free
```

A granted line shows the model's memory lease. A denied line shows what the
load asked for and what was free where it was blocked; when a narrower budget
(such as a per-class cap) blocked it, the line reads
`needs …, over the <domain> budget`. The command exits non-zero if any model
was denied or failed; the runtime and its other models keep running.

It sends `POST /api/models/start?wait=true` for each model. That answers `200`
once the model is active, `409` with `"reason": "memory_admission"` and the
`requested` bytes per domain when memory is short, or `500` for other
failures. With `--no-wait` it returns as soon as the load is queued (`202` with
the `model_id`). Against an older runtime that ignores `wait`, the command
polls the model until it settles.

| Option | Default | Meaning |
| --- | --- | --- |
| `-m, --model <PATH>` | required | Package to load; repeat for more |
| `--topology <T>` | `data-parallel` | Same values as `kapsl run --topology` |
| `--tp-degree <N>` | `1` | Tensor-parallel devices |
| `--idle-unload-seconds <S>` | runtime's | Idle timeout for these models only; `0` keeps them loaded |
| `--serving-backend <B>` | package's | Backend for these models: `auto`, or a backend by the ID or an alias of its pack |
| `--placement <P>` | pack's | Where the backends of these models run: `native`, `process` or `container` (see [Where a backend runs](../kapsl-runtime/docs/configuration.md#where-a-backend-runs)) |
| `--pack-setting <KEY=VALUE>` | none | One setting of the backend pack that serves these models; repeat for more |
| `--max-queue-wait-seconds <S>` | package's | Load shedding for these models: refuse a request that waits longer than this for its turn, with `503` and `Retry-After` (see [Load shedding](../kapsl-runtime/docs/configuration.md#load-shedding)); `0` turns it off |
| `--timeout-ms <MS>` | `600000` | Request timeout; without `--no-wait` it covers admission and the full load |
| `--no-wait` | off | Return once the load is queued |

Connection options, shared by `add-model`, `list`, `show`, `chat`, `try`,
`remove-model` and `extension install`:

| Option | Default | Meaning |
| --- | --- | --- |
| `--http-host <HOST>` | `127.0.0.1` | Runtime host |
| `--http-port <PORT>` | `9095` | Runtime HTTP port |
| `--http-url <URL>` | | Full base URL; overrides host and port |
| `--auth-token <TOKEN>` | the matching `KAPSL_API_TOKEN_*` | Bearer token when API authentication is on (see [Authentication](#authentication-api)) |

## List models (`kapsl list`)

```bash
kapsl list
kapsl list --http-url http://192.168.1.10:9095
kapsl list --json            # the complete GET /api/models response
```

The table shows each model's ID, name, version, format, device, memory,
status, health, backend and placement. MEMORY is the model's current lease
from the memory authority (`GET /api/system/stats`), or `-` when the runtime
reports none. BACKEND is the backend pack that serves the model, as
`backend/profile` (for example `llama-cpp/cpu` or `vllm/cu130`). PLACEMENT is
where the model's backend runs: `native` (inside the engine), `process` or
`container`. Both are `-` for a model that is not loaded. Piped or
redirected, the output is a plain table. Options: the connection options,
`--json`, and `--timeout-ms` (default `30000`).

## Show one model (`kapsl show`)

```bash
kapsl show qwen3-4b
kapsl show 3 --json          # the model's GET /api/models/{id} response
```

Name the model as with `kapsl chat`: by name, `name:version` or ID; with
several loaded and none named, the command asks at a terminal. With `--yes`,
also typed before the command (`kapsl --yes show`), or in a pipe, it names the
loaded models and stops instead. It prints, in short sections:

- the model: ID, name, version, format, model type and task, and the
  package it was loaded from;
- the backend pack: backend, profile, version, and whether it is a library
  or a program of its own;
- where it runs: the placement, the process ID or the container and its
  image, the device and the memory lease;
- its status and health, the replica's stage, and the reason for a failed
  load or a restart;
- the routes to call it: `POST /api/models/{id}/infer`, and the
  OpenAI-compatible route for its task (`/v1/chat/completions`,
  `/v1/embeddings` or `/v1/rerank`).

```text
  Where it runs
    placement  container
    container  kapsl-812-18f3a9c2b1d4e000-0 (4f1d2c3b4a59)
    image      ghcr.io/kapsl-runtime/kapsl-backend@sha256:…
    device     cuda
    memory     0.98 GB
```

Piped or redirected, the same lines are plain text. Options: the connection
options, `--json`, `--timeout-ms` (default `30000`) and `-y`, `--yes`.

## Chat with a model (`kapsl chat`)

```bash
kapsl chat qwen3-4b
```

Name the model as `kapsl list` shows it, or by `name:version` or ID. With one
model loaded the name can be left out; with several, the command lists them
and asks.

Type a message and press Enter. The reply streams as it is generated,
followed by its token count, speed and time to first token. Start and end a
message with `"""` to write several lines. Ctrl+C stops a reply and keeps what
was shown; at the prompt it leaves. Session commands:

- `/models`: list the loaded models
- `/model <name>`: switch model (starts a new conversation)
- `/system <text>`: set the system prompt; `/system` shows it, `/system clear` removes it
- `/reset` (or `/clear`): forget the conversation
- `/help`: list the commands
- `/bye` (or `/exit`, `/quit`, Ctrl+D): leave

Every turn sends the whole conversation, so a long session can outgrow the
model's context. The runtime then refuses the request, and `/reset` starts
over.

To answer one prompt and exit, give it after the model name or pipe it in.
To add piped input after a prompt, pass `--stdin`:

```bash
kapsl chat qwen3-4b "Why is the sky blue?"
git log -1 --format=%B | kapsl chat qwen3-4b
git diff | kapsl chat qwen3-4b "Write a commit message for this change:" --stdin
```

With a prompt and no `--stdin`, standard input is not read, so the command
does not wait on a pipe that stays open (a CI runner, `ssh` without `-n`) and
does not take the rest of a file a shell loop is reading.

The reply goes to standard output and everything else to standard error.

The command uses `GET /v1/models` and a streamed `POST /v1/chat/completions`,
so it works with models that generate text (GGUF, ONNX, vLLM and SGLang);
other models have no chat endpoint.

| Option | Default | Meaning |
| --- | --- | --- |
| `[MODEL]` | | Name, `name:version` or ID |
| `[PROMPT]...` | | Answer this prompt and exit |
| `--stdin` | off | Add piped standard input after the prompt; without a prompt, piped input is the message |
| `--system <TEXT>` | | System prompt |
| `--max-tokens <N>` | the model's | Most tokens in one reply |
| `--temperature <T>` | the model's | Sampling temperature |
| `--timeout-ms <MS>` | `600000` | Wait for a reply to start, including a model reloading or waiting for memory |

Plus the connection options; a reader token is enough.

## Try embedding, rerank and classification models (`kapsl try`)

```bash
kapsl try bge-small "a cat" "a kitten" "a car"
kapsl try bge-reranker --query "what is a panda?" "hi" "The giant panda is a bear."
kapsl try emotion-classifier "I love this" --top 3
```

The model's task, as the runtime lists it, decides the request:

- `embed`: `POST /v1/embeddings`; shows each text's dimension, norm and first
  values, and the cosine similarity of each pair for 2 to 12 texts.
- `rerank`: `POST /v1/rerank` with `--query`; shows the documents by score.
- `classify`: `POST /api/models/{id}/infer` with the text as a UTF-8 tensor;
  shows the best classes by score, by class index.

For any model, `--input-json FILE` sends the file as the body of
`POST /api/models/{id}/infer` and shows the output tensor's dtype, shape,
first values and largest value. Models that take image or audio input, or
model-specific tensors (`forward`, `detect`, `transcribe`), need
`--input-json`. Chat models are pointed at `kapsl chat`.

Name the model as with `kapsl chat`; with `--yes` and several models loaded,
name one, as the command does not ask which. Inputs follow the model name; without
any, each piped line is one input. At a terminal with no inputs it starts a
session with one input per line; for a rerank model, type the query, then one
document per line, and an empty line ranks them. `/help` lists the commands
and `/bye` (or Ctrl+D) leaves. Results go to standard output, everything else
to standard error.

| Option | Default | Meaning |
| --- | --- | --- |
| `[MODEL]` | | Name, `name:version` or ID |
| `[INPUT]...` | | Texts to embed or classify, or documents to rerank |
| `--query <TEXT>` | | Query for rerank models |
| `--top <N>` | `5` | Classes to show for classification models |
| `--input-json <FILE>` | | Request body for `POST /api/models/{id}/infer` |
| `--json` | off | Print the runtime's JSON response |
| `--timeout-ms <MS>` | `600000` | Wait for each answer, including a model reloading or waiting for memory |
| `-y`, `--yes` | off | Do not ask which model: with several loaded and none named, name them and stop. Also taken before the command, as in `kapsl --yes try` |

Plus the connection options; a reader token is enough.

## Remove a model (`kapsl remove-model`)

```bash
kapsl list
kapsl remove-model 2
```

The command calls `POST /api/models/:id/remove`. The runtime stops the model
and its replicas, releases their resources and unregisters them. The `.aimod`
file stays on disk and can be loaded again. Options: `<MODEL_ID>` (required),
the connection options (an admin token is needed), and `--timeout-ms`
(default `30000`).

## Build packages (`kapsl build`)

```bash
kapsl build ./model.onnx --output ./model.aimod   # from a model file (.onnx, .gguf, .safetensors)
kapsl build ./models/my-model                     # from a directory with extra files
kapsl build                                       # the current directory
```

A directory build packs the model together with its other files (tokenizer,
config) and reads `metadata.json` in the directory when it exists. Without a
`metadata.json` (beside the model file, for a file build), the build writes
one for the next build.

At a terminal, `kapsl build` asks what its options and the directory's
`metadata.json` leave open, one question at a time, as `npx create-next-app`
does: the model file when the directory holds several, the project name, the
format, model type and task, the serving backend (`auto` or a backend with a
signed pack that serves the model), where it runs when the backend runs in
more than one place, and, along with any of these, the output path. A flag
answers before `metadata.json`, and `metadata.json` before what the build
detects; a question either answers is not asked, so a directory whose
`metadata.json` answers everything builds without a question. Each question
marks first the answer the build would take without it; the arrow keys move,
Enter picks, and Esc or Ctrl-C stops the build before anything is written.
The build then shows what it builds, the values from `metadata.json`
included, and the command line that builds the same package without
questions. `--yes` takes every marked answer; in a pipe or on CI nothing is
asked.

```bash
kapsl build ./model.gguf \
  --output ./my-llm.aimod \
  --project-name my-llm \
  --format gguf --model-type causal-lm --task generate \
  --version 1.2.0 \
  --metadata-json '{"team":"inference"}'
```

| Option | Meaning |
| --- | --- |
| `[CONTEXT]` | Model file or directory (default: the current directory) |
| `--model <PATH>` | Model file to package; with a directory, it must be inside it |
| `--output <PATH>` | Output file (default `<project_name>.aimod`) |
| `--project-name <NAME>` | Model name the runtime and the APIs use (default: the file or directory name) |
| `--format <F>` | `onnx`, `gguf` or `safetensors` |
| `--model-type <T>` | `causal-lm`, `embedding`, `seq-classifier`, `seq2seq` or `opaque` |
| `--task <T>` | `generate`, `embed`, `classify`, `rerank` or `forward` |
| `--serving-backend <B>` | `auto`, or a backend by the ID or an alias of its pack, stored as `metadata.serving.backend` |
| `--placement <P>` | Where the backend runs: `native` (inside the engine), `process` or `container`, stored as `metadata.serving.placement` (see [Where a backend runs](../kapsl-runtime/docs/configuration.md#where-a-backend-runs)) |
| `--version <V>` | Package version (default `1.0.0`) |
| `--metadata-json <JSON>` | JSON object merged into the package metadata |
| `--framework <TAG>` | Deprecated combined tag; use `--format`, `--model-type` and `--task` |
| `-y`, `--yes` | Ask nothing; take the answer each question marks first. Also taken before the command, as in `kapsl --yes build` |

[Model packaging](../kapsl-runtime/docs/model-packaging.md) covers package
contents and the serving backend policy.

## Push, pull and log in

A target is `[<repo>/]<model>[:<label>]`, for example `alice/mnist:prod`.
Without a repo it means `kapsl`, the official library, which only Kapsl
maintainers can publish to; push to your own repo (your Kapsl Hub username).
Without a label it means `latest`.

```bash
kapsl login
kapsl push alice/model:prod ./model.aimod
kapsl push alice/model:prod                  # the only .aimod in the current directory
kapsl pull qwen3-4b --destination-dir ./models   # same as kapsl/qwen3-4b:latest
kapsl pull alice/model:prod                  # into the current directory
```

A pulled package is saved as `<model>.aimod`. Browse the official library at
https://kapsl.net/hub/library.

The registry is `--remote-url`, else `KAPSL_REMOTE_URL`, else
`https://api.kapsl.net/v1`. The token is `--remote-token`, else
`KAPSL_REMOTE_TOKEN`, else the one `kapsl login` saved. Without a token, a
`401` from the registry makes `push` and `pull` open a browser login and retry
once.

`kapsl login` opens a browser (GitHub by default; `--provider google` for
Google) and saves the token. Without `--remote-url` it reuses the registry of
the last login. `--device-code` (alias `--headless`) uses the device-code flow
instead, which over SSH is the default for GitHub; `--no-browser` prints the
login URL instead of opening it. Other options: `--callback-host` (default
`127.0.0.1`), `--callback-port` (default `0`, any free port) and
`--timeout-seconds` (default `180`).

## Authentication (API)

API authentication is on when an API token variable is set or the auth store
holds an active API key. Then `/api/*` (except `POST /api/auth/login`) and
`/v1/*` need a bearer token, and `/metrics` an admin one. With authentication off, the HTTP API accepts only
loopback clients.

- `KAPSL_API_TOKEN_READER`
- `KAPSL_API_TOKEN_WRITER`
- `KAPSL_API_TOKEN_ADMIN`

Setting any of these before `kapsl run` turns authentication on. The client
commands read the same variables when `--auth-token` is not given and send the
least-privileged token that is enough: `list`, `show`, `chat` and `try` the
reader token (else writer, else admin), `extension install` the writer token (else
admin), `add-model` and `remove-model` the admin token. In the shell that
started the runtime they need no flag:

```bash
export KAPSL_API_TOKEN_READER="reader-token"
export KAPSL_API_TOKEN_ADMIN="admin-token"
kapsl run ./model.aimod &

kapsl list              # sends the reader token
kapsl remove-model 2    # sends the admin token

curl http://127.0.0.1:9095/api/models -H "Authorization: Bearer $KAPSL_API_TOKEN_READER"
```

Roles, API keys and scopes are described in
[Authentication](../kapsl-runtime/docs/authentication.md).

## Extensions

Install an extension from Kapsl Hub into a running runtime:

```bash
kapsl extension install connector.echo
```

`--marketplace-url` overrides the Kapsl Hub endpoint, and `--timeout-ms`
(default `30000`) bounds the request; the connection options apply, and a
writer token is enough. Installing from a local directory, configuring,
launching, syncing and uninstalling use the HTTP API, described with
examples in [Extensions & RAG](../kapsl-runtime/docs/extensions.md).

## Troubleshooting

- **`Model not found` on an infer request**: `kapsl list` shows the loaded
  models and their IDs.
- **`push` refuses the file**: it needs an existing file ending in `.aimod`.
  An `HTTP 403` for a target without a repo means you pushed to the official
  library; name your own repo.
- **API not reachable**: check `--http-bind` and `--metrics-port` of
  `kapsl run`, and pass the same host and port to client commands
  (`--http-url`).
