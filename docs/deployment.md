# Deployment

## Prerequisites

- On Linux, glibc 2.34 and the libstdc++ of GCC 11 or newer: Ubuntu 22.04,
  Debian 12, RHEL, Rocky Linux and AlmaLinux 9, and later releases. The
  runtime and its llama.cpp and ONNX Runtime packs need nothing newer.
- GPU drivers only for GPU backends. Accelerator packs carry their user-space
  libraries (CUDA 12, cuDNN 9, TensorRT 10); only the NVIDIA driver is a host
  requirement, and it must support CUDA 13.0 for managed vLLM and SGLang.
  macOS and Windows run models on the CPU.
- `ffmpeg`, only for video inference payloads.
- To build from source: the Rust toolchain pinned in `rust-toolchain.toml`
  (the workspace minimum is 1.92). Python is needed only for the `kapsl-sdk`
  client.

## Install

```bash
# Portable runtime for Linux and macOS
curl -fsSL https://downloads.kapsl.net/install.sh | sh

# Linux x86_64 CUDA runtime: CUDA llama.cpp and ONNX Runtime packs
curl -fsSL https://downloads.kapsl.net/install-cuda.sh | sh

# CUDA runtime plus TensorRT 10
curl -fsSL https://downloads.kapsl.net/install.sh | sh -s -- --accelerator tensorrt
```

The installer takes `--accelerator cpu|cuda|tensorrt`, `--channel
stable|beta`, and `--prefetch-backends` with a comma-separated list of `vllm`,
`sglang`, `llama-cpp` and `onnx`, or `all` or `none`. Accelerator builds are
Linux x86_64 only, and an unavailable accelerator build is an error, never a
CPU substitute. The runtime carries no inference engine: signed backend packs
(llama.cpp and ONNX Runtime on every platform, managed vLLM and SGLang on
Linux x86_64 with CUDA) are installed on first use instead, after preliminary
memory admission, into a cache per runtime version. `--prefetch-backends`
installs the listed packs up front, each through `kapsl backend install` for
the installed accelerator, into that same cache. `vllm` and `sglang` need a
CUDA or TensorRT install. A TensorRT install is the CUDA runtime with the
TensorRT ONNX Runtime pack prefetched. See [Lazy Backend Packs](backend-packs.md).

On Windows PowerShell:

```powershell
irm https://downloads.kapsl.net/install.ps1 | iex
# or, with the packs fetched now:
& ([scriptblock]::Create((irm https://downloads.kapsl.net/install.ps1))) -PrefetchBackends llama-cpp,onnx
```

Windows and macOS installs run on the CPU: their llama.cpp and ONNX Runtime
packs are CPU builds. Since 0.3.2 `install.ps1 -Accelerator cuda|tensorrt`
(and `install-cuda.ps1`, `install-tensorrt.ps1`) stops with that explanation;
for older versions it still installs their provider packs.

The beta channel has the same entry points with a `-beta` suffix
(`install-beta.sh`, `install-beta-cuda.sh`, `install-beta.ps1`). On Linux x86_64,
`install-beta.sh` picks the CUDA build when `nvidia-smi -L` works and the
portable build otherwise; `KAPSL_ACCELERATOR` or `--accelerator` overrides it.

For a host without network access, bundle the model and its packs on a
connected machine and copy one file:

```bash
kapsl bundle ./model.aimod --output ./model.kapsl-bundle
kapsl run ./model.kapsl-bundle
```

## Docker images

```bash
docker pull ghcr.io/kapsl-runtime/kapsl-engine:latest-cpu        # also :latest, multi-architecture
docker pull ghcr.io/kapsl-runtime/kapsl-engine:latest-cuda       # linux/amd64, CUDA runtime
docker pull ghcr.io/kapsl-runtime/kapsl-engine:latest-tensorrt   # linux/amd64, CUDA and TensorRT 10
```

Run NVIDIA images with the NVIDIA Container Toolkit:

```bash
docker run --rm --gpus all \
  -v "$PWD/models:/models" \
  -p 9095:9095 \
  -e KAPSL_ALLOW_INSECURE_HTTP=1 \
  ghcr.io/kapsl-runtime/kapsl-engine:latest-cuda \
  run --model /models/model.aimod --http-bind 0.0.0.0
```

The images start `kapsl --yes`, so a container asks no questions, with a
terminal (`-t`) or without: the command above runs
`kapsl --yes run --model ...`.

Release tags are `<version>-cpu`, `<version>-cuda`, and `<version>-tensorrt`.
`latest` always points to the CPU image, so pulling Kapsl never downloads
NVIDIA libraries implicitly. Stable releases update `latest`, `latest-cpu`,
`latest-cuda`, and `latest-tensorrt`; beta releases update `beta`,
`beta-cpu`, `beta-cuda`, and `beta-tensorrt`.

## Build from source

```bash
git clone https://github.com/kapsl-runtime/kapsl-engine
cd kapsl-engine/kapsl-runtime
./scripts/build-with-embedded-ui.sh --release
```

The binary is `target/release/kapsl`. The script forces the embedded dashboard
to be rebuilt, which keeps it correct after timestamp-preserving copies such as
`rsync -a`, and passes its arguments to `cargo build`, so add features with
`--features`. The features (`cuda`, `grpc-server`, `mcp-server`, and others)
are listed with comments in `crates/kapsl-cli/Cargo.toml`. No build compiles
in llama.cpp or ONNX Runtime: GGUF and ONNX models run on signed
[backend packs](backend-packs.md), published for linux-x86_64,
linux-aarch64, macos-aarch64 and windows-x86_64.

## Quick start

```bash
kapsl build ./model.onnx --output ./model.aimod
kapsl run ./model.aimod
curl http://127.0.0.1:9095/api/health
```

| Setting | Default |
|---------|---------|
| Native transport | Unix socket `/tmp/kapsl.sock` (Windows named pipe `\\.\pipe\kapsl`) |
| Native TCP (`--transport tcp`) | `127.0.0.1:9096` |
| HTTP API, dashboard, metrics | `127.0.0.1:9095` |

Common options:

```bash
kapsl run models/a.aimod models/b.aimod                     # several models
kapsl run model.aimod --http-bind 0.0.0.0 --metrics-port 8080
kapsl run model.aimod --transport tcp --port 9096
```

Kapsl refuses a non-loopback HTTP bind unless `KAPSL_ALLOW_INSECURE_HTTP=1`
is set; use it only behind a TLS-terminating reverse proxy. All flags are in
[Configuration](configuration.md).

## Production checklist

- Put a reverse proxy (nginx, Caddy) with TLS in front, and set
  `KAPSL_ALLOW_INSECURE_HTTP=1` only for that setup.
- Configure [authentication](authentication.md).
- Cap disk use with `KAPSL_MODEL_CACHE_MAX_MIB` and
  `KAPSL_MODEL_CACHE_RESERVED_FREE_MIB`.
- Keep runtime state in one place with `--state-dir`.
- Scrape `http://<host>:9095/metrics` with Prometheus (admin credential).

## systemd

```ini
[Unit]
Description=Kapsl inference runtime
After=network.target

[Service]
ExecStart=/usr/local/bin/kapsl run /opt/models/model.aimod --state-dir /var/lib/kapsl
Restart=on-failure
Environment=KAPSL_ALLOW_INSECURE_HTTP=1
EnvironmentFile=/etc/kapsl/tokens.env

[Install]
WantedBy=multi-user.target
```

A service has no terminal, so `kapsl run` asks nothing. Started unattended on
a terminal, for example in a detached `tmux`, it needs `--yes`, or a run that
names no model waits for answers.

`/etc/kapsl/tokens.env` holds `KAPSL_API_TOKEN_ADMIN=...` and any other role
tokens, readable only by the service user. Adjust the binary path: the shell
installer uses `~/.local/bin` unless `KAPSL_INSTALL_DIR` says otherwise. Enable
with `sudo systemctl enable --now kapsl`.

Models can be added, replaced, and removed without a restart; see
[Model Packaging](model-packaging.md#load-a-model-at-runtime).
