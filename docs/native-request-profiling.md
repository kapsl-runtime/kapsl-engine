# Native request diagnosis

This page is for people who work on Kapsl or on its backend packs. Bounded
per-request timing shows where the engine and a pack that brings a library
(llama.cpp, ONNX Runtime) spend the time of a request. Leave it off for
qualification runs.

```bash
KAPSL_REQUEST_PROFILING=1 RUST_LOG=info kapsl run model.aimod 2>>profile.log
```

Both variables are needed: the records are written at info level, and Kapsl
logs only warnings by default ([Logging](../kapsl-runtime/docs/logging.md)).
Unload the model with `kapsl remove-model` before you stop Kapsl, because the
records are written when the model unloads.

## What is timed

Each model replica gets one collector per component:

- `engine.dispatch`, for every backend: request planning, the memory admission
  callback and backend execution.
- `engine.native`, for a pack that brings a library: request conversion,
  call-lock acquisition, ownership and cancellation registration, the adapter
  call, result conversion and cleanup; request-memory reports are timed
  separately.
- `engine.native.allocator`, for such a pack when it allocates through Kapsl:
  allocation (header checks, ledger lock, ownership checks, pool allocation
  and accounting) and free (identity checks, the required synchronization,
  pool free, logging and accounting).
  `synchronize_callback` times an adapter's explicit request to the host
  synchronizer, separate from the synchronization inside a free.

The ONNX pack adds records from inside its adapter, for models that do not
generate text; see
[its profiling page](https://github.com/kapsl-runtime/kapsl-integrations/blob/main/integrations/ort/conformance/REQUEST_PROFILING.md).
The llama.cpp pack adds none.

How much is recorded depends on the request:

| Request | Dispatch and native records |
| --- | --- |
| One request, not streamed | All of the above |
| Streamed by the pack | Only its memory report and memory admission |
| A batch the pack runs in one call | Only the memory report of each request |
| Over the OpenAI wire (vLLM, SGLang) | None |

Allocator records do not depend on the kind of request.

Spans include CPU work and device waits, not GPU-kernel time; queue-wait
metrics and client durations cover the rest. Nested spans are already inside
their parents, so do not add them up.

## Match and read the records

Native and adapter records share the ABI request ID, and single-request
allocations and frees carry the validated ID. Dispatch records, model and
batch allocations, invalid calls and synchronization callbacks use `0`; match
those by time, which works for serial workloads. Each collector reports its own
clock origin. Allocator sequence numbers count callbacks, not requests, and the
allocator collector can reach its limit before the inference collector. Error
paths keep partial timings.

Each collector keeps at most 8,192 records over its lifetime and records only
operation names, numeric IDs and durations: no tensors, prompts, session IDs
or user metadata. Disabled collectors do no work. Records stay in memory until
the model is unloaded, which writes them as `KAPSL_REQUEST_PROFILE` JSON lines;
stopping the process abruptly loses them.

Where the lines go depends on
[where the backend runs](../kapsl-runtime/docs/configuration.md#where-a-backend-runs):

- `native`: all of them go to the engine's log.
- `process`: `engine.dispatch` goes to the engine's log, and the native,
  allocator and adapter records to the replica's `adapter.log`. The engine
  logs the path of that file at info level when it starts the process.
- `container`: only `engine.dispatch` is recorded, because the container does
  not get the two variables.

`integrations/ort/conformance/analyze_request_profile.py` in
[kapsl-integrations](https://github.com/kapsl-runtime/kapsl-integrations)
analyzes the logs:

```bash
python3 integrations/ort/conformance/analyze_request_profile.py \
  profile.log --allocator-correlation --output profile.json
```

`--output` is required. `--allocator-correlation` matches allocator records to
the request that made them, by owner, request ID and time. It needs the native
`infer` record of that request, so allocations of streamed and batched requests
are listed as unmatched. The defaults `--warmups 40` and
`--requests-per-trial 1000` assume serial inference trials.

Keep the raw logs, binary, source and model hashes, and host observations with
the results. For comparison, the ORT integration's ignored test
`profile_cpu_adapter_without_engine` times the CPU adapter without the engine.
