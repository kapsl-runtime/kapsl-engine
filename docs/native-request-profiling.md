# Native request diagnosis

`KAPSL_REQUEST_PROFILING=1` turns on bounded per-request timing for manual
diagnosis. Leave it off for qualification runs.

Each model replica gets one collector per component:

- `engine.dispatch`: request planning, the memory admission callback and
  backend execution.
- `engine.native`: request conversion, call-lock acquisition, ownership and
  cancellation registration, the adapter call, result conversion and cleanup;
  request-memory reports are timed separately.
- `engine.native.allocator`: allocation (header checks, ledger lock, ownership
  checks, pool allocation and accounting) and free (identity checks, the
  required synchronization, pool free, logging and accounting).
  `synchronize_callback` times an adapter's explicit request to the host
  synchronizer, separate from the synchronization inside a free.

Spans include CPU work and device waits, not GPU-kernel time; queue-wait
metrics and client durations cover the rest. Nested spans are already inside
their parents, so do not add them up.

Native and adapter records share the ABI request ID, and single-request
allocations and frees carry the validated ID. Dispatch records, model and
batch allocations, invalid calls and synchronization callbacks use `0`; match
those by time, which works for serial workloads. Each collector reports its
own clock origin. Allocator sequence numbers count callbacks, not requests, and
the allocator collector can reach its limit before the inference collector.
Error paths keep partial timings.

Each collector keeps at most 8,192 records over its lifetime and records only
operation names, numeric IDs and durations: no tensors, prompts, session IDs
or user metadata. Disabled collectors do no work. Records stay in memory until
the model is unloaded, which writes them as `KAPSL_REQUEST_PROFILE` JSON lines
at info level; stopping the process abruptly loses them.

`integrations/ort/conformance/analyze_request_profile.py` in
`kapsl-integrations` analyzes the logs. Its defaults
(`--warmups 40 --requests-per-trial 1000`) assume serial inference trials, not
allocator callbacks. Keep the raw logs, binary, source and model hashes, and
host observations with the results. For comparison, the ORT integration's
ignored test `profile_cpu_adapter_without_engine` times the CPU adapter
without the engine.
