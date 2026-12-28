# Managed vLLM memory and bridge: design

Status: built. Managed vLLM sizes its KV cache exactly from a pre-start
memory grant, publishes a replica to routing only once its KV binding is
active, and relays OpenAI requests to vLLM as bytes. Live resize is the
default on one GPU. The code is in
the crate `kapsl-managed-host` (the vLLM lifecycle, planner and bridge)
and `kapsl-engine-core/src/runtime/kv/control/` (grants, registration,
resize). Package
settings, variables, defaults and the pinned versions are in
[Serving backend policy](../configuration.md#serving-backend-policy) and
[External KV participants](../configuration.md#external-kv-participants).

## Why

Managed vLLM used to start every process with `--gpu-memory-utilization 0.5`.
On an RTX 4090 (2026-08-26, vLLM `0.26.1rc1.dev1130+g2ec6f0d71`, connector
0.5.0), a 0.5B model got a 10.42 GiB KV cache, about 910,000 tokens. A
16-request load used under 0.5% of it, and the rest was unavailable to every
other backend. A second replica asked for another 50% of the same device.
vLLM chose the size and Kapsl learned it only afterwards, so Kapsl owned the
memory but did not decide how much.

The bridge parsed and rebuilt every request and every streamed event as JSON,
sent a `/health` request before each inference, built a new HTTP agent per
request, and ran one OS thread and an unbounded channel per stream. Against
direct vLLM with the same settings, one Kapsl replica had 4.6% lower median
output throughput and 19.6% higher median time to first token.

## Exact KV sizing

1. **Policy.** `metadata.serving.vllm.kv_cache` is parsed in `settings.rs`.
   `auto` is the default: it sizes the cache from the work the package
   declares (context length times target concurrency, plus 20% headroom).
   `fixed` takes one byte count. `legacy_fraction` and the top-level
   `gpu_memory_utilization` remain only as explicit compatibility paths.
2. **Geometry from the pinned vLLM.** `planner_run.rs` runs
   `python -m kapsl_vllm_connector.plan` from the certified environment. The
   planner builds the pinned vLLM's own cache configuration and exits before
   vLLM allocates the KV cache. It reports block size, bytes per block per
   rank, the blocks one `max_model_len` sequence needs, and a geometry digest,
   and it fails closed on a layout it cannot plan. Reason: hybrid,
   sliding-window, MLA, cache-dtype and tensor-parallel layouts differ, so a
   formula in Rust would be wrong for some models.
3. **Candidates.** `planner_grant.rs` turns the plan into whole-block
   candidates, from the full target down: the target with and without
   headroom, then one sequence fewer at a time, down to one full sequence.
   `strict` removes every candidate below the target concurrency. The context
   length is never reduced.
4. **Grant before start.** `ExternalKvCoordinator::reserve_provisional_kv_grant`
   (`runtime/kv/control/provisional.rs`) picks the first candidate that fits
   and charges it to `MemoryAuthority` in the same operation. It returns a
   single-use token bound to the participant, model fingerprint, adapter
   profile, geometry digest, authority generation and an expiry. Reason:
   concurrent model loads and replica starts would otherwise all plan against
   the same headroom, and only the authority arbitrates with llama.cpp, ONNX
   and every other consumer. The backend of a managed pack runs outside the
   engine and asks for the same grant over the KV control socket
   (`reserve_provisional`, KV ABI 1.7). The socket serves it only to a backend
   the managed pack host announced, under the pack's names and on the
   replica's devices (`runtime/kv/control/provisional_launcher.rs`).
5. **Launch.** `launch.rs` passes the grant as `--kv-cache-memory-bytes` and
   the token in `kv_connector_extra_config`. It also passes
   `--gpu-memory-utilization 0.000000001`
   (`EXACT_MODE_GPU_MEMORY_UTILIZATION_SENTINEL`): the pinned vLLM applies that
   fraction as a whole-device free-memory check at startup even when the byte
   count decides the size, and its normal default stops a second replica from
   starting beside the first. The sentinel never enters Kapsl's arithmetic.
6. **Registration adopts the charge.** The connector registers with the token;
   `runtime/kv/control/protocol.rs` checks it against the participant, profile,
   rank map, geometry digest and bytes, then moves the precharged lease to the
   provisioned backing. Nothing is released and admitted again, and nothing is
   charged twice. An expired, replayed or mismatched token is rejected before
   any allocation.
7. **The rest of the process.** `memory_report.rs` reports weights, workspace,
   a per-process overhead, and for compiled launches a CUDA graph charge; the
   KV cache is charged only through its grant.
8. **Every start plans again.** A restart (`supervisor.rs`) and every
   autoscaled replica run the planner and take a fresh grant; nothing copies
   the first replica's byte count. If the old process group cannot be reaped
   or its participant cannot be retired, the restart is abandoned and the old
   backing stays charged.

The connector replaces vLLM's KV allocation with tensor views into the
Kapsl-owned backing, so there is never a second KV allocation.

## Readiness

`ManagedVllmReplicaState` (`deployment.rs`) is `Planned`, `Starting`,
`Routable`, `Suspect` or `Stopped`. A health probe publishes `Routable` only
when `/health` answers, the KV participant is active, and the process
generation, readiness epoch and KV readiness epoch it observed are all still
current (`process.rs`). A detach or participant retirement advances the KV
readiness epoch (`ManagedKvReadinessFence`) before changing coordinator
state.

Request dispatch checks this state locally (`ensure_routable`) and sends no
health request. A transport failure marks the replica `Suspect`, and the
supervisor, which probes every 2 seconds, confirms and restarts it.

## OpenAI bridge

- **Policy first.** The OpenAI route (`kapsl-http/src/openai/chat.rs`) runs
  authentication, model resolution, admission, priority, session scoping and
  scheduling, then rewrites `model` to the served name and serialises the
  body once into an `OpenAiWireRequest` (`kapsl-engine-api`). Client
  credentials are never forwarded.
- **Bytes back.** The managed engine (`wire.rs`, `engine.rs`) relays vLLM's
  status, allowlisted headers, JSON body or SSE bytes. It does not rebuild
  completion events. vLLM enforces stop sequences and reports exact usage,
  because it receives the original parameters.
- **One pooled client per process.** `ManagedVllmHttpBridge` (`bridge.rs`)
  holds a pooled asynchronous Hyper client for streaming and readiness
  probes, and a pooled blocking client for the one-shot compatibility path,
  with timeouts set per request. SSE is decoded by polling the upstream body
  directly: there is no task, channel or thread in between, so downstream
  demand is the backpressure, and dropping the downstream stream drops the
  upstream body. Buffers are bounded.
- **Private loopback TCP** with persistent connections. A Unix socket was not
  needed to remove the main costs.
- **Rollback.** `KAPSL_VLLM_BRIDGE_MODE` selects the translated path and
  `KAPSL_VLLM_MEMORY_MODE=legacy-fraction` the fraction sizing. An exact grant
  is never reinterpreted as a fraction.

## Live resize

The elastic profile (`vllm-v1-packed-cuda-vmm/flash-attn-blnhc`, KV ABI 1.5)
is used when the KV pool is elastic. That needs `auto` mode and is the default
on one GPU, unless the package sets `min_bytes` or `strict: true`;
`metadata.serving.kv.live_resize` turns it on or off (see
[Live resizing](../configuration.md#live-resizing)). vLLM's packed KV tensor
sits at one stable virtual address range sized for `maximum_concurrency`;
Kapsl maps and unmaps its own physical CUDA VMM segments behind it
(`runtime/memory/gpu_shared_pool.rs` over the HAL's `GpuVmmRegion`). The
generic grow and shrink rules are in the
[GPU memory pool design](gpu-memory-pool.md#grow-and-shrink).

- **Order.** Growth charges the authority, maps and zeroes the segments on
  every worker, then publishes the new blocks to vLLM's scheduler. Shrink
  first takes the tail out of the scheduler, then workers unmap it, then the
  segments and their charge are released. A timeout or an ambiguous detach
  fences the replica and keeps the charge.
- **Async scheduling.** vLLM's default schedules the next batch while the
  previous one runs, so a tail block can be free in the scheduler while a
  batch scheduled earlier has yet to write it. A connector that declares
  `LIVE_RESIZE_ASYNC_SCHEDULING` acknowledges a tail retirement only after
  every worker has run every batch scheduled up to that point; for any other
  connector Kapsl launches vLLM with `--no-async-scheduling`. The planner
  resolves geometry for the same scheduling mode as the launch.
- **Draining a busy tail.** vLLM places blocks anywhere in the pool, so a
  running request can hold tail blocks. A connector that declares
  `LIVE_RESIZE_DRAINS_TAIL` takes free tail blocks out of use at once and the
  rest as their requests free them. Kapsl then admits a shrink while requests
  run, provided what they hold fits the smaller pool
  (`request_managed_resize` in `runtime/kv/control/managed_resize.rs`).
  A drain is cancelled after 120 seconds, or when a reservation is turned away
  for lack of space. With an older connector a shrink waits for a moment with
  no sequence lease.
- **Sizing.** `kv_sizing.rs` decides growth and shrink targets; managed SGLang
  uses the same rules. Growth also starts as soon as a reservation does not
  fit, without waiting for the next tick. A growth refused for memory is
  reported to reclaim (see [Memory release levels](memory-release-levels.md)).
- **Autoscaling.** The autoscaler does not add a process while the replica
  still has batching or in-place KV headroom, unless the minimum replica count
  requires it (`should_defer_process_replication` in
  `runtime/model/autoscaler.rs`).

## Acceptance

The GPU checks are run by hand on a beta before a stable release. They cover native
attention, exact memory, live resize, wire semantics, cancellation, restart,
1 to 2 to 1 scaling, llama.cpp co-residency, and the bridge against direct
vLLM with identical settings. The bridge checks
(`.github/scripts/managed_vllm_bridge_benchmark.py`) allow at most 2%
throughput loss (median and the upper end of a 95% bootstrap interval, 15
trials per point), 5 ms added median TTFT and 10 ms added p95 TTFT. The
allowlist value is produced only when every check passes.

Per-replica metrics separate requested, granted, minimum, physical, active,
idle and quarantined KV capacity, reservation state, planning reductions, and
the bridge stages (`telemetry.rs`, `bridge.rs`); see
[External KV participants](../configuration.md#external-kv-participants). NVML
device use stays a separate measurement: an idle mapped block is reusable by
its participant but is not free on the device.

## Out of scope

- Sharing weights, CUDA contexts or workspaces between processes.
- Moving KV between llama.cpp and vLLM; their cache formats differ.
- Exposing vLLM's listener. It stays on private loopback behind Kapsl.
- Another attention backend without a new certified connector profile; the
  connector's planner requires `FLASH_ATTN`.

## Open items

- Managed vLLM still runs its own lifecycle loop
  (`start_managed_vllm_supervisor`) rather than the shared
  `ManagedServerDriver` that managed SGLang uses
  (`kapsl-managed-host/src/server.rs`).
- The connector refuses vLLM sleep mode for shared-pool launches, because the
  Kapsl-owned allocation must stay exported. Sleep would give an idle model a
  fast way back without a reload (see
  [Memory release levels](memory-release-levels.md#open-items)).
- A shrink can only retire a tail. Mapping by page, so any free block can go
  back, is described in the
  [SGLang shared pool design](sglang-shared-pool.md#open-items).
- The connector runs a full `torch.cuda.synchronize` before every map and
  unmap (`kapsl_vllm_connector/shared_pool.py` in kapsl-integrations), so each
  resize costs more than it has to.
- Only tensor parallelism is certified; the connector's planner rejects
  pipeline, data and decode-context parallelism.
