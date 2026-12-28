# Memory release levels and reclaim: design

Status: the levels, the planner and its triggers are built, over the two
levels that backends support today (`kv` and `unload`). The planner is a pure
function in `kapsl-engine-core/src/runtime/memory/reclaim.rs`;
`runtime/model/reclaim.rs` gathers its inputs from the live runtime, runs the
plans, and owns the triggers. Not built: the autoscaler asking the planner,
the `offload` and `discard` levels, and a rebalancer (see "Open items"). What
operators see and set is in
[Releasing memory when it is short](../configuration.md#releasing-memory-when-it-is-short).

## Release levels

A level applies to one replica, and each level frees everything the one
before it frees (`ReleaseLevel`).

| Level | Frees | Keeps | The next request pays | Built |
|---|---|---|---|---|
| L1 `kv` | KV blocks no sequence holds, or unused ONNX working memory: as much as the need calls for, down to the pool's floor | weights, process, CUDA context and graphs | nothing up front; the pool grows again on demand | every elastic pool: vLLM, SGLang and llama.cpp KV, ONNX working memory |
| L2 `offload` | all GPU memory of the replica except its CUDA context | process, context, weights in pinned host RAM | copying the weights back | no |
| L3 `discard` | as L2, with no host copy | process, context | reading the weights again; no process start or compile | no |
| L4 `unload` | the whole replica | registration, package path, settings | a full load | every backend |
| L5 `device` | the runtime pool and context on one GPU | nothing on that GPU | pool creation, then a full load | follows L4 |

- **L1 takes only memory that nothing uses.** What that means depends on who
  runs the pool:
  - A vLLM or SGLang pool is a trim candidate only while its participant holds
    no sequence (`kv_trim_candidate` in `kapsl-managed-host/src/kv_pool.rs`),
    and a reclaim trim never asks a connector to drain a busy tail, even one
    that can. The trim target is rounded to the pool's alignment.
  - A pool inside the engine (llama.cpp KV, ONNX working memory) can be trimmed
    while its model serves. It keeps what is in use and the room held for
    running requests, and offers the mapped segments above that
    (`trim_candidate` in `runtime/memory/elastic_kv/region.rs`).

  Pools give up whole mapped segments, so one can end off the target.
- **L4 needs a quiet model**: no request in flight and none queued. The
  executor claims the model's activity in the same step that proves it idle,
  as the idle unloader does, and marks a stopped model idle-unloaded so
  `--idle-reload` brings it back. Removing an extra replica is L4 on that
  replica; extra replicas go before the primary, highest replica ID first.
- **L5 is never chosen.** The device pool goes back to the driver once its
  last consumer stops (`DeviceMemoryManager::try_reclaim_pool`).
- **Victims are checked again under their lifecycle lock**, taken with
  `try_lock_lifecycle`, so reclaim never waits on another operation and
  skips a model whose load, stop, swap or scale is running.

## Decisions

1. **One planner for every trigger.** `plan_reclaim` takes the loaded models,
   the need per domain, the trigger and the policy, and returns a
   `ReclaimPlan` of steps plus the shortfall they do not cover. Reason: the
   arbiter it replaced stopped one victim, retried the whole load, and
   repeated up to 32 times; it could stop several models and still fail.
2. **Plan the whole release before doing any of it.** For a refused load,
   only a plan that covers the whole shortfall runs, in at most
   `MAX_ADMISSION_RECLAIM_ROUNDS` (4) rounds of reclaim and retry. Pressure
   runs a partial plan, because any memory given back helps. The executor
   stops early once the need is met, and after each step waits until nine
   tenths of the planned bytes have left the ledger (at most 5 s), so the next
   check sees the room.
3. **L1 before L4.** Trimming KV slack costs no service, so all of it is taken
   first, the pool with the most to give first.
4. **Priority weight is a hard order, not a factor in the price.** Weights come
   from `scheduling.priority_weight` or `KAPSL_MODEL_PRIORITY_WEIGHTS`
   (`resolve_model_priority_weight`), default 1. Reason: as a factor, a
   weight-10 model idle for an hour would be unloaded before a weight-1 model
   idle for five minutes, and operators set weights to say "release this one
   last".
5. **Within one weight, the cheapest reload per useful byte goes first.** The
   expected cost is `0.5^(idle / half-life) × reload time`, with a 300 s
   half-life. Reload time is the model's last measured load, else the median
   of measured loads on this host, else 30 s. Ties go to more useful bytes,
   then longer idle, then lower model ID. This is the GreedyDual-Size idea
   from cache eviction: cost of a miss over size, with ageing.
6. **Equal weight may be unloaded once idle long enough.** For a model of
   weight W that needs memory: KV may be trimmed from weight W or lower;
   models of lower weight may be unloaded, and models of weight W once idle
   for `--reclaim-idle-floor-seconds` (300 s); higher weights are never
   touched. Reason: every model has weight 1 by default, so "lower only"
   would never reclaim anything. The requester is never its own victim.
7. **Refused KV growth is a trigger** (`ReclaimTrigger::KvGrowth`), with the
   growing model's weight. Without it, a model whose slack was taken could not
   get it back. It may not take KV from a pool of its own weight that grew in
   the last 30 s (`kv_growth_guard`). Reason: two busy models of one weight
   otherwise trimmed each other in the instants between requests, and the
   same 1.9 GB changed hands every few seconds.
8. **Pressure is opt-in as a whole** (`--reclaim-on-pressure`), KV trims
   included, because elastic pools already shrink on their own when idle.
   It checks every 5 s, starts at 92% of a device's budget, releases down to
   85%, and waits 30 s between releases. Use beyond a budget that a co-tenant
   has squeezed counts as need. Under pressure a model is eligible once idle
   for the idle floor (any idle model with the floor off), lowest weight
   first. No model is unloaded while a load runs, and for 120 s after a load
   pressure is put down to that model (`ReclaimTrigger::Pressure {
   after_load }`): it takes only from that weight or lower, and the new model
   is the last one stopped, never while it serves (issue #572: before, a
   weight-1 start stopped a busy weight-4 model in a gap between requests).
   A model stopped by pressure, or for a refused load, is preempted
   (`StoppedFor::Pressure` / `StoppedFor::Model`): 503 + `Retry-After`, and
   the reclaim task loads it again; for pressure only once the device stays
   at or below 85% with it.
9. **Participant KV counts toward its model.** The KV of a vLLM or SGLang pack
   is charged to an external participant owner, not to the model. The planner
   adds each participant's ledger rows to its model and replica; without that,
   stopping such a model looked as if it freed little.
10. **A load may drain a busy model of a lower weight** (issue #546,
    `ReclaimAction::DrainModel`, `--preempt-grace-seconds`, default 30 s).
    A higher weight is permission to preempt, as pod priority is in
    Kubernetes; before, the weight counted only while the other model
    happened to be quiet. It is the last tier of a `Demand` plan, after KV
    slack and idle models, and it counts in the all-or-nothing check. Only a
    strictly lower weight is drained, and only for a load: KV growth,
    pressure, and a model that starts with the runtime never drain. An idle
    model that the drains made unnecessary is taken out of the plan again.
    The drain closes the model to new requests, waits the grace period for
    the requests in flight, cancels the rest, waits up to 10 s for them to
    end, and stops the model. A busy model goes as a whole, because requests
    are counted per model and not per replica. The stopped model is marked
    preempted, not idle-unloaded: a request must not reload it, since its
    lower weight could not win the memory back and each attempt would fail.
    The reclaim task looks every 15 s and loads it again once the memory it
    held is free, taking idle KV memory only (`LoadReclaim::KvOnly`).

## Triggers

| Trigger | Source | Notes |
|---|---|---|
| `Demand` | a model load refused for memory: the start API and idle reload (`load_model_with_reclaim`) | the load is retried after the plan runs; the only trigger that drains a busy model |
| `StartupLoad` | a model that starts with the runtime, or a preempted model loaded again, was refused for memory | takes idle KV memory only and stops no model |
| `KvGrowth` | an elastic pool had no room to grow; the managed host and the engine's own pools send `KvGrowthDemand` on a channel | 10 s cooldown per model; asks only for what the waiting work needs |
| `Pressure` | the reclaim task, with `--reclaim-on-pressure` | sees processes outside Kapsl only with `KAPSL_COTENANCY_GUARD=1` |

`GET /api/system/stats` reports, under `memory_reclaim`, the settings and,
per model, its weight, idle time, reload estimate, and the bytes `kv` and
`unload` would free now.

Checked on a GPU (RTX 3090):

- 2026-12-04, two vLLM models: refused loads, refused KV growth, and pressure.
- 2026-12-15, refused KV growth: idle KV memory moved both ways between
  llama.cpp and vLLM and between llama.cpp and SGLang, in partial trims. With
  weights set, a growing vLLM model had an idle SGLang model of a lower weight
  unloaded, and a busy one left alone.

Not checked on a GPU yet: trimming ONNX working memory, the growth guard,
draining a busy model, and pressure right after a load.

## Open items

1. **The autoscaler does not free memory.** Scale-up is capped by
   `MemorySnapshot::cap_replica_target` (available bytes over the observed
   bytes per replica) and suppressed under co-tenant pressure. Proposed: on a
   shortfall, estimate a replica from its load plan rather than from observed
   bytes (which live resize distorts), ask the planner with the model's
   weight, add as many replicas as the plan covers, and never take L4 from a
   model with queued work or a replica younger than a minimum age (120 s
   proposed).
2. **L2 `offload` and L3 `discard`.** Needs `Engine` additions in
   `kapsl-engine-api` (a minor release): `release_levels()` (default
   `[Unload]`), `release(level)` and `restore()`. Host RAM for L2 would be
   charged to the `HostPinned` domain, falling back to L3 or L4 when it does
   not fit. Per backend:
   - managed vLLM: sleep levels 1 and 2, but the connector refuses sleep mode
     for shared-pool launches, which is every managed launch. A fixed CUDA IPC
     pool cannot be released while vLLM lives, because CUDA graphs hold its
     address; a live-resize pool can shrink to its floor, but unmapping it
     fully needs a new ABI operation. On an RTX 3090 (Kapsl 0.3.1,
     2026-12-04), an idle reload of a 1.5B model took about 56 s to first
     token, while vLLM's level-1 wake took 0.3 s; the sleeping process still
     held about 1.3 GiB of GPU memory plus its KV pool.
   - managed SGLang: `release_memory_occupation` and
     `resume_memory_occupation`, which need SGLang's memory saver.
   - llama.cpp and ONNX Runtime: L1 returns their KV or working memory, but
     nothing releases the weights short of an unload.
3. **Idle ladders**, once L2 exists: per-model steps such as
   `60s → kv, 10m → offload, 1h → unload`. `--idle-unload-seconds N` would
   become the one-step ladder `N → unload`.
4. **A rebalancer** that moves memory on purpose from idle models to busy
   ones. Demand: unmet KV demand, refused growth, an autoscaler shortfall, a
   long queue. Supply: the planner over every other model, by default L1 only
   from donors above their weighted share, L2 and above only from lower
   weights. The donor's shrink finishes before the recipient's growth starts,
   so no new invariant is needed. Shares are weighted max-min when the GPU is
   contended. Guardrails: sustained demand and slack, one transfer per GPU in
   flight, a cooldown per pair. Until L1 can take from a busy vLLM or SGLang
   pool, those can give only when idle, which idle unload plus live resize
   already roughly do.
5. **L1 from a busy vLLM or SGLang pool.** A draining vLLM connector could also
   drain for reclaim, but reclaim does not ask it to. SGLang's connector only
   waits for its tail to fall free.
6. **Not built from the original design:** a per-model `reclaim = never`
   opt-out (use a higher weight instead), recency per replica (activity is
   tracked per model load), and a strict pressure mode that drains a busy
   low-weight model before an idle high-weight one.
7. **Room is measured with `grantable_bytes`,** which counts the idle part of
   the device pool as used. For a load into the pool this can release more
   than needed. Under pressure, unloading a pooled model gives memory back to
   other processes only once the last pooled model on that GPU stops.
