# Memory release levels and pressure-driven reclaim: design

Status: phases 1 and 2 are implemented (see "Implementation status" at the
end) and GPU-checked on 2026-12-04; phases 3 to 5 are proposals. It covers
three items from the 2026-11-29 review that compared Kapsl with kvcached:

- 11: choose which model gives up memory by what it frees and how recently it
  was used, not by idle time alone;
- 12: have the autoscaler check the budget before it adds a replica, and free
  memory first when it has to;
- 13: move memory on purpose from idle models to busy ones.

All three need a vocabulary that the engine lacks today: how much of a
replica is released. This document defines it first.

Date: 2026-12-04. Code references are to develop at a22be7b.

## Decision in brief

1. **Define five release levels for a replica**, ordered by what it keeps:
   `kv`, `offload`, `discard`, `unload`, and `device` (the last one applies
   to the whole GPU). Every reclaim decision chooses a replica and a level,
   not just a model.
2. **Price every option the same way**: bytes freed, read from the ledger by
   allocation class, against the expected delay of bringing the replica back
   (resume time × chance it is needed soon × priority weight). One planner
   makes this choice for every caller: admission failure, memory pressure,
   the autoscaler, and the rebalancer.
3. **Priority is a hard order, not a factor in the price.** A model with a
   lower priority weight always gives up weights or replicas (L2 and above)
   before a model with a higher one. Price, recency, and size only order
   models of the same weight. Releasing KV slack (L1) has no service cost, so
   it is taken first, but never from a higher-weight model to serve a
   lower-weight one.
4. **Plan the whole release before doing any of it.** Act only when the
   chosen set covers the shortfall. Today the arbiter stops one victim, retries
   the load, and may stop several models and still fail.
5. **Ship in phases.** Levels and measurements come first, with no change in
   behaviour. The planner then works over the levels that already exist
   (`kv`, `unload`). The new `offload` and `discard` levels need SDK and
   backend work and GPU checks, so they come later.

## What exists today

- **Idle unload** (#276, #281, `runtime/model/idle_unload.rs`). A per-model
  timer stops the whole model (every replica), with optional reload on the
  next request. It does not look at memory: it fires on an empty GPU too, and
  does nothing for a busy GPU until the timer runs out.
- **Priority arbiter** (`runtime/memory/priority.rs`,
  `runtime/model/lifecycle.rs`). Runs only after a typed admission failure
  (`MemoryAdmissionFailure`, which carries the requested bytes per domain).
  Candidates have strictly lower weight, share the failed domain, and have an
  empty queue. They are ordered by weight, then by bytes held (largest
  first). The victim's highest extra replica is removed first; with none
  left, the model is stopped. One victim per call; `load_model_with_reclaim`
  retries the full load after each one, up to 32 times. Recency is ignored,
  and nothing checks that the victim's bytes cover the shortfall.
- **Live KV resize** (`supervise_managed_vllm_live_resize` in
  `kapsl-managed-servers/src/supervisor.rs`). Managed vLLM only, in auto mode. Grows at 80%
  block use or on unmet demand. Shrinks at 25% or less after 60 s, one step
  (sequence blocks × target concurrency) at a time, never below the floor
  (`minimum_block_count`, the smallest certified plan). A shrink is admitted
  only while the participant holds no sequence lease, because only then is
  the tail known to be free (`request_managed_vllm_resize` in
  `runtime/kv/control/managed_resize.rs`). A growth refused for capacity is
  logged as "not admitted" and nothing else happens.
- **Autoscaler** (`runtime/model/autoscaler.rs`, 10 s tick). Scale-up is
  capped by `MemorySnapshot::cap_replica_target`: available bytes divided by
  the observed bytes per existing replica. It is suppressed while a co-tenant
  process squeezes the GPU. It never frees memory to make room.
- **Device pool**: returned to the driver only after the last consumer on
  that GPU has gone (`DeviceMemoryManager::try_reclaim_pool`).
- **Ledger classes**: every row has a `MemoryAllocationClass`
  (`PersistentWeights`, `ModelSession`, `KvCache`, `TransientWorkspace`,
  `BlockTable`, `RequestTransient`, `ExternallyOwned`, `RuntimeOverhead`), so
  the bytes a level would free can be read from one snapshot.
- **Engine trait** (`kapsl-engine-api`): `unload()` only, plus
  `stage()`/`swap()` for weight hot-swap, which only the native backend
  implements. There is no partial release.
- **Priority weight** (`resolve_model_priority_weight` in
  `runtime/config/mod.rs`): per model, from `KAPSL_MODEL_PRIORITY_WEIGHTS`
  or the package's `scheduling.priority_weight`, default 1. Only the arbiter
  reads it for memory, and only as a strict "lower than the requester" test.
  With the default, every model has weight 1, so the arbiter never reclaims
  anything.
- **Activity** (`runtime/model/activity.rs`): per installed load of a model:
  requests in flight and the time of the last request. There is no
  per-replica recency, no request rate, and no record of how long a load
  took.

## Release levels

A level applies to one replica. Each level frees everything the level before
it frees.

| Level | Name | Frees | Keeps | The next request pays | Ledger classes freed | Today |
|---|---|---|---|---|---|---|
| L0 | `serving` | nothing | everything | nothing | none | |
| L1 | `kv` | KV blocks no sequence holds, down to the floor (their prefix cache goes too) | weights, process, CUDA context and graphs, the floor | nothing up front; growth maps pages when demand returns | part of `KvCache`, `BlockTable` | managed vLLM live resize, only with zero leases |
| L2 | `offload` | all GPU memory of the replica except its CUDA context | process, CUDA context, weights copied to pinned host RAM | copy the weights back over PCIe and map KV | `KvCache`, `PersistentWeights`, `ModelSession`, `TransientWorkspace`, `BlockTable` | none |
| L3 | `discard` | same as L2, with no host copy | process, CUDA context | read the weights again (disk or page cache); no process start, no compile | as L2; no host RAM charged | none |
| L4 | `unload` | the whole replica; its process exits | registration, package path, placement, settings | a full load: process start, weights, compile, CUDA graph capture | every row of the owner | stop API, idle unload, priority arbiter, autoscaler scale-down |
| L5 | `device` | the runtime's pool and CUDA context on one GPU | nothing on that GPU | pool creation, then a full load | `RuntimeOverhead` and the pool backing | automatic after the last model on the GPU stops |

How these map to the words used when the levels were requested:
"only KV cache" is L1. "Model" is L2 to L4; in all three the weights leave
the GPU, and they differ in what stays behind to make the return fast.
"Full" is L4 for one model and L5 for a whole GPU.

Rules:

- **L1 may run while the replica serves**, because it frees only blocks no
  sequence holds. It leaves the replica some headroom: it frees down to
  `max(floor, leased blocks × 1.25)`, so a busy replica does not immediately
  grow back.
- **L2 to L4 need a quiet replica**: no request in flight, none queued. The
  replica is closed to new requests first, with the same activity claim the
  idle unloader uses. A request that arrives for a replica at L2 or L3 waits
  for the restore, as idle reload already does at L4.
- **Removing an extra replica is L4** on that replica. L4 on the primary is
  "model stopped".
- **L5 is never chosen.** It follows once every owner on a GPU is at L4. The
  planner counts its bytes only when the victim is the last owner on that
  GPU.
- **Backends declare the levels they support.** A level a backend lacks is
  skipped and the planner moves up to the next one it supports. Every backend
  supports L4. Proposed `Engine` additions, with defaults that keep every
  existing backend compiling: `release_levels() -> &[ReleaseLevel]`
  (default: `[Unload]`), `release(level)`, and `restore()`. Additive, so a
  minor `kapsl-engine-api` release.
- **Host RAM for L2 is charged** to the host domain (`HostPinned`) in the
  ledger. When it does not fit, the planner uses L3 or L4 instead.

Expected support per backend. Every cell beyond L4 is unverified and needs a
GPU check:

| Backend | L1 `kv` | L2 `offload` | L3 `discard` |
|---|---|---|---|
| managed vLLM | yes; tail-only until the drain work lands | vLLM sleep level 1 (behind `VLLM_SERVER_DEV_MODE=1` in the pinned vLLM). Blocked today: the connector refuses `enable_sleep_mode` for shared-pool launches, which is every managed launch. A fixed (CUDA IPC) KV pool cannot be released while vLLM lives, because CUDA graphs hold its address; a live-resize pool can, first by shrinking to its floor, later by unmapping fully through a Kapsl sleep backend (a new ABI operation). See backlog item 14 | vLLM sleep level 2, same blocker |
| managed SGLang | no: an opaque participant until it gets the elastic profile | SGLang's `release_memory_occupation` / `resume_memory_occupation` (needs its memory saver) | to check |
| native (kapsl-llm) | to check: depends on how its paged KV is backed | the existing `stage()`/`swap()` path already moves weights through host RAM | to check |
| llama.cpp pack | no (the context's KV is fixed at creation) | no | no |
| ONNX Runtime | no KV; arena trim at most | no | no |

## Item 11: choosing what to release

### Pricing one option

For each eligible replica `r` and each level `l` it supports above its
current one:

- `freed(r, l)`: bytes released in the domain that is short. For L2 to L4,
  the sum of `r`'s ledger rows in the classes listed above. For L1, the
  blocks above the headroom line times the block size, taken from the KV
  snapshot rather than the ledger (the ledger row is the mapped size).
- `resume(r, l)`: seconds to come back. L1: 0. L2: weight bytes divided by
  host-to-device bandwidth (assume 10 GB/s until measured). L3: the measured
  weight-load time. L4: the model's last measured load time. Load time is
  not recorded today; phase 1 adds it. Before the first measured load, use
  the median of loads measured on this host, or 30 s when there are none.
- `reuse(r)`: the chance the replica is needed soon. Start with recency:
  `2^(-idle / half_life)`, half-life 5 minutes, configurable. A replica with
  a request in flight scores 1. Request rate can be added later.
`cost(r, l) = reuse(r) × resume(r, l)`: expected seconds of delay for
users. Priority weight is deliberately not a factor here; it decides the
order before the price does (next section). Within one weight, rank options
by `cost / freed`, lowest first. Ties break by larger `freed`, then longer
idle, then higher replica id, then lower model id, so the order is
deterministic. This is the GreedyDual-Size idea from cache eviction: cost of
a miss over size, with an ageing term.

### Priority

Weight could instead be a factor in the cost, but that would let a weight-10
model idle for an hour (reuse about 0.0002) be unloaded before a weight-1
model idle for five minutes (reuse 0.5). Operators set weights to say
"release this one last", so the weight is a hard order instead.

Options are taken in this order, lowest first:

1. L1 from models the trigger may trim (table below). L1 does not affect service,
   so all of it is taken before anything is stopped.
2. L2 to L4, by weight from lowest to highest.
3. Within one weight, by `cost / freed`.

So the only replica of a weight-1 model is stopped before the third replica
of a weight-5 model. The existing arbiter already behaves this way. Within
one model, extra replicas still go before the primary.

Which models each trigger may take from, for a requester of weight `w`:

| Trigger | L1 (KV slack) | L2 to L4 |
|---|---|---|
| Admission failure, autoscaler shortfall, KV growth refused | weight ≤ `w` | weight < `w`; weight = `w` only when idle at least `--reclaim-idle-floor` (proposed 5 minutes); never above `w` |
| Pressure from outside Kapsl (watermark, co-tenant) | every model | every model, lowest weight first; a higher weight is touched only when no lower-weight model can give more |
| Idle timer or ladder | that model only | that model only; set by the operator, so weight does not apply |
| Rebalancer (item 13) | only from models above their weighted share | only from lower weight, as for admission |

Other rules:

- The requesting model is never its own victim.
- A model can opt out with a per-model `reclaim = never`.
- A replica whose model holds the lifecycle lock is skipped, as today.
- A replica with queued or in-flight work is offered at L1 only, whatever its
  weight. Under outside pressure this means an idle high-weight model can go
  before a busy low-weight one. A stricter optional mode would close the busy
  low-weight model to new requests, wait a bounded time for its requests to
  finish, and unload it first.
- **KV growth refused for capacity becomes a trigger** in phase 2, with the
  growing model's weight. Without it, a model whose KV slack was taken (by
  an equal-weight model, or under outside pressure) could not get it back
  when its demand returns: its growth would just be refused.

### Planning

```
need    = requested - available        (per short domain)
options = every eligible (replica, level) with freed > 0
plan    = []
while need > 0 and options remain:
    take the next option in priority order (L1, then weight, then cost / freed)
    if the plan already holds a lower level for that replica,
        replace it and count only the extra bytes
    need -= the bytes it adds
if need > 0: release nothing and report what was short
else: run the plan, L1 first; recheck availability after each step
      and stop early once the shortfall is covered
```

### Triggers

1. **Admission failure** (exists). The planner replaces
   `reclaim_candidates` and the one-victim loop in `load_model_with_reclaim`.
   The load is retried once the plan has run.
2. **Memory pressure** (new, opt-in): device use at or above a high
   watermark (proposed 92%), or a co-tenant squeezing the GPU (the existing
   `foreign_pressure_active`). Need = the bytes to get back to the low
   watermark (85%). Checked on a periodic tick. The two watermarks plus a
   cooldown keep it from oscillating. This is the training-plus-inference
   case that idle unload was built for, now driven by need rather than by a
   clock.
3. **Idle ladder** (optional, once L2 exists): per model, a list of
   `(idle time, level)` steps such as `60s → kv, 10m → offload, 1h → unload`.
   Today's `--idle-unload-seconds N` becomes the one-step ladder
   `N → unload`, so existing settings keep working.

## Item 12: the autoscaler checks the budget first

On a scale-up decision for model `M` (weight `w`) that wants `k` more
replicas:

1. **Estimate one replica from its load plan** (planned bytes per domain),
   not from the observed bytes of existing replicas, which under live resize
   can be far from what a new replica takes. Keep today's estimate as the
   fallback.
2. **Shortfall** = `k × per-replica − available`, per domain. With none,
   scale as today.
3. **Managed vLLM with live resize grows KV before adding a process**; this
   deferral already exists.
4. **Ask the planner** for the shortfall with requester weight `w`, levels L1
   to L4, under the priority rules above. When the plan covers at least one
   replica, run it and add as many replicas as were covered. Otherwise cap as
   today, and log once what blocked it.
5. **Do not thrash**:
   - a model with queued work is never a victim at L2 to L4 (exists in
     spirit: the arbiter skips non-empty queues), so two busy models never
     take each other's replicas;
   - a replica younger than a minimum lifetime (proposed 120 s) is not an L4
     victim for scale-up;
   - scale-up stays suppressed under co-tenant pressure (exists).

## Item 13: moving memory between models on purpose

The foundation exists: one memory authority per GPU, Kapsl-owned elastic KV
pools mapped in 2 MiB granules, live resize, and an unmet-demand signal.

A rebalancer task pairs demand with supply:

- **Demand** for a recipient: unmet KV demand (exists); a KV growth refused
  for capacity (today only logged; record it as demand with a byte count); a
  shortfall from the autoscaler (item 12); a queue above threshold.
- **Supply**: the planner over every other model, with need = the
  recipient's demand. For KV-to-KV moves, only L1 by default (no effect on
  the donor's service), and only from donors above their weighted share. L2
  and above only from donors of lower weight than the recipient, as the
  priority table says. A lower-weight recipient never takes memory a
  higher-weight model needs to reach its share.
- **Transfer**: the donor's shrink finishes (pages unmapped, its charge
  released), then the recipient's growth runs (charge first, then map). Both
  go through the authority one after the other, so no new invariant is
  needed. Each move is recorded as a transfer event (from, to, bytes, reason)
  for the log and a counter such as
  `kapsl_memory_transfer_bytes_total{from,to,reason}`.
- **Targets**: every model keeps its floor (as today). When the GPU is
  contended, KV budget is shared in proportion to weight (weighted max-min).
  A donor is a model above its share whose slack is free; a recipient is
  below its share and has demand, or above it when nobody else wants the
  memory, so nothing sits idle.
- **Guardrails**: the donor has to be under its shrink threshold for some
  time and the recipient has to show demand for some time; one transfer in
  flight per GPU; a cooldown per donor-recipient pair; a donor that refuses
  (its shrink is not admitted) is skipped for a while.

What limits it:

- L1 only gives back a free tail, and the tail is known to be free only with
  zero leases. Until the drain work (`feat/kv-drain-tail-shrink`) and, later,
  page-anywhere mapping (decision 3 in `SGLANG_SHARED_POOL_DESIGN.md`) land,
  only idle donors can give. Idle unload plus live resize already roughly do
  that; what this item adds first is the explicit pairing and the fair
  shares.
- The connector runs a full `torch.cuda.synchronize` before every map and
  unmap (`shared_pool.py`), so each transfer costs more than it has to. The
  memory-pressure and resize-cost benchmarks are still missing; run them
  before tuning any of the thresholds above.

## Phases

| Phase | Scope | Repos | Behaviour change | Checked by |
|---|---|---|---|---|
| 0 | Missing benchmarks (memory pressure, resize cost); tail drain shrink | engine | none (drain is separate work) | GPU (Vast) |
| 1 | `ReleaseLevel` type; per-level reclaimable bytes from the ledger; record load time per model; show both in the memory API and metrics | engine | none | unit tests |
| 2 | Item 11: planner over L1 and L4 with the priority order; replaces the arbiter's ranking and one-victim loop; KV-growth-refused trigger; opt-in pressure trigger | engine | admission reclaim ranks by cost per byte and plans before acting | unit tests; GPU with two models and an outside allocator |
| 3 | Item 12: the autoscaler asks the planner on a shortfall | engine | opt-in | unit tests; GPU |
| 4 | L2 and L3: `Engine` additions, managed vLLM sleep mode, native stage/swap | sdk (minor release), integrations, engine | new levels | GPU, per backend |
| 5 | Item 13: rebalancer with fair shares | engine | opt-in | GPU benchmark against kvcached |

Phases 1 to 3 need no SDK release. Phase 4 does, and is the only one that
changes the backend contract.

## Open questions

1. When one model's load or growth needs memory, may Kapsl release an idle
   model of equal weight, or only lower-weight ones? Every model has weight
   1 by default, so "only lower" keeps today's behaviour: nothing is ever
   reclaimed. Proposed: equal weight once idle for 5 minutes; higher weight
   never.
2. Under pressure from outside Kapsl, should a busy low-weight model be
   drained and unloaded before an idle high-weight one (the stricter mode
   above)? Proposed: not by default; offer it as an option.
3. Should L2 and above under pressure be opt-in? Proposed: yes
   (`--reclaim-on-pressure`), because it stops models that users started. L1
   stays automatic, as live resize already is.
4. How much host RAM may offloaded weights use? Proposed: the host domain's
   existing budget; when it does not fit, fall back to L3 or L4.
5. Once L2 exists, should idle timers become idle ladders by default?

## Implementation status

Phases 1 and 2, on engine branch `feat/memory-release-levels` (2026-12-04):

- `runtime/memory/reclaim.rs`: `ReleaseLevel`, and the planner
  (`plan_reclaim`) as a pure function with unit tests: L1 first, then L4 by
  weight, then by expected reload cost per useful byte; extra replicas
  before the primary; the plan reports its shortfall.
- `runtime/model/reclaim.rs`: gathers the planner's inputs from the live
  runtime and runs plans. A victim is checked again under its lifecycle lock
  (taken with `try_lock`, so reclaim never waits on another operation), and
  a stopped model is marked idle-unloaded so `--idle-reload` brings it back.
- Triggers: a refused load (replaces the arbiter's one-victim loop in
  `load_model_with_reclaim`; at most 4 rounds); a managed vLLM KV growth
  refused for capacity (the supervisor reports it on a channel; 10 s
  cooldown per model); and opt-in pressure (`--reclaim-on-pressure`, 5 s
  checks, 30 s cooldown).
- Load times are recorded per model (start API, idle reload, startup,
  replica scale-up). `GET /api/system/stats` reports `memory_reclaim`:
  settings, and per model its weight, idle time, reload estimate, and the
  bytes `kv` and `unload` would free.
- Flags: `--reclaim-idle-floor-seconds` (default 300, `0` allows only lower
  weights) and `--reclaim-on-pressure`. User docs: "Releasing memory when it
  is short" in `docs/configuration.md`.

Decisions on the open questions:

1. Equal weight is released once idle past the floor (default 5 minutes,
   configurable, `0` turns it off). Higher weight never.
2. The strict mode (drain a busy low-weight model) is not built.
3. The whole pressure trigger is opt-in, KV trims included: live resize
   already trims idle KV on its own schedule.
4. and 5. wait for L2.

Differences from the design above:

- No per-model `reclaim = never`; give a model a higher weight instead.
- Recency is per model, not per replica: activity is tracked per load.
- L1 exists only for managed vLLM with live resize, and only while the
  replica holds no sequence lease (tail-only shrink).

Found and fixed on the way:

- Managed vLLM and SGLang KV is charged to an external participant owner,
  not to the model, so the old arbiter undercounted what stopping such a
  model frees, often most of it. The planner adds each participant's rows
  to its model and replica.
- The old loop retried a full load after each single victim, up to 32
  times, and could stop several models and still fail.
- The arbiter's per-registration domains and the failure's domain list were
  only read by the old ranking; they are gone. Ledger rows are the source of
  truth for what a model holds.

GPU check (2026-12-04, RTX 3090, managed vLLM Qwen2.5 0.5B at weight 1 and
1.5B at weight 5): a refused load trimmed the 1.5B model's KV and unloaded
the 0.5B one; a load nothing could cover released nothing; a weight-1
reload did not evict weight 5 and succeeded once room was made; refused KV
growth unloaded the weight-1 model. Fixed after it:

- A pressure release stopped as soon as use fell under the 92% trigger,
  not at the 85% target; it now runs to 85%.
- Pressure counted use as budget minus room, which stops at the budget. A
  co-tenant squeezing the budget below Kapsl's use therefore looked like a
  small need, and each 30 s round released one step. Pressure, and the
  shortfall of a load, now count use beyond the budget.
- After an unload the executor stopped waiting at the first drop in use,
  the KV lease, so it logged a fraction of what was freed and checked the
  next step before the weights were gone. It now waits for most of the
  planned bytes, at most 5 s.
- The co-tenancy guard counted Kapsl's own managed vLLM processes as a
  co-tenant (7 GB with nothing else on the GPU), so `--reclaim-on-pressure`
  with the guard unloaded a weight-5 model that a correct count would have
  kept. Kapsl's descendant processes are no longer counted.

Limits:

- Room is measured with `grantable_bytes`, which counts the idle part of the
  device pool as used. For a load into the pool this can overstate the need
  and release somewhat more than necessary. For a load outside the pool
  (managed vLLM) it is what actually matters, and reclaim keeps releasing,
  one round at a time, until the pool's last consumer stops and the pool
  goes back to the driver.
- Under pressure, unloading a pooled model gives memory back to other
  processes only once the GPU's last pooled model stops.
- Not GPU-verified. The check to run: two models plus an outside allocator
  on one GPU, covering a refused load, refused KV growth, and pressure.

Changed for issues #326 and #327 (unit-tested, not GPU-verified):

- A KV trim releases only the blocks the need calls for, rounded to the
  pool's alignment, not everything above the floor. A pool gives up whole
  mapped segments, so it can end below the planned target; the log line
  reports the size reached.
- A refused KV growth is its own trigger (`ReclaimTrigger::KvGrowth`). It
  may take what a refused load may, except KV from a pool of its own weight
  that grew in the last 30 seconds. Without that, two busy models of one
  weight trimmed each other in the instants between requests, and the same
  1.9 GB changed hands every few seconds.
- Live resize grows by one full-length sequence, or a quarter of the pool
  when that is more, instead of sequence blocks × target concurrency, and
  shrinks to what is leased plus room (`kapsl-managed-servers/src/kv_sizing.rs`). A
  growth refused for memory is tried again for only the blocks the waiting
  reservation needs, and only that much is asked of reclaim. Growth at the
  utilization threshold, with no reservation waiting, asks reclaim for
  nothing.
- L1 is still tail-only: a pool is trimmed only while it holds no sequence.

Managed SGLang joined on 2026-12-07 (unit-tested, not GPU-verified):

- An elastic SGLang pool (`metadata.serving.sglang.live_resize`) reports a
  refused growth on the same channel and by the same rule
  (`PoolReading::reclaim_growth`), so it can take memory from other models.
- It is also an L1 candidate, trimmed only while the server holds no lease,
  as its own supervisor shrinks it. The trim goes to whichever managed
  deployment registered the participant.
