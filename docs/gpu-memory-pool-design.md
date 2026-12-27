# GPU memory: one pool per device, several backing regions

This is a design document for people who work on the engine. To run models or
set GPU memory limits, read
[GPU memory and shared KV](../kapsl-runtime/docs/configuration.md#gpu-memory-and-shared-kv)
instead.

Each managed CUDA device has one `GpuDevicePool`
(`kapsl-engine-core/src/runtime/memory/gpu_pool.rs`) that owns that device's
physical regions. The regions themselves are `GpuArenaRegion`, `GpuIpcRegion`
and `GpuVmmRegion` in
[`kapsl-hal`](https://github.com/kapsl-runtime/kapsl-sdk/tree/main/crates/kapsl-hal)
(the engine pins an exact version in its `Cargo.toml`). Admission and device
budgets stay with `MemoryAuthority`. Elastic regions grow and shrink with use,
and give memory back when another model needs it (see
[Memory release levels](../kapsl-runtime/docs/MEMORY_RELEASE_LEVELS_DESIGN.md)).
The local arena keeps its size while models use it (see "Open items"). The
scope is Kapsl-managed CUDA memory.

## Model

```mermaid
flowchart TD
    A[MemoryAuthority: admission, budgets, leases]
    A --> D[DeviceMemoryManager]
    D --> P[GpuDevicePool: one per managed device]
    P --> R1[GpuArenaRegion: local fixed backing]
    P --> R2[GpuIpcRegion: isolated fixed backing]
    P --> R3[GpuVmmRegion: isolated elastic backing]
    R1 --> L[llama.cpp fixed KV]
    R1 --> O[Fixed ONNX memory and native CUDA allocations]
    R2 --> V1[managed vLLM fixed KV]
    R3 --> V2[managed vLLM and SGLang elastic KV]
    R3 --> L2[llama.cpp elastic KV]
    R3 --> O2[ONNX elastic memory]
    A --> E[Claims for memory that backends allocate themselves]
```

Backends allocate some GPU memory themselves, such as the weights inside a
vLLM process. Kapsl cannot resize it, but it is still charged to the budget, as a claim.

Decisions:

- **One budget per GPU, not one per backend type.** Static splits waste memory:
  in a 2026-11-25 benchmark on a 24 GB card, three models with static splits
  held 21.6 to 23.9 GB while idle, against 11.3 GB with Kapsl live resize.
  What moves between replicas is physical memory (2 MiB granules), not KV
  blocks, because the KV layout belongs to the model.
- **No allocation that every backend attaches to.** CUDA IPC exports a whole
  allocation, so an importer would see every other model's data. Memory shared
  with another process always gets a region of its own, never part of the
  arena.
- **`kapsl-hal` does the physical GPU operations; the engine decides.**
  Budgets, model ownership, KV layout and resizing stay in
  `kapsl-engine-core`.

## Grants and leases

| Concept | Meaning | Example |
| --- | --- | --- |
| Budget grant | Permission to commit more physical capacity | Admit another 2 GiB of KV backing |
| Region lease | The right to use one compatible region | A vLLM worker's exported KV region |
| Allocation lease | A byte extent inside a region | An ONNX tensor or a llama.cpp KV block table |

The arena can serve many local allocation leases. Every other region is leased
whole:

- A region shared with another process goes to that process, which hands out
  the blocks. vLLM and SGLang keep their native block allocators and make no
  call to Kapsl per block.
- An elastic region used inside the engine goes to an elastic pool of the
  engine (`runtime/memory/elastic_kv.rs`), which hands out blocks for
  llama.cpp KV and byte ranges for ONNX memory.

Region selection follows the request (`GpuRegionRequest`):

- `Local { owner, bytes, alignment }` takes ready capacity from an admitted
  arena. It never creates or grows backing.
- `Exported { isolation, capacity }` creates dedicated IPC backing
  (`ExportCapacity::Fixed`) or reserves a VMM virtual range
  (`ExportCapacity::Elastic`). Two parts of the engine ask for one:
  - `GpuSharedPoolProvisioner` (`runtime/memory/gpu_shared_pool.rs`), for one
    participant generation, after it has its authority grant. The region is
    shared with another process.
  - An elastic pool inside the engine (`runtime/memory/elastic_kv/vmm.rs`),
    always for a VMM range. The pool takes a grant for each part it maps, and
    despite the name nothing is exported.

How each consumer uses the pool:

| Consumer | Region | Notes |
| --- | --- | --- |
| Native governed allocator | Local arena | Region and allocation leases per workload (`kapsl-backend-host/src/native/allocator.rs`) |
| llama.cpp shared KV inside the engine, fixed | Local arena, pinned | One arena per `GpuKvPoolView`, because the view derives addresses from one base pointer; block table through an allocation lease |
| llama.cpp shared KV inside the engine, elastic (the default) | Dedicated VMM region | One per model replica; stays in the process, and holds the block table in its first blocks |
| llama.cpp shared KV, pack in a process of its own (`placement: process`, Linux) | Dedicated VMM region, shared with that process | The engine maps the memory and the pack's process imports it. With `live_resize: false` the pool starts at its largest size and keeps it; the arena is not used either way |
| ONNX Runtime, elastic (the default for CUDA models that do not generate text) | Two dedicated VMM regions | One for weights and one for the working memory of runs, per model replica; stay in the process |
| ONNX Runtime, fixed | Local arena, pinned | Registered allocator callbacks under the existing admission and client-retirement contract |
| Managed vLLM, fixed | Dedicated IPC region | One per participant, pool and device |
| Managed vLLM or SGLang, elastic | Dedicated VMM region | The default for vLLM on one GPU, and for SGLang under the conditions in [Elastic SGLang KV pool](../kapsl-runtime/docs/configuration.md#elastic-sglang-kv-pool). Stable virtual range, segments mapped and unmapped behind it; a striped SGLang pool has one region per stripe |

A backend is constructed before load admission (admission uses the plan the
constructed backend reports). Construction may therefore only bind the
device's arena (`GpuDevicePool::bind_local_arena`, which refuses a device
without one). Leases are taken once admission has passed; the llama.cpp pack
takes its lease when it creates its KV pool in `load_model`.

## Lifetimes

- Allocation leases carry identities that are never reused. Foreign-pool
  leases, wrong owners and repeated releases are rejected, so a stale handle
  cannot free a newer allocation at the same offset.
- Releasing a lease does not prove the GPU has finished with it. Release
  needs an explicit fence; a failed free keeps its extent for retry, and an
  allocation abandoned without a fence stays allocated and charged.
- Exported setup failures keep the backing and its grant together; the next
  provisioning retries the cleanup before admitting new backing. A worker
  disconnect or timeout is not proof of completion: uncertain releases stay
  quarantined and charged.
- An arena is reclaimed only when it is empty, its backend clients are
  retired, and no region or compatibility view is outstanding. The pool
  removes the catalogue entry and waits for telemetry before destroying the
  backing and releasing its charge.
- No global budget or registry lock is held across a driver call or a worker
  RPC: a transition is reserved under the lock, performed, then validated and
  committed.

### Grow and shrink

For an elastic region shared with another process, resizing is an explicit
capacity operation, never part of an ordinary allocation:

1. Grow: take an incremental grant, map and zero the new segments, export
   them, collect the worker acknowledgements, then let the scheduler use the
   capacity. Backing never becomes schedulable before every worker can
   address it.
2. Shrink: retire an aligned tail from scheduling, establish that nothing
   references it, collect the worker unmap acknowledgements after the GPU
   fences, then release the backing and only then its charge.

Acknowledgements are checked against participant, generation and stage. The
vLLM-specific protocol (async scheduling, draining a busy tail) is in
[Managed vLLM memory and bridge](../kapsl-runtime/docs/VLLM_MEMORY_AND_BRIDGE_PLAN.md#live-resize).

An elastic pool inside the engine has no workers to wait for, and grows when a
request needs more than is mapped:

1. Grow: take an incremental grant, map another segment, then hand out memory
   in it. KV blocks are cleared before they are handed out; ONNX ranges are
   not.
2. Shrink: once nothing handed out reaches into the tail, let the backend's
   host drop what still points there (llama.cpp's block table), wait for the
   GPU's queued work, unmap the tail and only then release its charge. A
   failed unmap keeps the charge until a retry succeeds.

## One budget, no double counting

Region backing, outstanding grants and backend-owned claims consume the
device's safe budget. An allocation inside backing that is already charged
does not consume it again; its logical quota still applies. A grant turns into
committed backing atomically, and a runtime-owned exported region takes over
its grant's charge rather than adding one.

Example, on a GPU with a 20 GiB safe budget:

| Charge | Physical capacity | Detail |
| --- | --- | --- |
| Backend-owned weights and workspace | 10 GiB | Outside the region allocator |
| Local arena | 4 GiB | 2 GiB allocated to consumers |
| vLLM VMM region | 2 GiB | 8 GiB virtual reservation |
| Admission headroom | 4 GiB | Before outstanding grants |

Growing vLLM by 3 GiB leaves 1 GiB of headroom. Freeing the arena's 2 GiB of
allocations makes that space reusable inside the arena, but the arena's 4 GiB
charge stays: logical free bytes are not device-free bytes.

## Observation

`MemoryAuthority::gpu_region_snapshots()` samples every region through the
pool's `GpuRegionRegistry` (`runtime/memory/gpu_regions.rs`), separately from
admission accounting and without holding the authority's operation lock. Each
backing gets an opaque process-local identity; a rematerialised arena or a new
participant generation gets a new one. IPC and VMM snapshots carry the
participant, binding, owner and generation. Arena snapshots carry per-owner
and per-class usage.

The runtime exports two gauges (`runtime/memory/gpu_region_metrics.rs`):

- `kapsl_gpu_region_bytes`, labelled `device`, `region`, `kind`, `model`,
  `replica`, `participant`, `generation` and `state`. States are `committed`,
  `mapped` and `virtual-reserved`, plus `logical-allocated`, `reusable` and
  `largest-free-range` where known. IPC and VMM regions leave the logical
  states unknown: the registry sees only their physical backing, and the
  participant or the elastic pool keeps the block accounting.
- `kapsl_gpu_region_owner_bytes`, labelled `device`, `region`, `backend`,
  `model`, `replica` and `class`, for local logical allocations.

These describe charges the ledger already holds. Do not add them to the
ledger's pooled or external bytes, or to each other. Mapped bytes do not prove
worker readiness. The registry does not show transitions: resize stages,
quarantined worker capacity and outstanding grants live in the authority and
the KV coordinator.

## Code map

Four places to start reading:

- [The per-device pool, its regions and leases](../kapsl-runtime/crates/kapsl-engine-core/src/runtime/memory/gpu_pool.rs).
  `GpuDevicePool` in `kapsl-hal` is something else: an alias of
  `GpuArenaRegion`.
- [Elastic pools inside the engine](../kapsl-runtime/crates/kapsl-engine-core/src/runtime/memory/elastic_kv.rs)
- [Pools shared with another process](../kapsl-runtime/crates/kapsl-engine-core/src/runtime/memory/gpu_shared_pool.rs)
- [The reclaim planner](../kapsl-runtime/crates/kapsl-engine-core/src/runtime/memory/reclaim.rs)

## Open items

- A local arena that can resize while models use it: [#621](https://github.com/kapsl-runtime/kapsl-engine/issues/621)
- The cost of resizing, the growth step and ready capacity: [#622](https://github.com/kapsl-runtime/kapsl-engine/issues/622)
- GPU checks across processes and under load: [#623](https://github.com/kapsl-runtime/kapsl-engine/issues/623)
