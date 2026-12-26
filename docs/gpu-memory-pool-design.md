# GPU memory: one pool per device, several backing regions

Status: built. Each managed CUDA device has one `GpuDevicePool`
(`kapsl-engine-core/src/runtime/memory/gpu_pool.rs`) that owns that device's
physical regions. The regions themselves are `GpuArenaRegion`, `GpuIpcRegion`
and `GpuVmmRegion` in `kapsl-hal` (the engine pins an exact version in its
`Cargo.toml`). Admission and device budgets stay with `MemoryAuthority`. No
capacity policy has been built yet (see "Open items"). The scope is
Kapsl-managed CUDA memory. Pool sizing and its variables are documented in
[GPU memory and shared KV](../kapsl-runtime/docs/configuration.md#gpu-memory-and-shared-kv).

## Model

```mermaid
flowchart TD
    A[MemoryAuthority: admission, budgets, leases]
    A --> D[DeviceMemoryManager]
    D --> P[GpuDevicePool: one per managed device]
    P --> R1[GpuArenaRegion: local fixed backing]
    P --> R2[GpuIpcRegion: isolated fixed backing]
    P --> R3[GpuVmmRegion: isolated elastic backing]
    R1 --> L[llama.cpp shared KV]
    R1 --> O[Governed ONNX and native CUDA allocations]
    R2 --> V1[managed vLLM fixed KV]
    R3 --> V2[managed vLLM and SGLang elastic KV]
    A --> E[Claims for backend-owned weights and workspace]
```

"One pool" means one ownership and allocation model. It does not mean one
CUDA allocation, one base address, or one KV block layout. Backend-owned
memory that Kapsl does not allocate (weights inside a vLLM process, for
example) is still charged to the budget as a claim.

Decisions:

- **One budget per GPU, one isolated region per replica, whatever the
  backend.** Splitting memory statically between backend types wastes it: in a
  2026-11-25 benchmark on a 24 GB card, three models with static splits held
  21.6 to 23.9 GB idle, against 11.3 GB with Kapsl live resize. KV geometry
  also belongs to the model, not to the server running it, so a pool per
  backend type would share nothing useful. What moves between replicas is
  physical memory (2 MiB granules), not KV blocks.
- **No allocation that every backend attaches to.** CUDA IPC exports a whole
  allocation, so an importer would see every other model's data. An export
  therefore always gets dedicated backing, and a shared arena is never
  selected for one.
- **Physical primitives live in `kapsl-hal`; policy stays in the engine.** The
  HAL has no dependency on `MemoryAuthority` or the KV ABI. Admission, model
  ownership, participant registration, KV geometry and resize coordination
  stay in `kapsl-engine-core`.
- **HAL compatibility.** `kapsl_hal::gpu_arena::GpuDevicePool` remains an alias
  of `GpuArenaRegion`, so llama.cpp's single-base KV view (`GpuKvPoolView`) and
  the ONNX allocator callbacks keep their contracts.

## Grants and leases

| Concept | Meaning | Example |
| --- | --- | --- |
| Budget grant | Permission to commit more physical capacity | Admit another 2 GiB of KV backing |
| Region lease | The right to use one compatible region | A vLLM worker's exported KV region |
| Allocation lease | A byte extent inside a region | An ONNX tensor or a llama.cpp KV block table |

A region can serve many local allocation leases. An exported region is leased
whole to a backend that manages its own blocks: vLLM and SGLang keep their
native block allocators and make no call to Kapsl per block.

Region selection follows the request (`GpuRegionRequest`):

- `Local { owner, bytes, alignment }` takes ready capacity from an admitted
  arena. It never creates or grows backing.
- `Exported { isolation, capacity }` creates dedicated IPC backing
  (`ExportCapacity::Fixed`) or reserves a VMM virtual range
  (`ExportCapacity::Elastic`) for one participant generation, after
  `GpuSharedPoolProvisioner` (`runtime/memory/gpu_shared_pool.rs`) has its
  authority grant.

How each consumer uses the pool:

| Consumer | Region | Notes |
| --- | --- | --- |
| Native governed allocator | Local arena | Region and allocation leases per workload (`kapsl-backend-host/src/native/allocator.rs`) |
| llama.cpp shared KV, fixed | Local arena, pinned | One arena per `GpuKvPoolView`, because the view derives addresses from one base pointer; block table through an allocation lease |
| llama.cpp shared KV, elastic (the default) | Dedicated VMM region | One per model replica; stays in the process, and holds the block table in its first blocks |
| ONNX Runtime, elastic (the default for CUDA models that do not generate text) | Two dedicated VMM regions | One for weights and one for the working memory of runs, per model replica; stay in the process |
| ONNX Runtime, fixed | Local arena, pinned | Registered allocator callbacks under the existing admission and client-retirement contract |
| Managed vLLM, fixed | Dedicated IPC region | One per participant, pool and device |
| Managed vLLM or SGLang, elastic | Dedicated VMM region | Stable virtual range, segments mapped and unmapped behind it; a striped SGLang pool has one region per stripe |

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

Resizing is an explicit capacity operation, never part of an ordinary
allocation. For an elastic exported region:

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
  `largest-free-range` where known. Exported regions leave the logical states
  unknown, because the participant owns its block accounting.
- `kapsl_gpu_region_owner_bytes`, labelled `device`, `region`, `backend`,
  `model`, `replica` and `class`, for local logical allocations.

These describe charges the ledger already holds. Do not add them to the
ledger's pooled or external bytes, or to each other. Mapped bytes do not prove
worker readiness.

## Code map

- [Device pool ownership and lifecycle](../kapsl-runtime/crates/kapsl-engine-core/src/runtime/memory/device.rs)
- [Per-device pool and leases](../kapsl-runtime/crates/kapsl-engine-core/src/runtime/memory/gpu_pool.rs)
- [Region identity and snapshots](../kapsl-runtime/crates/kapsl-engine-core/src/runtime/memory/gpu_regions.rs)
- [Region metrics](../kapsl-runtime/crates/kapsl-engine-core/src/runtime/memory/gpu_region_metrics.rs)
- [Device budget ledger](../kapsl-runtime/crates/kapsl-engine-core/src/runtime/memory/device_budget.rs)
- [Exported IPC and VMM backing](../kapsl-runtime/crates/kapsl-engine-core/src/runtime/memory/gpu_shared_pool.rs)
- [KV descriptor adapters over HAL regions](../kapsl-runtime/crates/kapsl-engine-core/src/runtime/memory/gpu_shared_pool/regions.rs)
- [KV backing and provisioner contracts](../kapsl-runtime/crates/kapsl-engine-core/src/runtime/kv/control/shared_pool.rs)
- [Engine-owned KV for native packs](../kapsl-runtime/crates/kapsl-backend-host/src/kv_pool.rs)
  and [its host extension](../kapsl-runtime/crates/kapsl-backend-host/src/native/kv_native.rs)
- [Native allocator bridge](../kapsl-runtime/crates/kapsl-backend-host/src/native/allocator.rs)

In the sibling repositories: the HAL regions are in
`kapsl-sdk/crates/kapsl-hal/src/memory/` (`gpu_arena_region.rs`,
`gpu_ipc_region.rs`, `gpu_vmm_region.rs`; the compatibility and KV views stay
in `gpu_arena.rs`), with their lifecycle contract in
`kapsl-sdk/crates/kapsl-hal/README.md`. The vLLM mapping adapter is
`kapsl-integrations/integrations/vllm/src/kapsl_vllm_connector/shared_pool.py`.

## Open items

- **A resizable local arena.** The arena is one `cudaMallocAsync` allocation
  per device, sized once and charged in full, so memory inside it cannot flow
  to an exported region or back. Two ways to change that, both inside one
  process:
  - A. More than one arena: grow by installing another region, shrink by
    retiring an empty one. `GpuDevicePool` already has `install_arena`,
    `acquire_region` and `retire_arena`; what is missing is the policy, since
    today one arena is installed when the pool is created.
  - B. The arena on a VMM region (`GpuVmmRegion::grow_to`,
    `shrink_boundary`), which needs an allocator that hands out only mapped
    bytes and knows which segments are empty.

  llama.cpp KV pages would come back this way; ONNX workspaces only when
  ONNX Runtime's own arena frees them; weights not while the model is loaded.
  Keeping long-lived allocations (weights) apart from short-lived ones (KV,
  workspaces) decides how much is reachable. Not yet checked, and it decides
  between A and B: how the llama.cpp KV store and the ONNX pool client take
  extents from the arena, and whether either can use more than one region.
- **Multi-region KV addressing for llama.cpp.** One KV view needs one
  contiguous arena; spanning regions needs a changed block-table or adapter
  contract.
- **Ready-capacity policy.** Keep bounded ready capacity, resize in coarse
  steps, and wait before reclaiming newly idle backing. None of these exist as
  settings; tune them with allocation latency and p99 inter-token latency
  under queued work. The HAL arena zeroes KV allocations synchronously and the
  vLLM connector synchronises before every VMM mapping change; a registry does
  not change either.
- **A combined transaction view.** Transition stages, quarantined worker
  capacity and outstanding grants live in the authority and the KV
  coordinator, not in the region registry.
- **Hardware checks at region level.** Host tests cover accounting, stale and
  foreign leases, failed frees, cleanup retries, lock order and metric
  cleanup. Address stability, cross-process isolation and resize latency under
  load still need CUDA hardware checks.
