# SGLang shared KV pool: design

Status: built, and the default where it saves memory. In the elastic tier,
Kapsl owns managed SGLang's KV memory as a striped CUDA VMM pool and resizes
it while the server runs, as it does for managed vLLM. A model gets this tier
by default when one full context fits in half of the pool SGLang would
allocate itself, and its architecture and settings allow it. Other models use
the opaque tier, where SGLang allocates its own pool and takes a capacity
lease per request. `metadata.serving.kv.live_resize` chooses the tier
explicitly. The pieces:

- engine, crate `kapsl-managed-host`: `src/sglang.rs` (the SGLang
  driver), `src/server.rs` (shared launch, readiness and supervision),
  `src/kv_sizing.rs` (resize targets);
- the striped pool descriptor: KV ABI 1.6 (`kapsl-kv-abi`);
- the adapter's shared-pool tier: `kapsl-sglang-adapter` 0.3.0 in
  kapsl-integrations, for SGLang 0.5.23.

Settings and limits are in [SGLang](../configuration.md#sglang)
and [Elastic SGLang KV pool](../configuration.md#elastic-sglang-kv-pool). The
per-device topology both backends share is in the
[GPU memory pool design](gpu-memory-pool.md).

## Decisions

1. **No pool per backend type.** SGLang replicas use the same
   `MemoryAuthority` and `GpuSharedPoolProvisioner` as vLLM, one isolated
   elastic region per replica, with no SGLang-specific pool, ledger or budget.
   Reasons are in the GPU memory pool design: a static split wastes memory,
   and KV geometry belongs to the model, not the server.
2. **Kapsl owns the physical memory, not the server.** kvcached (v0.1.6, read
   from its source) lets each server create its own pages and enforces the
   budget through a cooperative ledger file per GPU. It is lighter, and it
   gives memory back while a replica is busy, because any 2 MiB page can be
   unmapped. Kapsl keeps central ownership because that is what allows exact
   admission, zeroing between owners, and fenced revocation (the product
   claims in `kapsl-sdk/docs/backend-kv-integration.md`). kvcached also
   patches the server's allocator classes, which ties it to a version range
   (SGLang `>=0.5.11,<0.5.21`, so not 0.5.23).
3. **Striped layout: back SGLang's per-layer buffers as they are.** SGLang
   keeps one K and one V buffer per layer (`MHATokenToKVPool`), and has its own
   VMM arena for them (`KvVmmArena`, behind
   `SGLANG_ENABLE_POST_CAPTURE_KV_SIZING`). The adapter maps runtime-exported
   segments into that arena where SGLang would have created its own, using
   SGLang's `import_peer_handle` and `VmmReservation.map_existing`. A CUDA
   allocation maps from offset zero only, so each segment backs one piece of
   one buffer, and the descriptor carries a stripe count (ABI 1.6).
   Reason: a small patch on SGLang's own startup path, at no measured cost
   (below). Rejected: a packed layout
   with per-layer views of one tensor. It needs no ABI change but replaces
   how SGLang builds its pool. SGLang's own `--enable-unified-memory` accepts
   only hybrid Mamba and sliding-window models.
4. **Grants keyed on backend and profile.** A provisioning grant records the
   backend and adapter profile it was planned for
   (`ProvisionalKvGrantRequest` in `runtime/kv/control/provisional.rs`), and
   the registering participant must match both. Managed SGLang puts its
   profile, `sglang-v1-striped-cuda-vmm/mha-nhd-token`
   (`certified_sglang_shared_pool_profile`), on the deployment allowlist.
5. **Model load admits weights and workspace only.** The KV pool is charged
   through the grant, which covers the smallest pool: one full context plus
   SGLang's padding token. The server starts with the address range for the
   maximum reserved and the minimum mapped, so the most a replica can ever
   grow to is fixed at startup.
6. **Shared supervision.** SGLang's grow and shrink policy runs through the
   driver hook `ManagedServerDriver::supervises_kv` / `supervise_kv`, called
   after every routable health probe and whenever a reservation is turned
   away. It uses the vLLM sizing rules in `kv_sizing.rs`, counting one token
   as one block. A growth refused for memory goes to reclaim
   (`PoolReading::reclaim_growth`), and an idle pool is an L1 trim candidate
   (see [Memory release levels](memory-release-levels.md)).
7. **Growth needs no fence; shrink waits for an idle server.** SGLang places
   tokens anywhere in the pool and its radix cache keeps finished requests'
   tokens, so a tail is known to be free only on an idle server. The adapter
   then evicts prefix-cache entries in least-recently-used order until the
   tail is free, removes those slots from the allocator, and unmaps
   (`retire` in the adapter's `sglang_pool.py`). At tensor parallel size 1
   SGLang runs scheduler and model in one process, so the worker and scheduler
   stages of the vLLM protocol collapse into one acknowledgement.

The probe behind decisions 3 and 7 ran on 2026-11-26 on an RTX 3090 with
SGLang 0.5.23, flashinfer 0.7.2 and Qwen2.5-0.5B-Instruct (single runs, 8
greedy prompts compared token for token with an unmodified server):

- the striped VMM backing gave identical outputs and the same throughput as
  the normal pool (890 / 1,881 / 2,908 against 863 / 1,809 / 2,862 tokens/s
  at concurrency 4 / 8 / 16);
- packed views were also correct with CUDA graphs on, but one run at
  concurrency 8 gave 1,025 tokens/s against 1,664 to 1,809 for the normal
  layout;
- the pool grew from 4,096 to 32,768 tokens while 2 and 4 requests ran under
  SGLang's overlap scheduling (7.6 ms per 192 MiB step), and every request
  completed with unchanged outputs; retirement on an idle server took 9 to
  12 ms per step and GPU memory dropped by that amount.

## What the adapter depends on in SGLang 0.5.23

Re-check all of these on every SGLang version bump:

- SGLang has no KV connector interface. The adapter attaches through plugin
  hooks, which fail open, so the adapter's launcher refuses to start SGLang
  unless the adapter will govern it.
- `resize()` on the token allocator clears every allocation, so the adapter
  adds and removes free slots itself.
- SGLang keeps the pool capacity in six places, and a resize updates them
  together: the pool's `size`, the allocator's `size` (and `num_pages` on
  paged allocators), `ModelRunner.max_total_num_tokens`,
  `Scheduler.max_total_num_tokens`, and the scheduler's `pool_stats_observer`
  and `invariant_checker`. Missing one trips SGLang's idle leak check and the
  scheduler exits.
- The elastic tier needs the multi-head attention pool with page size 1 and
  16-bit KV; the adapter checks this at startup.

## Open items

1. **GPU verification** of the elastic tier end to end: adapter mapping,
   growth under load, idle retirement, reclaim trims.
2. **Mapping by page**, for SGLang and vLLM, so a busy replica can give
   memory back. Today a pool is one mapped prefix that grows at the end and
   retires a free tail. It needs mapped ranges in the KV ABI, allocator
   changes in each backend that prefer low slots or tolerate holes (the
   invasive part), and a decline message so a server can refuse a range it
   cannot free. kvcached shows both allocator approaches are workable.
3. **Shrink while requests run.** Retirement was only tried on an idle
   server; SGLang has nothing like vLLM's tail drain.
4. **Step size and handle count of the striped layout.** One growth maps
   2 × layers segments, and every stripe covers whole 2 MiB granules, so the
   smallest step for Qwen2.5-1.5B is 4,096 tokens (112 MiB), against 512
   tokens for a packed layout. Is that acceptable for deep or small models?
5. **Untested:** the paged and sliding-window token allocators; attention
   backends other than flashinfer (FA3 on Hopper, triton).
6. **Out of scope for the first profile:** MLA, sliding-window and Mamba
   pools; tensor-parallel SGLang (one region per rank, resized together, as
   for vLLM). Managed SGLang runs one replica per model on one CUDA device
   with one scheduler rank.
7. **Opaque tier:** in two runs about 9 leases stayed counted for up to 45 s
   after a saturating load; an instrumented run did not reproduce it, and the
   lease lifetime cleared them. Unexplained.
