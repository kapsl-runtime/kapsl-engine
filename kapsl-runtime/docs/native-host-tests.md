# Native allocator host regression tests

The generic native host (`kapsl-backend-host`) implements the scoped allocator
extension of `kapsl-backend-abi` 0.2.0. Its frozen ABI-v1 prefix points to a
retained `KapslBackendHostScopedAllocatorV1`; the advertised size covers the
extension, and the scoped allocator version is 1.

What the host enforces:

- Device, model, and replica identity are checked before allocation. Model and
  replica scopes are admitted during initialization and load. Request scopes
  must name live engine-dispatched request IDs, and a batch scope distinct IDs
  from the same dispatch. Cancellation stops new request allocations. Retired
  scope IDs cannot be reused, even after unload and reload, and scoped adapters
  cannot use the legacy callback to skip request attribution.
- Each live handle keeps its scope, request IDs, and class, including arenas
  retained after inference returns; the live-memory report uses these records
  for governed CUDA bytes. Physical allocation needs an engine-admitted pool
  owner, and the pool enforces quotas and other owners' reservations. Free
  checks the handle, address, and byte count and synchronizes before returning
  memory. A failed free stays charged and can be retried.
- Unload drains calls and stops new allocations. After a successful adapter
  unload the host reclaims outstanding handles; after a failed one the memory
  stays charged until a successful retry or shutdown, and reload and inference
  are blocked meanwhile. A synchronization failure never makes a range
  reusable.

## Run locally

From the repository root:

```sh
cargo test --manifest-path kapsl-runtime/Cargo.toml -p kapsl-backend-host native --locked
cargo test --manifest-path kapsl-runtime/Cargo.toml -p kapsl -p kapsl-engine-core -p kapsl-backend-host -p kapsl-http -p kapsl-managed-servers --features gpu-device-pool --locked -- --test-threads=1
```

Neither needs a GPU, driver, or CUDA toolkit; the second compiles the
production CUDA pool binding and runs its host tests. CI runs the native host
tests on Linux, macOS, and Windows, and the `gpu-device-pool` command on Linux.

`tests/native-adapter` is a test-only `cdylib` built against the published ABI
(a dev dependency of `kapsl-backend-host`, never built by release jobs). The
tests load it through the production loader and initialization, inference,
and lifecycle bridge; only the physical allocator is a fake admitted pool.

| Advertised surface | Executed assertions |
| --- | --- |
| CUDA / governed / scoped allocator | Extended table size, versions and every required callback; valid model, replica, request and batch allocations; malformed and foreign scopes; quota denial; invalid frees; synchronization and cleanup failures |
| Concurrent inference | Single and batch calls overlap on one instance with separate ownership; unrelated dispatches cannot become one allocation batch |
| Batching | Multiple outputs and the matching release callback; declared batching policy and metrics |
| Streaming | Borrowed chunks, bounded delivery, cancellation on consumer drop, and rejection of a chunk for another request |
| Cancellation | Single, batch and stream cancellation reaches the adapter; cancelled scopes cannot allocate; retained arenas stay charged |
| Memory reporting | Planned model and request reports; live host ledger; host allocations reach metrics when the adapter's legacy metric is unset; governed device bytes are counted once; metrics track inference, unload/reload and failed cleanup |
| Required lifecycle and reports | Descriptor validation, model information, health, load/unload/reload, initialization/load/inference failure cleanup |

Each advertised optional function and each required ABI function is removed in
turn to check that the host rejects the adapter. The fixture does not advertise
KV participation, and advertising it without its functions is rejected.
Adapter-specific initialization options pass through as JSON; the tests check
that nested values arrive unchanged and that an adapter cannot override the
selected provider, signed descriptor, pack version, pack root, or entrypoint.

These tests start after the signed-installation boundary and use a local test
library, not a signed pack. They say nothing about ONNX Runtime providers,
platforms, outputs, or performance; the ORT CPU pack has its own parity check
(`.github/scripts/certify-ort-cpu-parity.sh`, including a 1.5x median startup
limit).
