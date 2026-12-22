//! The engine of a replica in a process of its own, over a pack that plans
//! KV in the engine's pool. The pool itself is tested with the engine's KV
//! control plane, in `kapsl-engine-core`.

use super::*;
use kapsl_engine_api::{MemoryDomain, TensorDtype};

fn row(
    allocation_id: &str,
    class: MemoryAllocationClass,
    source: MemoryAllocationSource,
    bytes: usize,
) -> MemoryAllocation {
    MemoryAllocation {
        allocation_id: allocation_id.to_string(),
        domain: MemoryDomain::Cuda { device_id: 0 },
        class,
        source,
        bytes,
    }
}

/// What a pack that takes its KV memory from the engine plans: its own
/// weights and KV, and KV and a block table in the engine's pool.
fn planned() -> MemoryReport {
    use MemoryAllocationClass::{BlockTable, KvCache, PersistentWeights};
    use MemoryAllocationSource::{BackendManaged, RuntimeManaged};
    MemoryReport {
        allocations: vec![
            row("weights", PersistentWeights, BackendManaged, 100),
            row("pool-kv", KvCache, RuntimeManaged, 4096),
            row("pool-table", BlockTable, RuntimeManaged, 64),
            row("own-kv", KvCache, BackendManaged, 8),
        ],
    }
}

struct Pack;

#[async_trait::async_trait]
impl Engine for Pack {
    fn planned_memory(&self, _model_path: &Path) -> Result<MemoryReport, EngineError> {
        Ok(planned())
    }

    async fn load(&mut self, _model_path: &Path) -> Result<(), EngineError> {
        Ok(())
    }

    fn actual_memory(&self) -> MemoryReport {
        planned()
    }

    fn planned_request_memory(&self, _request: &InferenceRequest) -> MemoryReport {
        planned()
    }

    fn infer(&self, request: &InferenceRequest) -> Result<BinaryTensorPacket, EngineError> {
        Ok(request.input.clone())
    }

    fn infer_stream(&self, request: &InferenceRequest) -> EngineStream {
        let output = request.input.clone();
        Box::pin(futures::stream::iter([Ok(output.clone()), Ok(output)]))
    }

    fn unload(&mut self) {}

    fn metrics(&self) -> EngineMetrics {
        EngineMetrics::new()
    }

    fn health_check(&self) -> Result<(), EngineError> {
        Ok(())
    }
}

fn engine() -> ImportedKvEngine {
    ImportedKvEngine::new(Box::new(Pack), Arc::default())
}

fn request() -> InferenceRequest {
    InferenceRequest::new(BinaryTensorPacket::new(vec![1], TensorDtype::Uint8, vec![7]).unwrap())
}

fn kept(report: MemoryReport) -> Vec<String> {
    report
        .allocations
        .into_iter()
        .map(|allocation| allocation.allocation_id)
        .collect()
}

#[test]
fn what_lies_in_the_engines_pool_is_left_out_of_every_plan_and_report() {
    let engine = engine();

    let load = engine.planned_memory(Path::new("model.gguf")).unwrap();
    assert_eq!(kept(load), ["weights", "own-kv"]);
    assert_eq!(kept(engine.actual_memory()), ["weights", "own-kv"]);
    assert_eq!(
        kept(engine.planned_request_memory(&request())),
        ["weights", "own-kv"]
    );
    // The room a request holds in the pool is its KV there, not the table.
    assert_eq!(outside_pool(planned()).1, 4096);
}

#[tokio::test]
async fn a_replica_whose_pack_holds_no_pool_serves_as_its_pack_does() {
    let engine = engine();
    let request = request();

    assert_eq!(engine.infer(&request).unwrap().data, [7]);
    let batch = engine
        .infer_batch(&[request.clone(), request.clone()])
        .unwrap();
    assert_eq!(batch.len(), 2);
    let streamed = engine.infer_stream(&request).collect::<Vec<_>>().await;
    assert_eq!(streamed.len(), 2);
    assert!(streamed.iter().all(Result::is_ok));
}
