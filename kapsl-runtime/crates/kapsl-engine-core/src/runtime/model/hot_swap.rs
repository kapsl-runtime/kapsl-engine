//! Replacing the weights of a loaded model in place: the next weights are
//! staged in host memory first, then swapped in.

use crate::runtime::model::ModelManager;
use kapsl_engine_api::{EngineError, EngineHandle};
use std::path::Path;

/// Why the weights of a model were not staged or swapped.
#[derive(Debug)]
pub enum HotSwapError {
    NotLoaded,
    /// No engine of the model can swap weights.
    Unsupported,
    Engine(EngineError),
}

/// Whether a model can swap its weights, and whether new ones are staged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HotSwapState {
    pub supported: bool,
    /// Every engine that can swap has its next weights staged.
    pub staged: bool,
}

impl ModelManager {
    /// Load the weights at `path` into host memory, for
    /// [`Self::swap_weights`] to put in place.
    pub async fn stage_weights(&self, model_id: u32, path: &Path) -> Result<(), HotSwapError> {
        let _lifecycle = self.lock_lifecycle(model_id).await;
        let engines = self.swap_engines(model_id)?;
        if !engines.iter().any(|engine| engine.supports_swap()) {
            return Err(HotSwapError::Unsupported);
        }
        for engine in &engines {
            engine.stage(path).await.map_err(HotSwapError::Engine)?;
        }
        Ok(())
    }

    /// Replace the weights of a model with the staged ones.
    pub async fn swap_weights(&self, model_id: u32) -> Result<(), HotSwapError> {
        let _lifecycle = self.lock_lifecycle(model_id).await;
        for engine in self.swap_engines(model_id)? {
            engine.swap().await.map_err(HotSwapError::Engine)?;
        }
        Ok(())
    }

    pub fn hot_swap_state(&self, model_id: u32) -> Result<HotSwapState, HotSwapError> {
        let engines = self.swap_engines(model_id)?;
        let mut swapping = engines
            .iter()
            .filter(|engine| engine.supports_swap())
            .peekable();
        let supported = swapping.peek().is_some();
        Ok(HotSwapState {
            supported,
            staged: supported && swapping.all(|engine| engine.is_staged()),
        })
    }

    fn swap_engines(&self, model_id: u32) -> Result<Vec<EngineHandle>, HotSwapError> {
        self.swap_handles(model_id).ok_or(HotSwapError::NotLoaded)
    }
}
