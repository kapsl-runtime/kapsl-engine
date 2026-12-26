use kapsl_engine_core::DynError;
use kapsl_rag::vector::SqliteVectorStore;
use kapsl_rag::{DocStore, FsDocStore, VectorStore};
use std::path::Path;
use std::sync::Arc;

/// Process-owned RAG service with injected persistence dependencies.
///
/// Routes and connector synchronization clone this lightweight facade instead
/// of receiving concrete SQLite and filesystem adapters independently.
#[derive(Clone)]
pub struct RagService {
    vector_store: Arc<dyn VectorStore>,
    doc_store: Arc<dyn DocStore>,
}

impl RagService {
    /// The service over the documents and vectors kept under `root`, which
    /// is created.
    pub fn open(root: &Path) -> Result<Self, DynError> {
        let documents = root.join("docs");
        std::fs::create_dir_all(&documents)?;
        Ok(Self::new(
            Arc::new(SqliteVectorStore::open(&root.join("vectors.sqlite3"))?),
            Arc::new(FsDocStore::new(&documents)),
        ))
    }

    /// Creates a RAG service from independently replaceable storage adapters.
    pub(crate) fn new(vector_store: Arc<dyn VectorStore>, doc_store: Arc<dyn DocStore>) -> Self {
        Self {
            vector_store,
            doc_store,
        }
    }

    pub(super) fn vector_store(&self) -> &dyn VectorStore {
        self.vector_store.as_ref()
    }

    pub(super) fn doc_store(&self) -> &dyn DocStore {
        self.doc_store.as_ref()
    }
}
