use crate::{Result, callbacks::CallbackManager, documents::Document};

/// Options for document retrieval.
#[derive(Clone, Debug)]
pub struct RetrieverOptions {
    /// Maximum number of documents to return.
    pub limit: Option<usize>,
    /// Optional JSON metadata filter.
    pub metadata_filter: Option<serde_json::Value>,
    /// Callback manager used by callback-capable retrievers.
    pub callbacks: CallbackManager,
}

impl Default for RetrieverOptions {
    fn default() -> Self {
        Self {
            limit: None,
            metadata_filter: None,
            callbacks: CallbackManager::new(),
        }
    }
}

impl PartialEq for RetrieverOptions {
    fn eq(&self, other: &Self) -> bool {
        self.limit == other.limit && self.metadata_filter == other.metadata_filter
    }
}

impl RetrieverOptions {
    /// Create default retriever options.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the result limit.
    pub fn with_limit(mut self, limit: usize) -> Self {
        self.limit = Some(limit);
        self
    }

    /// Set a metadata filter.
    pub fn with_metadata_filter(mut self, metadata_filter: serde_json::Value) -> Self {
        self.metadata_filter = Some(metadata_filter);
        self
    }

    /// Set callback manager.
    pub fn with_callback_manager(mut self, callbacks: CallbackManager) -> Self {
        self.callbacks = callbacks;
        self
    }
}

/// Interface for document retrieval systems.
#[allow(async_fn_in_trait)]
pub trait Retriever: Send + Sync {
    /// Retrieve documents relevant to a query.
    async fn retrieve(&self, query: String, options: RetrieverOptions) -> Result<Vec<Document>>;
}
