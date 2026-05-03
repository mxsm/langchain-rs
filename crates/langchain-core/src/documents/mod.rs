use serde::{Deserialize, Serialize};

/// Text plus metadata passed between loaders, splitters, retrievers, and vector stores.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Document {
    /// Main textual content.
    pub page_content: String,

    /// JSON-serializable metadata.
    pub metadata: serde_json::Map<String, serde_json::Value>,
}

impl Document {
    /// Create a document with empty metadata.
    pub fn new(page_content: impl Into<String>) -> Self {
        Self {
            page_content: page_content.into(),
            metadata: serde_json::Map::new(),
        }
    }

    /// Create a document with explicit metadata.
    pub fn with_metadata(
        page_content: impl Into<String>,
        metadata: serde_json::Map<String, serde_json::Value>,
    ) -> Self {
        Self {
            page_content: page_content.into(),
            metadata,
        }
    }

    /// Insert a metadata value and return the updated document.
    pub fn with_metadata_value(mut self, key: impl Into<String>, value: serde_json::Value) -> Self {
        self.metadata.insert(key.into(), value);
        self
    }

    /// Borrow a metadata value by key.
    pub fn metadata_value(&self, key: &str) -> Option<&serde_json::Value> {
        self.metadata.get(key)
    }

    /// Return true if the document has no page content.
    pub fn is_empty(&self) -> bool {
        self.page_content.is_empty()
    }
}
