use serde::{Deserialize, Serialize};

use crate::callbacks::{CallbackHandler, CallbackManager};

/// Runtime configuration for runnable execution.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RunnableConfig {
    /// Optional run name used by callbacks and tracing integrations.
    pub run_name: Option<String>,
    /// Tags associated with the run.
    pub tags: Vec<String>,
    /// JSON-serializable run metadata.
    pub metadata: serde_json::Map<String, serde_json::Value>,
    /// Optional concurrency limit for implementations that support batching.
    pub max_concurrency: Option<usize>,
    /// Callback manager used by callback-capable implementations.
    #[serde(skip, default)]
    pub callbacks: CallbackManager,
}

impl Default for RunnableConfig {
    fn default() -> Self {
        Self {
            run_name: None,
            tags: Vec::new(),
            metadata: serde_json::Map::new(),
            max_concurrency: None,
            callbacks: CallbackManager::new(),
        }
    }
}

impl PartialEq for RunnableConfig {
    fn eq(&self, other: &Self) -> bool {
        self.run_name == other.run_name
            && self.tags == other.tags
            && self.metadata == other.metadata
            && self.max_concurrency == other.max_concurrency
    }
}

impl RunnableConfig {
    /// Create an empty runnable config.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the run name.
    pub fn with_run_name(mut self, run_name: impl Into<String>) -> Self {
        self.run_name = Some(run_name.into());
        self
    }

    /// Add a tag.
    pub fn with_tag(mut self, tag: impl Into<String>) -> Self {
        self.tags.push(tag.into());
        self
    }

    /// Add a callback handler.
    pub fn with_callback_handler<H>(mut self, handler: H) -> Self
    where
        H: CallbackHandler + 'static,
    {
        self.callbacks.add_handler(handler);
        self
    }

    /// Replace the callback manager.
    pub fn with_callback_manager(mut self, callbacks: CallbackManager) -> Self {
        self.callbacks = callbacks;
        self
    }
}
