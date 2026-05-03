use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::{LangChainError, Result};

/// Lifecycle event emitted by callback-capable components.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CallbackEventKind {
    /// A run started.
    Start,
    /// A stream chunk was produced.
    Stream,
    /// A run ended successfully.
    End,
    /// A run ended with an error.
    Error,
}

/// Callback event payload shared by handlers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CallbackEvent {
    /// Unique run id.
    pub run_id: Uuid,
    /// Optional parent run id.
    pub parent_run_id: Option<Uuid>,
    /// Event kind.
    pub kind: CallbackEventKind,
    /// Optional run name.
    pub run_name: Option<String>,
    /// Run tags.
    pub tags: Vec<String>,
    /// Run metadata.
    pub metadata: serde_json::Map<String, serde_json::Value>,
    /// Optional event payload.
    pub payload: Option<serde_json::Value>,
    /// Optional error message for `CallbackEventKind::Error`.
    pub error: Option<String>,
}

impl CallbackEvent {
    /// Create a callback event.
    pub fn new(run_id: Uuid, kind: CallbackEventKind) -> Self {
        Self {
            run_id,
            parent_run_id: None,
            kind,
            run_name: None,
            tags: Vec::new(),
            metadata: serde_json::Map::new(),
            payload: None,
            error: None,
        }
    }

    /// Set the parent run id.
    pub fn with_parent_run_id(mut self, parent_run_id: Uuid) -> Self {
        self.parent_run_id = Some(parent_run_id);
        self
    }

    /// Set the run name.
    pub fn with_run_name(mut self, run_name: impl Into<String>) -> Self {
        self.run_name = Some(run_name.into());
        self
    }

    /// Replace tags.
    pub fn with_tags(mut self, tags: Vec<String>) -> Self {
        self.tags = tags;
        self
    }

    /// Replace metadata.
    pub fn with_metadata(mut self, metadata: serde_json::Map<String, serde_json::Value>) -> Self {
        self.metadata = metadata;
        self
    }

    /// Set the event payload.
    pub fn with_payload(mut self, payload: serde_json::Value) -> Self {
        self.payload = Some(payload);
        self
    }

    /// Set the error message.
    pub fn with_error(mut self, error: impl Into<String>) -> Self {
        self.error = Some(error.into());
        self
    }
}

/// Synchronous callback handler.
pub trait CallbackHandler: Send + Sync {
    /// Handle one callback event.
    fn handle(&self, event: &CallbackEvent) -> Result<()>;
}

/// Callback manager that fans events out to registered handlers.
#[derive(Clone, Default)]
pub struct CallbackManager {
    handlers: Vec<Arc<dyn CallbackHandler>>,
}

impl std::fmt::Debug for CallbackManager {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CallbackManager")
            .field("handler_count", &self.handlers.len())
            .finish()
    }
}

impl CallbackManager {
    /// Create an empty callback manager.
    pub fn new() -> Self {
        Self::default()
    }

    /// Return true when no handlers are registered.
    pub fn is_empty(&self) -> bool {
        self.handlers.is_empty()
    }

    /// Return the registered handler count.
    pub fn handler_count(&self) -> usize {
        self.handlers.len()
    }

    /// Add a handler by value.
    pub fn with_handler<H>(mut self, handler: H) -> Self
    where
        H: CallbackHandler + 'static,
    {
        self.add_handler(handler);
        self
    }

    /// Add a handler by value.
    pub fn add_handler<H>(&mut self, handler: H)
    where
        H: CallbackHandler + 'static,
    {
        self.handlers.push(Arc::new(handler));
    }

    /// Add a shared handler.
    pub fn with_shared_handler(mut self, handler: Arc<dyn CallbackHandler>) -> Self {
        self.add_shared_handler(handler);
        self
    }

    /// Add a shared handler.
    pub fn add_shared_handler(&mut self, handler: Arc<dyn CallbackHandler>) {
        self.handlers.push(handler);
    }

    /// Emit one event to all handlers.
    pub fn emit(&self, event: CallbackEvent) -> Result<()> {
        for handler in &self.handlers {
            handler.handle(&event)?;
        }
        Ok(())
    }

    /// Start a callback run and emit a start event.
    pub fn start_run(
        &self,
        run_name: Option<String>,
        tags: Vec<String>,
        metadata: serde_json::Map<String, serde_json::Value>,
        payload: Option<serde_json::Value>,
    ) -> Result<CallbackRun> {
        self.start_run_inner(None, run_name, tags, metadata, payload)
    }

    /// Start a child callback run and emit a start event.
    pub fn start_child_run(
        &self,
        parent_run_id: Uuid,
        run_name: Option<String>,
        tags: Vec<String>,
        metadata: serde_json::Map<String, serde_json::Value>,
        payload: Option<serde_json::Value>,
    ) -> Result<CallbackRun> {
        self.start_run_inner(Some(parent_run_id), run_name, tags, metadata, payload)
    }

    fn start_run_inner(
        &self,
        parent_run_id: Option<Uuid>,
        run_name: Option<String>,
        tags: Vec<String>,
        metadata: serde_json::Map<String, serde_json::Value>,
        payload: Option<serde_json::Value>,
    ) -> Result<CallbackRun> {
        let run = CallbackRun {
            manager: self.clone(),
            run_id: Uuid::new_v4(),
            parent_run_id,
            run_name,
            tags,
            metadata,
        };
        run.emit(CallbackEventKind::Start, payload, None)?;
        Ok(run)
    }
}

/// Active callback run.
#[derive(Clone, Debug)]
pub struct CallbackRun {
    manager: CallbackManager,
    run_id: Uuid,
    parent_run_id: Option<Uuid>,
    run_name: Option<String>,
    tags: Vec<String>,
    metadata: serde_json::Map<String, serde_json::Value>,
}

impl CallbackRun {
    /// Return the run id.
    pub fn run_id(&self) -> Uuid {
        self.run_id
    }

    /// Return the parent run id.
    pub fn parent_run_id(&self) -> Option<Uuid> {
        self.parent_run_id
    }

    /// Start a child run whose parent is this run.
    pub fn start_child_run(
        &self,
        run_name: Option<String>,
        tags: Vec<String>,
        metadata: serde_json::Map<String, serde_json::Value>,
        payload: Option<serde_json::Value>,
    ) -> Result<CallbackRun> {
        self.manager
            .start_child_run(self.run_id, run_name, tags, metadata, payload)
    }

    /// Emit a stream event.
    pub fn stream(&self, payload: serde_json::Value) -> Result<()> {
        self.emit(CallbackEventKind::Stream, Some(payload), None)
    }

    /// Emit an end event.
    pub fn end(&self, payload: serde_json::Value) -> Result<()> {
        self.emit(CallbackEventKind::End, Some(payload), None)
    }

    /// Emit an error event.
    pub fn error(&self, error: impl Into<String>) -> Result<()> {
        self.emit(CallbackEventKind::Error, None, Some(error.into()))
    }

    fn emit(
        &self,
        kind: CallbackEventKind,
        payload: Option<serde_json::Value>,
        error: Option<String>,
    ) -> Result<()> {
        let event = CallbackEvent {
            run_id: self.run_id,
            parent_run_id: self.parent_run_id,
            kind,
            run_name: self.run_name.clone(),
            tags: self.tags.clone(),
            metadata: self.metadata.clone(),
            payload,
            error,
        };
        self.manager.emit(event)
    }
}

/// Callback handler that records events in memory.
#[derive(Clone, Debug, Default)]
pub struct InMemoryCallbackHandler {
    events: Arc<Mutex<Vec<CallbackEvent>>>,
}

impl InMemoryCallbackHandler {
    /// Create an empty in-memory callback handler.
    pub fn new() -> Self {
        Self::default()
    }

    /// Return recorded events.
    pub fn events(&self) -> Result<Vec<CallbackEvent>> {
        Ok(self.lock_events()?.clone())
    }

    /// Clear recorded events.
    pub fn clear(&self) -> Result<()> {
        self.lock_events()?.clear();
        Ok(())
    }

    fn lock_events(&self) -> Result<std::sync::MutexGuard<'_, Vec<CallbackEvent>>> {
        self.events.lock().map_err(|error| {
            LangChainError::Other(format!("callback event buffer lock was poisoned: {error}"))
        })
    }
}

impl CallbackHandler for InMemoryCallbackHandler {
    fn handle(&self, event: &CallbackEvent) -> Result<()> {
        self.lock_events()?.push(event.clone());
        Ok(())
    }
}

/// Callback handler that emits lifecycle events through `tracing`.
#[derive(Clone, Debug, Default)]
pub struct TracingCallbackHandler;

impl TracingCallbackHandler {
    /// Create a tracing callback handler.
    pub fn new() -> Self {
        Self
    }
}

impl CallbackHandler for TracingCallbackHandler {
    fn handle(&self, event: &CallbackEvent) -> Result<()> {
        match event.kind {
            CallbackEventKind::Start => tracing::info!(
                run_id = %event.run_id,
                parent_run_id = ?event.parent_run_id,
                run_name = ?event.run_name,
                tags = ?event.tags,
                "langchain run started"
            ),
            CallbackEventKind::Stream => tracing::trace!(
                run_id = %event.run_id,
                run_name = ?event.run_name,
                "langchain run streamed"
            ),
            CallbackEventKind::End => tracing::info!(
                run_id = %event.run_id,
                run_name = ?event.run_name,
                "langchain run ended"
            ),
            CallbackEventKind::Error => tracing::error!(
                run_id = %event.run_id,
                run_name = ?event.run_name,
                error = ?event.error,
                "langchain run failed"
            ),
        }

        Ok(())
    }
}
