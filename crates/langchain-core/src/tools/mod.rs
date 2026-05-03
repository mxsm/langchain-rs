use std::{future::Future, marker::PhantomData, pin::Pin};

use crate::{LangChainError, Result, runnable::RunnableConfig};
use schemars::JsonSchema;
use serde::{Serialize, de::DeserializeOwned};

mod streaming;
pub use streaming::ToolCallDeltaAccumulator;

/// Boxed future used by object-safe tool adapters.
pub type BoxToolFuture<'a, T> = Pin<Box<dyn Future<Output = Result<T>> + 'a>>;

/// Tool callable by an agent or model tool-call loop.
#[allow(async_fn_in_trait)]
pub trait Tool: Send + Sync {
    /// Stable tool name.
    fn name(&self) -> &str;

    /// Human-readable tool description.
    fn description(&self) -> &str;

    /// JSON schema for the tool input.
    fn schema(&self) -> serde_json::Value;

    /// Call the tool with JSON input.
    async fn call(&self, input: serde_json::Value) -> Result<serde_json::Value>;

    /// Call the tool while emitting callback events.
    async fn call_with_config(
        &self,
        input: serde_json::Value,
        mut config: RunnableConfig,
    ) -> Result<serde_json::Value>
    where
        Self: Sized,
    {
        config
            .metadata
            .insert("tool_name".to_string(), serde_json::json!(self.name()));
        let callbacks = config.callbacks.clone();
        let run = callbacks.start_run(
            config
                .run_name
                .clone()
                .or_else(|| Some(format!("tool:{}", self.name()))),
            config.tags.clone(),
            config.metadata.clone(),
            None,
        )?;
        let result = self.call(input).await;
        match result {
            Ok(output) => {
                run.end(serde_json::json!({ "status": "ok" }))?;
                Ok(output)
            }
            Err(error) => {
                run.error(error.to_string())?;
                Err(error)
            }
        }
    }
}

/// Object-safe adapter for heterogeneous tool storage.
pub trait DynTool: Send + Sync {
    /// Stable tool name.
    fn name(&self) -> &str;

    /// Human-readable tool description.
    fn description(&self) -> &str;

    /// JSON schema for the tool input.
    fn schema(&self) -> serde_json::Value;

    /// Call the tool with a boxed future.
    fn call_boxed<'a>(&'a self, input: serde_json::Value) -> BoxToolFuture<'a, serde_json::Value>;

    /// Call the tool with callbacks and a boxed future.
    fn call_boxed_with_config<'a>(
        &'a self,
        input: serde_json::Value,
        config: RunnableConfig,
    ) -> BoxToolFuture<'a, serde_json::Value>;
}

/// Provider-neutral tool definition used for model tool schemas.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ToolDefinition {
    /// Stable tool name.
    pub name: String,
    /// Human-readable tool description.
    pub description: String,
    /// JSON schema for the tool input.
    pub schema: serde_json::Value,
}

impl ToolDefinition {
    /// Create a provider-neutral tool definition.
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        schema: serde_json::Value,
    ) -> Result<Self> {
        let name = name.into();
        validate_tool_name(&name)?;
        Ok(Self {
            name,
            description: description.into(),
            schema,
        })
    }

    /// Create a tool definition from an object-safe tool adapter.
    pub fn from_dyn_tool(tool: &dyn DynTool) -> Result<Self> {
        Self::new(tool.name(), tool.description(), tool.schema())
    }

    /// Create tool definitions from object-safe tool adapters.
    pub fn from_dyn_tools(tools: &[&dyn DynTool]) -> Result<Vec<Self>> {
        tools
            .iter()
            .map(|tool| Self::from_dyn_tool(*tool))
            .collect()
    }
}

impl<T> DynTool for T
where
    T: Tool,
{
    fn name(&self) -> &str {
        Tool::name(self)
    }

    fn description(&self) -> &str {
        Tool::description(self)
    }

    fn schema(&self) -> serde_json::Value {
        Tool::schema(self)
    }

    fn call_boxed<'a>(&'a self, input: serde_json::Value) -> BoxToolFuture<'a, serde_json::Value> {
        Box::pin(Tool::call(self, input))
    }

    fn call_boxed_with_config<'a>(
        &'a self,
        input: serde_json::Value,
        config: RunnableConfig,
    ) -> BoxToolFuture<'a, serde_json::Value> {
        Box::pin(Tool::call_with_config(self, input, config))
    }
}

/// Structured tool backed by a Rust function or closure.
#[derive(Clone)]
pub struct StructuredTool<F> {
    name: String,
    description: String,
    schema: serde_json::Value,
    function: F,
}

impl<F> StructuredTool<F> {
    /// Create a structured tool.
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        schema: serde_json::Value,
        function: F,
    ) -> Result<Self> {
        let name = name.into();
        validate_tool_name(&name)?;

        Ok(Self {
            name,
            description: description.into(),
            schema,
            function,
        })
    }
}

/// Structured tool backed by typed Rust input and output values.
#[derive(Clone)]
pub struct TypedStructuredTool<F, Input, Output> {
    name: String,
    description: String,
    schema: serde_json::Value,
    function: F,
    _marker: PhantomData<fn(Input) -> Output>,
}

impl<F, Input, Output> TypedStructuredTool<F, Input, Output>
where
    Input: JsonSchema,
{
    /// Create a typed structured tool and derive its JSON schema from `Input`.
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        function: F,
    ) -> Result<Self> {
        let name = name.into();
        validate_tool_name(&name)?;
        let schema = serde_json::to_value(schemars::schema_for!(Input))?;

        Ok(Self {
            name,
            description: description.into(),
            schema,
            function,
            _marker: PhantomData,
        })
    }
}

impl<F, Fut, Input, Output> Tool for TypedStructuredTool<F, Input, Output>
where
    F: Fn(Input) -> Fut + Send + Sync,
    Fut: Future<Output = Result<Output>> + Send + 'static,
    Input: DeserializeOwned + JsonSchema + Send + Sync + 'static,
    Output: Serialize + Send + Sync + 'static,
{
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        &self.description
    }

    fn schema(&self) -> serde_json::Value {
        self.schema.clone()
    }

    async fn call(&self, input: serde_json::Value) -> Result<serde_json::Value> {
        let typed_input = serde_json::from_value(input).map_err(|error| {
            LangChainError::Tool(format!("tool input did not match schema: {error}"))
        })?;
        let output = (self.function)(typed_input).await?;
        Ok(serde_json::to_value(output)?)
    }
}

impl<F, Fut> Tool for StructuredTool<F>
where
    F: Fn(serde_json::Value) -> Fut + Send + Sync,
    Fut: Future<Output = Result<serde_json::Value>> + Send + 'static,
{
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        &self.description
    }

    fn schema(&self) -> serde_json::Value {
        self.schema.clone()
    }

    async fn call(&self, input: serde_json::Value) -> Result<serde_json::Value> {
        (self.function)(input).await
    }
}

/// Serializable tool call payload.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ToolCallRequest {
    /// Provider tool call id.
    pub id: String,
    /// Tool name.
    pub name: String,
    /// JSON arguments.
    pub arguments: serde_json::Value,
}

impl ToolCallRequest {
    /// Create a tool call request.
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        arguments: serde_json::Value,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            arguments,
        }
    }
}

/// Serializable tool result payload.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ToolResult {
    /// Tool call id.
    pub tool_call_id: String,
    /// JSON result content.
    pub content: serde_json::Value,
}

impl ToolResult {
    /// Create a tool result.
    pub fn new(tool_call_id: impl Into<String>, content: serde_json::Value) -> Self {
        Self {
            tool_call_id: tool_call_id.into(),
            content,
        }
    }
}

fn validate_tool_name(name: &str) -> Result<()> {
    if name.trim().is_empty() {
        return Err(LangChainError::Tool(
            "tool name must not be empty".to_string(),
        ));
    }
    Ok(())
}
