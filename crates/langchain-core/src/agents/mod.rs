use std::{collections::BTreeMap, sync::Arc};

use crate::{
    LangChainError, Result,
    runnable::RunnableConfig,
    tools::{DynTool, Tool, ToolCallRequest, ToolResult},
};

/// Minimal tool-calling agent that executes explicit tool call requests.
#[derive(Clone, Default)]
pub struct SimpleToolCallingAgent {
    tools: BTreeMap<String, Arc<dyn DynTool>>,
}

/// Alias for the minimal agent executor.
pub type AgentExecutor = SimpleToolCallingAgent;

impl SimpleToolCallingAgent {
    /// Create an empty agent.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a concrete tool.
    pub fn with_tool<T>(mut self, tool: T) -> Result<Self>
    where
        T: Tool + 'static,
    {
        let name = tool.name().to_string();
        if self.tools.contains_key(&name) {
            return Err(LangChainError::Tool(format!(
                "duplicate tool registered: {name}"
            )));
        }
        self.tools.insert(name, Arc::new(tool));
        Ok(self)
    }

    /// Return registered tool names in stable order.
    pub fn tool_names(&self) -> Vec<&str> {
        self.tools.keys().map(String::as_str).collect()
    }

    /// Return schemas for registered tools.
    pub fn tool_schemas(&self) -> Vec<serde_json::Value> {
        self.tools
            .values()
            .map(|tool| {
                serde_json::json!({
                    "name": tool.name(),
                    "description": tool.description(),
                    "schema": tool.schema(),
                })
            })
            .collect()
    }

    /// Execute a single tool call.
    pub async fn call_tool(&self, request: ToolCallRequest) -> Result<ToolResult> {
        self.call_tool_with_config(request, RunnableConfig::default())
            .await
    }

    /// Execute a single tool call while emitting callback events.
    pub async fn call_tool_with_config(
        &self,
        request: ToolCallRequest,
        mut config: RunnableConfig,
    ) -> Result<ToolResult> {
        let Some(tool) = self.tools.get(&request.name) else {
            return Err(LangChainError::Tool(format!(
                "unknown tool requested: {}",
                request.name
            )));
        };

        let tool_call_id = request.id;
        let tool_name = request.name;
        config.metadata.insert(
            "tool_call_id".to_string(),
            serde_json::json!(tool_call_id.clone()),
        );
        config
            .metadata
            .insert("tool_name".to_string(), serde_json::json!(tool_name));
        let content = tool
            .call_boxed_with_config(request.arguments, config)
            .await?;
        Ok(ToolResult::new(tool_call_id, content))
    }
}
