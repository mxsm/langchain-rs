use crate::{LangChainError, Result, messages::ToolCall, models::chat::ChatStreamChunk};

/// Accumulates provider streaming metadata into complete tool calls.
///
/// Providers expose streamed tool-call data in different chunk shapes. This
/// accumulator accepts the provider-neutral `ChatStreamChunk` boundary and
/// understands the metadata emitted by the bundled OpenAI and Anthropic
/// integrations.
#[derive(Clone, Debug, Default)]
pub struct ToolCallDeltaAccumulator {
    partials: Vec<PartialToolCall>,
}

#[derive(Clone, Debug)]
struct PartialToolCall {
    key: String,
    id: Option<String>,
    name: Option<String>,
    arguments_delta: String,
    initial_arguments: Option<serde_json::Value>,
}

impl PartialToolCall {
    fn new(key: String) -> Self {
        Self {
            key,
            id: None,
            name: None,
            arguments_delta: String::new(),
            initial_arguments: None,
        }
    }

    fn set_id(&mut self, id: &str) {
        if !id.trim().is_empty() {
            self.id = Some(id.to_string());
        }
    }

    fn merge_name(&mut self, name: &str) {
        if name.trim().is_empty() {
            return;
        }

        match self.name.as_mut() {
            Some(existing) if existing == name => {}
            Some(existing) => existing.push_str(name),
            None => self.name = Some(name.to_string()),
        }
    }

    fn append_arguments(&mut self, arguments: &str) {
        self.arguments_delta.push_str(arguments);
    }
}

impl ToolCallDeltaAccumulator {
    /// Create an empty accumulator.
    pub fn new() -> Self {
        Self::default()
    }

    /// Return true when no tool-call deltas have been observed.
    pub fn is_empty(&self) -> bool {
        self.partials.is_empty()
    }

    /// Merge tool-call metadata from a streamed chat chunk.
    pub fn push_chunk(&mut self, chunk: &ChatStreamChunk) -> Result<()> {
        self.push_openai_metadata(&chunk.metadata)?;
        self.push_anthropic_metadata(&chunk.metadata)?;
        Ok(())
    }

    /// Build complete tool calls from accumulated deltas.
    pub fn finish(&self) -> Result<Vec<ToolCall>> {
        let mut output = Vec::with_capacity(self.partials.len());

        for partial in &self.partials {
            let id = required_field(partial.id.as_deref(), &partial.key, "id")?;
            let name = required_field(partial.name.as_deref(), &partial.key, "name")?;
            let arguments = if partial.arguments_delta.trim().is_empty() {
                partial
                    .initial_arguments
                    .clone()
                    .unwrap_or_else(empty_arguments)
            } else {
                parse_arguments(&partial.arguments_delta)
            };

            output.push(ToolCall::new(id, name, arguments));
        }

        Ok(output)
    }

    fn push_openai_metadata(
        &mut self,
        metadata: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<()> {
        let Some(tool_calls) = metadata.get("tool_calls") else {
            return Ok(());
        };
        let Some(tool_calls) = tool_calls.as_array() else {
            return Err(LangChainError::Tool(
                "OpenAI streamed tool_calls metadata must be an array".to_string(),
            ));
        };

        for tool_call in tool_calls {
            self.push_openai_tool_delta(tool_call)?;
        }

        Ok(())
    }

    fn push_openai_tool_delta(&mut self, tool_call: &serde_json::Value) -> Result<()> {
        let Some(index) = tool_call.get("index").and_then(serde_json::Value::as_u64) else {
            return Err(LangChainError::Tool(
                "OpenAI streamed tool call delta is missing index".to_string(),
            ));
        };
        let partial = self.partial_for(format!("openai:{index}"));

        if let Some(id) = tool_call.get("id").and_then(serde_json::Value::as_str) {
            partial.set_id(id);
        }

        if let Some(function) = tool_call
            .get("function")
            .and_then(serde_json::Value::as_object)
        {
            if let Some(name) = function.get("name").and_then(serde_json::Value::as_str) {
                partial.merge_name(name);
            }
            if let Some(arguments) = function
                .get("arguments")
                .and_then(serde_json::Value::as_str)
            {
                partial.append_arguments(arguments);
            }
        }

        Ok(())
    }

    fn push_anthropic_metadata(
        &mut self,
        metadata: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<()> {
        let has_tool_metadata =
            metadata.contains_key("content_block") || metadata.contains_key("partial_json_delta");
        if !has_tool_metadata {
            return Ok(());
        }

        let index = metadata
            .get("index")
            .and_then(serde_json::Value::as_u64)
            .map_or(0, |value| value);

        if let Some(content_block) = metadata.get("content_block") {
            let Some(block) = content_block.as_object() else {
                return Err(LangChainError::Tool(
                    "Anthropic content_block metadata must be an object".to_string(),
                ));
            };

            if block
                .get("type")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|kind| kind != "tool_use")
                && !metadata.contains_key("partial_json_delta")
            {
                return Ok(());
            }
        }

        let partial = self.partial_for(format!("anthropic:{index}"));

        if let Some(content_block) = metadata.get("content_block") {
            let Some(block) = content_block.as_object() else {
                return Err(LangChainError::Tool(
                    "Anthropic content_block metadata must be an object".to_string(),
                ));
            };

            if block
                .get("type")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|kind| kind != "tool_use")
            {
                return Ok(());
            }

            if let Some(id) = block.get("id").and_then(serde_json::Value::as_str) {
                partial.set_id(id);
            }
            if let Some(name) = block.get("name").and_then(serde_json::Value::as_str) {
                partial.merge_name(name);
            }
            if let Some(input) = block.get("input") {
                partial.initial_arguments = Some(input.clone());
            }
        }

        if let Some(partial_json) = metadata
            .get("partial_json_delta")
            .and_then(serde_json::Value::as_str)
        {
            partial.append_arguments(partial_json);
        }

        Ok(())
    }

    fn partial_for(&mut self, key: String) -> &mut PartialToolCall {
        if let Some(index) = self.partials.iter().position(|partial| partial.key == key) {
            return &mut self.partials[index];
        }

        self.partials.push(PartialToolCall::new(key));
        let index = self.partials.len().saturating_sub(1);
        &mut self.partials[index]
    }
}

fn required_field(value: Option<&str>, key: &str, field: &str) -> Result<String> {
    let Some(value) = value else {
        return Err(LangChainError::Tool(format!(
            "streamed tool call {key} is missing {field}"
        )));
    };
    if value.trim().is_empty() {
        return Err(LangChainError::Tool(format!(
            "streamed tool call {key} has empty {field}"
        )));
    }
    Ok(value.to_string())
}

fn parse_arguments(arguments: &str) -> serde_json::Value {
    if arguments.trim().is_empty() {
        return empty_arguments();
    }

    match serde_json::from_str(arguments) {
        Ok(value) => value,
        Err(_) => serde_json::Value::String(arguments.to_string()),
    }
}

fn empty_arguments() -> serde_json::Value {
    serde_json::Value::Object(serde_json::Map::new())
}
