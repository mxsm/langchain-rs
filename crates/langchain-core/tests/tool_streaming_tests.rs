use langchain_core::{
    LangChainError, messages::ToolCall, models::chat::ChatStreamChunk,
    tools::ToolCallDeltaAccumulator,
};

#[test]
fn accumulator_assembles_openai_tool_call_deltas() -> langchain_core::Result<()> {
    let mut accumulator = ToolCallDeltaAccumulator::new();

    accumulator.push_chunk(&chunk(serde_json::json!({
        "tool_calls": [{
            "index": 0,
            "id": "call-1",
            "type": "function",
            "function": {
                "name": "lookup_weather",
                "arguments": "{\"city\":\"Pa"
            }
        }]
    })))?;
    accumulator.push_chunk(&chunk(serde_json::json!({
        "tool_calls": [{
            "index": 0,
            "function": {
                "arguments": "ris\"}"
            }
        }]
    })))?;

    assert_eq!(
        accumulator.finish()?,
        vec![ToolCall::new(
            "call-1",
            "lookup_weather",
            serde_json::json!({"city": "Paris"})
        )]
    );
    Ok(())
}

#[test]
fn accumulator_assembles_anthropic_tool_use_deltas() -> langchain_core::Result<()> {
    let mut accumulator = ToolCallDeltaAccumulator::new();

    accumulator.push_chunk(&chunk(serde_json::json!({
        "index": 1,
        "content_block": {
            "type": "tool_use",
            "id": "toolu-1",
            "name": "lookup_weather",
            "input": {}
        }
    })))?;
    accumulator.push_chunk(&chunk(serde_json::json!({
        "index": 1,
        "partial_json_delta": "{\"city\":\"Pa"
    })))?;
    accumulator.push_chunk(&chunk(serde_json::json!({
        "index": 1,
        "partial_json_delta": "ris\"}"
    })))?;

    assert_eq!(
        accumulator.finish()?,
        vec![ToolCall::new(
            "toolu-1",
            "lookup_weather",
            serde_json::json!({"city": "Paris"})
        )]
    );
    Ok(())
}

#[test]
fn accumulator_ignores_non_tool_anthropic_content_blocks() -> langchain_core::Result<()> {
    let mut accumulator = ToolCallDeltaAccumulator::new();

    accumulator.push_chunk(&chunk(serde_json::json!({
        "index": 0,
        "content_block": {
            "type": "text",
            "text": "hello"
        }
    })))?;

    assert!(accumulator.is_empty());
    assert_eq!(accumulator.finish()?, Vec::<ToolCall>::new());
    Ok(())
}

#[test]
fn accumulator_reports_incomplete_streamed_tool_call() -> langchain_core::Result<()> {
    let mut accumulator = ToolCallDeltaAccumulator::new();

    accumulator.push_chunk(&chunk(serde_json::json!({
        "tool_calls": [{
            "index": 0,
            "id": "call-1",
            "function": {
                "arguments": "{}"
            }
        }]
    })))?;

    let error = accumulator.finish().err();
    assert!(matches!(
        error,
        Some(LangChainError::Tool(message)) if message.contains("missing name")
    ));
    Ok(())
}

fn chunk(metadata: serde_json::Value) -> ChatStreamChunk {
    let metadata = match metadata {
        serde_json::Value::Object(metadata) => metadata,
        _ => serde_json::Map::new(),
    };

    ChatStreamChunk {
        delta: None,
        finish_reason: None,
        metadata,
    }
}
