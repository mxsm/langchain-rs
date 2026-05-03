use langchain_core::{models::chat::ChatStreamChunk, tools::ToolCallDeltaAccumulator};

fn main() -> langchain_core::Result<()> {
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

    for tool_call in accumulator.finish()? {
        println!("{} {}", tool_call.name, tool_call.arguments);
    }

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
