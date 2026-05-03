use std::{future::Future, pin::Pin};

use langchain_core::{
    agents::SimpleToolCallingAgent,
    callbacks::{CallbackEventKind, InMemoryCallbackHandler},
    runnable::RunnableConfig,
    tools::{DynTool, StructuredTool, Tool, ToolCallRequest, ToolDefinition, TypedStructuredTool},
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

type TestToolFuture =
    Pin<Box<dyn Future<Output = langchain_core::Result<serde_json::Value>> + Send>>;
type TestTool = StructuredTool<fn(serde_json::Value) -> TestToolFuture>;

#[derive(Deserialize, JsonSchema)]
struct AddInput {
    value: i64,
}

#[derive(Serialize)]
struct AddOutput {
    value: i64,
}

fn add_one_function(input: serde_json::Value) -> TestToolFuture {
    Box::pin(async move {
        let value = input
            .get("value")
            .and_then(serde_json::Value::as_i64)
            .ok_or_else(|| langchain_core::LangChainError::Tool("missing value".to_string()))?;
        Ok(serde_json::json!({ "value": value + 1 }))
    })
}

fn add_tool() -> langchain_core::Result<TestTool> {
    StructuredTool::new(
        "add_one",
        "Add one to an integer input.",
        serde_json::json!({
            "type": "object",
            "properties": {"value": {"type": "integer"}},
            "required": ["value"]
        }),
        add_one_function,
    )
}

#[tokio::test]
async fn structured_tool_calls_async_function() -> langchain_core::Result<()> {
    let tool = add_tool()?;

    let output = tool.call(serde_json::json!({ "value": 41 })).await?;

    assert_eq!(output, serde_json::json!({ "value": 42 }));
    assert_eq!(Tool::name(&tool), "add_one");
    Ok(())
}

#[tokio::test]
async fn structured_tool_emits_callbacks_with_config() -> langchain_core::Result<()> {
    let handler = InMemoryCallbackHandler::new();
    let tool = add_tool()?;
    let output = tool
        .call_with_config(
            serde_json::json!({ "value": 2 }),
            RunnableConfig::new()
                .with_run_name("tool-call")
                .with_callback_handler(handler.clone()),
        )
        .await?;
    let events = handler.events()?;

    assert_eq!(output, serde_json::json!({ "value": 3 }));
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].kind, CallbackEventKind::Start);
    assert_eq!(events[1].kind, CallbackEventKind::End);
    assert_eq!(events[0].run_name.as_deref(), Some("tool-call"));
    assert_eq!(
        events[0].metadata.get("tool_name"),
        Some(&serde_json::json!("add_one"))
    );
    Ok(())
}

#[tokio::test]
async fn dyn_tool_adapter_boxes_future() -> langchain_core::Result<()> {
    let tool = add_tool()?;
    let dyn_tool: &dyn DynTool = &tool;

    let output = dyn_tool
        .call_boxed(serde_json::json!({ "value": 1 }))
        .await?;

    assert_eq!(output, serde_json::json!({ "value": 2 }));
    Ok(())
}

#[tokio::test]
async fn simple_tool_calling_agent_executes_tools() -> langchain_core::Result<()> {
    let agent = SimpleToolCallingAgent::new().with_tool(add_tool()?)?;

    let result = agent
        .call_tool(ToolCallRequest::new(
            "call-1",
            "add_one",
            serde_json::json!({ "value": 5 }),
        ))
        .await?;

    assert_eq!(result.tool_call_id, "call-1");
    assert_eq!(result.content, serde_json::json!({ "value": 6 }));
    assert_eq!(agent.tool_names(), vec!["add_one"]);
    Ok(())
}

#[tokio::test]
async fn simple_tool_calling_agent_emits_callbacks() -> langchain_core::Result<()> {
    let handler = InMemoryCallbackHandler::new();
    let agent = SimpleToolCallingAgent::new().with_tool(add_tool()?)?;
    let result = agent
        .call_tool_with_config(
            ToolCallRequest::new("call-1", "add_one", serde_json::json!({ "value": 5 })),
            RunnableConfig::new().with_callback_handler(handler.clone()),
        )
        .await?;
    let events = handler.events()?;

    assert_eq!(result.content, serde_json::json!({ "value": 6 }));
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].kind, CallbackEventKind::Start);
    assert_eq!(
        events[0].metadata.get("tool_call_id"),
        Some(&serde_json::json!("call-1"))
    );
    Ok(())
}

#[tokio::test]
async fn simple_tool_calling_agent_reports_unknown_tool() -> langchain_core::Result<()> {
    let agent = SimpleToolCallingAgent::new();
    let error = agent
        .call_tool(ToolCallRequest::new(
            "call-1",
            "missing",
            serde_json::json!({}),
        ))
        .await
        .err();

    assert!(matches!(
        error,
        Some(langchain_core::LangChainError::Tool(message)) if message.contains("unknown tool")
    ));
    Ok(())
}

#[tokio::test]
async fn typed_structured_tool_derives_schema_and_serializes_output() -> langchain_core::Result<()>
{
    let tool = TypedStructuredTool::new(
        "typed_add_one",
        "Add one to an integer input.",
        |input: AddInput| async move {
            Ok(AddOutput {
                value: input.value + 1,
            })
        },
    )?;

    let schema = Tool::schema(&tool);
    let output = tool.call(serde_json::json!({ "value": 9 })).await?;

    assert_eq!(output, serde_json::json!({ "value": 10 }));
    assert_eq!(
        schema.get("title").and_then(serde_json::Value::as_str),
        Some("AddInput")
    );
    assert!(schema.pointer("/properties/value").is_some());
    Ok(())
}

#[tokio::test]
async fn typed_structured_tool_reports_invalid_input() -> langchain_core::Result<()> {
    let tool = TypedStructuredTool::new(
        "typed_add_one",
        "Add one to an integer input.",
        |input: AddInput| async move {
            Ok(AddOutput {
                value: input.value + 1,
            })
        },
    )?;

    let error = tool
        .call(serde_json::json!({ "value": "wrong" }))
        .await
        .err();

    assert!(matches!(
        error,
        Some(langchain_core::LangChainError::Tool(message)) if message.contains("did not match schema")
    ));
    Ok(())
}

#[tokio::test]
async fn tool_definition_can_be_derived_from_typed_tool() -> langchain_core::Result<()> {
    let tool = TypedStructuredTool::new(
        "typed_add_one",
        "Add one to an integer input.",
        |input: AddInput| async move {
            Ok(AddOutput {
                value: input.value + 1,
            })
        },
    )?;
    let dyn_tool: &dyn DynTool = &tool;

    let definition = ToolDefinition::from_dyn_tool(dyn_tool)?;

    assert_eq!(definition.name, "typed_add_one");
    assert!(definition.schema.pointer("/properties/value").is_some());
    Ok(())
}
