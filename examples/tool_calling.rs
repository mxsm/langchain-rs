use langchain_core::{
    Result,
    agents::SimpleToolCallingAgent,
    tools::{ToolCallRequest, TypedStructuredTool},
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

#[derive(Deserialize, JsonSchema)]
struct AddOneInput {
    value: i64,
}

#[derive(Serialize)]
struct AddOneOutput {
    value: i64,
}

#[tokio::main]
async fn main() -> Result<()> {
    let tool = TypedStructuredTool::new(
        "add_one",
        "Add one to an integer input.",
        |input: AddOneInput| async move {
            Ok(AddOneOutput {
                value: input.value + 1,
            })
        },
    )?;
    let agent = SimpleToolCallingAgent::new().with_tool(tool)?;
    let output = agent
        .call_tool(ToolCallRequest::new(
            "call-1",
            "add_one",
            serde_json::json!({ "value": 41 }),
        ))
        .await?;

    println!("{}", output.content);
    Ok(())
}
