use langchain_core::models::chat::ChatModel;
use langchain_openai::ChatOpenAI;

#[tokio::main]
async fn main() -> langchain_core::Result<()> {
    let model = match ChatOpenAI::from_env() {
        Ok(model) => model,
        Err(error) => {
            println!("OpenAI chat example skipped: {error}");
            return Ok(());
        }
    };

    let output = model
        .invoke_text("Hello from langchain-rs".to_string())
        .await?;
    println!("{}", output.message.content_text());

    Ok(())
}
