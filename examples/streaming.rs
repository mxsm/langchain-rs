use futures_util::StreamExt;
use langchain_core::models::chat::ChatStreamChunk;

#[tokio::main]
async fn main() -> langchain_core::Result<()> {
    let chunks = tokio_stream::iter([Ok::<ChatStreamChunk, langchain_core::LangChainError>(
        ChatStreamChunk {
            delta: Some(langchain_core::messages::MessageContent::text("hello")),
            finish_reason: None,
            metadata: serde_json::Map::new(),
        },
    )]);
    tokio::pin!(chunks);

    while let Some(chunk) = chunks.next().await {
        let chunk = chunk?;
        if let Some(delta) = chunk.delta {
            println!("{}", delta.as_text());
        }
    }

    Ok(())
}
