use futures_util::StreamExt;
use langchain_core::{
    Result,
    messages::Message,
    models::{
        chat::{ChatInput, ChatModel, ChatModelOptions},
        embeddings::Embeddings,
        llm::Llm,
        mock::{MockChatModel, MockEmbeddings, MockLlm},
    },
};

#[tokio::main]
async fn main() -> Result<()> {
    let chat = MockChatModel::echo();
    let chat_output = chat.invoke_text("Hello".to_string()).await?;
    println!("{}", chat_output.message.content_text());

    let mut stream = chat
        .stream(
            ChatInput {
                messages: vec![Message::human("stream me")],
            },
            ChatModelOptions::default(),
        )
        .await?;
    while let Some(chunk) = stream.next().await {
        if let Some(delta) = chunk?.delta {
            println!("chunk: {}", delta.as_text());
        }
    }

    let llm = MockLlm::new("text response");
    println!("{}", llm.invoke("prompt".to_string()).await?);

    let embeddings = MockEmbeddings::new(4)?;
    println!("{:?}", embeddings.embed_query("query".to_string()).await?);

    Ok(())
}
