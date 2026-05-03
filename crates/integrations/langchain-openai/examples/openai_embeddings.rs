use langchain_core::models::embeddings::Embeddings;
use langchain_openai::OpenAIEmbeddings;

#[tokio::main]
async fn main() -> langchain_core::Result<()> {
    let embeddings = match OpenAIEmbeddings::from_env() {
        Ok(embeddings) => embeddings,
        Err(error) => {
            println!("OpenAI embeddings example skipped: {error}");
            return Ok(());
        }
    };

    let vector = embeddings.embed_query("Rust async".to_string()).await?;
    println!("embedding dimensions: {}", vector.len());

    Ok(())
}
