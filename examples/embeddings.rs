use langchain_core::{models::embeddings::Embeddings, vectorstores::MockEmbeddings};

#[tokio::main]
async fn main() -> langchain_core::Result<()> {
    let embeddings = MockEmbeddings::new(8)?;
    let vector = embeddings.embed_query("Rust".to_string()).await?;

    println!("{vector:?}");
    Ok(())
}
