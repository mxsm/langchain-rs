use langchain_core::{
    documents::Document,
    vectorstores::{InMemoryVectorStore, MockEmbeddings, VectorStore},
};

#[tokio::main]
async fn main() -> langchain_core::Result<()> {
    let store = InMemoryVectorStore::new(MockEmbeddings::new(8)?);
    store
        .add_documents(vec![
            Document::new("Rust async"),
            Document::new("LLM agents"),
        ])
        .await?;

    let docs = store.similarity_search("Rust".to_string(), 1).await?;
    println!("{}", docs[0].page_content);
    Ok(())
}
