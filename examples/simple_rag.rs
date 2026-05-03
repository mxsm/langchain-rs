use langchain_core::{
    documents::Document,
    retrievers::{Retriever, RetrieverOptions},
    vectorstores::{InMemoryVectorStore, MockEmbeddings, SimpleRetriever, VectorStore},
};

#[tokio::main]
async fn main() -> langchain_core::Result<()> {
    let store = InMemoryVectorStore::new(MockEmbeddings::new(8)?);
    store
        .add_documents(vec![
            Document::new("Tokio is an async runtime for Rust."),
            Document::new("LangChain provides LLM application abstractions."),
        ])
        .await?;

    let retriever = SimpleRetriever::new(store).with_limit(1);
    let docs = retriever
        .retrieve("What is Tokio?".to_string(), RetrieverOptions::default())
        .await?;

    if let Some(doc) = docs.first() {
        println!("{}", doc.page_content);
    } else {
        println!("No documents found");
    }
    Ok(())
}
