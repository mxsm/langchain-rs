use langchain_core::{
    documents::Document, models::mock::MockEmbeddings, vectorstores::VectorStore,
};
use langchain_qdrant::{QdrantDistance, QdrantPayloadFieldSchema, QdrantVectorStore};

#[tokio::main]
async fn main() -> langchain_core::Result<()> {
    let Ok(base_url) = std::env::var("QDRANT_URL") else {
        println!("set QDRANT_URL and QDRANT_COLLECTION to run this example");
        return Ok(());
    };
    let Ok(collection_name) = std::env::var("QDRANT_COLLECTION") else {
        println!("set QDRANT_URL and QDRANT_COLLECTION to run this example");
        return Ok(());
    };

    let mut builder = QdrantVectorStore::builder()
        .base_url(base_url)
        .collection_name(collection_name)
        .embeddings(MockEmbeddings::new(8)?);
    if let Ok(api_key) = std::env::var("QDRANT_API_KEY") {
        builder = builder.api_key(api_key);
    }
    let store = builder.build()?;

    store.ensure_collection(8, QdrantDistance::Cosine).await?;
    store
        .create_payload_index("metadata.source", QdrantPayloadFieldSchema::keyword())
        .await?;
    let ids = store
        .add_documents(vec![
            Document::new("Rust async with Tokio and Qdrant")
                .with_metadata_value("source", serde_json::json!("example")),
        ])
        .await?;
    let documents = store
        .similarity_search_with_filter(
            "Rust Tokio".to_string(),
            1,
            serde_json::json!({"source": "example"}),
        )
        .await?;

    println!("inserted {} document(s)", ids.len());
    println!("matched {} document(s)", documents.len());
    Ok(())
}
