use langchain_core::{
    callbacks::{CallbackEventKind, CallbackManager, InMemoryCallbackHandler},
    documents::Document,
    retrievers::{Retriever, RetrieverOptions},
    vectorstores::{InMemoryVectorStore, MockEmbeddings, VectorStore},
};

#[tokio::test]
async fn in_memory_vector_store_adds_and_searches() -> langchain_core::Result<()> {
    let store = InMemoryVectorStore::new(MockEmbeddings::new(8)?);
    let ids = store
        .add_documents(vec![
            Document::new("rust async"),
            Document::new("python agents"),
        ])
        .await?;

    let documents = store.similarity_search("rust".to_string(), 1).await?;

    assert_eq!(ids.len(), 2);
    assert_eq!(store.len().await, 2);
    assert_eq!(documents.len(), 1);
    Ok(())
}

#[tokio::test]
async fn in_memory_vector_store_emits_callbacks() -> langchain_core::Result<()> {
    let handler = InMemoryCallbackHandler::new();
    let callbacks = CallbackManager::new().with_handler(handler.clone());
    let store = InMemoryVectorStore::new(MockEmbeddings::new(8)?);

    let ids = store
        .add_documents_with_callbacks(vec![Document::new("rust async")], callbacks.clone())
        .await?;
    let documents = store
        .similarity_search_with_callbacks("rust".to_string(), 1, callbacks)
        .await?;
    let events = handler.events()?;

    assert_eq!(ids.len(), 1);
    assert_eq!(documents.len(), 1);
    assert_eq!(events.len(), 4);
    assert_eq!(events[0].kind, CallbackEventKind::Start);
    assert_eq!(events[1].kind, CallbackEventKind::End);
    assert_eq!(
        events[0].metadata.get("document_count"),
        Some(&serde_json::json!(1))
    );
    assert_eq!(events[2].metadata.get("limit"), Some(&serde_json::json!(1)));
    Ok(())
}

#[tokio::test]
async fn in_memory_vector_store_returns_scores() -> langchain_core::Result<()> {
    let store = InMemoryVectorStore::new(MockEmbeddings::new(8)?);
    store
        .add_documents(vec![
            Document::new("rust async"),
            Document::new("python agents"),
        ])
        .await?;

    let results = store
        .similarity_search_with_score("rust".to_string(), 2)
        .await?;

    assert_eq!(results.len(), 2);
    assert!(results.iter().all(|result| result.id.is_some()));
    assert!(results.iter().all(|result| result.score.is_some()));
    assert!(
        results[0].score.unwrap_or(f32::MIN) >= results[1].score.unwrap_or(f32::MIN),
        "scores should be sorted descending"
    );
    Ok(())
}

#[tokio::test]
async fn simple_retriever_filters_metadata_before_limit() -> langchain_core::Result<()> {
    let store = InMemoryVectorStore::new(MockEmbeddings::new(8)?);
    let mut rust_metadata = serde_json::Map::new();
    rust_metadata.insert("language".to_string(), serde_json::json!("rust"));
    let mut python_metadata = serde_json::Map::new();
    python_metadata.insert("language".to_string(), serde_json::json!("python"));

    store
        .add_documents(vec![
            Document::with_metadata("python agents", python_metadata),
            Document::with_metadata("rust async", rust_metadata),
        ])
        .await?;

    let retriever = store.as_retriever().with_limit(1);
    let documents = retriever
        .retrieve(
            "agents".to_string(),
            RetrieverOptions::new()
                .with_limit(1)
                .with_metadata_filter(serde_json::json!({ "language": "rust" })),
        )
        .await?;

    assert_eq!(documents.len(), 1);
    assert_eq!(
        documents[0].metadata.get("language"),
        Some(&serde_json::json!("rust"))
    );
    Ok(())
}

#[tokio::test]
async fn simple_retriever_emits_callbacks() -> langchain_core::Result<()> {
    let handler = InMemoryCallbackHandler::new();
    let store = InMemoryVectorStore::new(MockEmbeddings::new(8)?);
    store
        .add_documents(vec![Document::new("rust async")])
        .await?;

    let retriever = store.as_retriever().with_limit(1);
    let documents = retriever
        .retrieve(
            "rust".to_string(),
            RetrieverOptions::new()
                .with_limit(1)
                .with_callback_manager(CallbackManager::new().with_handler(handler.clone())),
        )
        .await?;
    let events = handler.events()?;

    assert_eq!(documents.len(), 1);
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].kind, CallbackEventKind::Start);
    assert_eq!(events[1].kind, CallbackEventKind::End);
    assert_eq!(
        events[1].payload.as_ref(),
        Some(&serde_json::json!({ "document_count": 1 }))
    );
    Ok(())
}

#[tokio::test]
async fn in_memory_vector_store_reports_empty_state() -> langchain_core::Result<()> {
    let store = InMemoryVectorStore::new(MockEmbeddings::new(8)?);

    assert!(store.is_empty().await);
    assert!(
        store
            .similarity_search("anything".to_string(), 10)
            .await?
            .is_empty()
    );
    Ok(())
}
