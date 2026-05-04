use langchain_core::{
    Result,
    documents::Document,
    models::mock::{MockChatModel, MockEmbeddings},
    retrievers::RetrieverOptions,
    vectorstores::{InMemoryVectorStore, VectorStore},
};
use langchain_standard_tests::{
    ChatModelContract, EmbeddingsContract, RetrieverContract, VectorStoreContract,
    assert_chat_model_contract, assert_chat_model_stream_contract, assert_embeddings_contract,
    assert_non_empty_documents, assert_retriever_contract, assert_vector_store_contract,
};

#[tokio::test]
async fn chat_model_contract_accepts_mock_chat_model() -> Result<()> {
    let model = MockChatModel::echo();

    let output = assert_chat_model_contract(
        &model,
        ChatModelContract::new()
            .with_input("standard tests")
            .with_expected_substring("standard tests")
            .requiring_model_name(),
    )
    .await?;

    assert!(output.finish_reason.is_some());
    Ok(())
}

#[tokio::test]
async fn chat_model_stream_contract_collects_mock_stream() -> Result<()> {
    let model = MockChatModel::echo();

    let text = assert_chat_model_stream_contract(&model, "stream contract").await?;

    assert!(text.contains("stream"));
    Ok(())
}

#[tokio::test]
async fn embeddings_contract_accepts_mock_embeddings() -> Result<()> {
    let embeddings = MockEmbeddings::new(6)?;

    assert_embeddings_contract(
        &embeddings,
        EmbeddingsContract::new()
            .with_query("rust")
            .with_documents(["tokio", "traits"])
            .with_expected_dimension(6),
    )
    .await?;

    Ok(())
}

#[tokio::test]
async fn vector_store_contract_accepts_in_memory_store() -> Result<()> {
    let store = InMemoryVectorStore::new(MockEmbeddings::new(8)?);

    let documents = assert_vector_store_contract(
        &store,
        VectorStoreContract::new().with_documents(vec![
            Document::new("Rust async trait standard tests"),
            Document::new("retrieval and vector search"),
        ]),
    )
    .await?;

    assert_non_empty_documents(&documents);
    Ok(())
}

#[tokio::test]
async fn retriever_contract_accepts_simple_retriever() -> Result<()> {
    let store = InMemoryVectorStore::new(MockEmbeddings::new(8)?);
    store
        .add_documents(vec![
            Document::new("Rust async trait standard tests"),
            Document::new("retrieval and vector search"),
        ])
        .await?;
    let retriever = store.as_retriever().with_limit(1);

    let documents = assert_retriever_contract(
        &retriever,
        RetrieverContract::new()
            .with_query("Rust")
            .with_options(RetrieverOptions::default().with_limit(1)),
    )
    .await?;

    assert_eq!(documents.len(), 1);
    Ok(())
}
