use futures_util::StreamExt;
use langchain_core::{
    LangChainError, Result,
    callbacks::{CallbackEventKind, InMemoryCallbackHandler},
    messages::Message,
    models::{
        chat::{ChatInput, ChatModel, ChatModelOptions, TokenUsage},
        embeddings::Embeddings,
        llm::Llm,
        mock::{MockChatModel, MockEmbeddings, MockLlm},
    },
};

#[tokio::test]
async fn mock_chat_model_returns_fixed_response() -> Result<()> {
    let model = MockChatModel::new("hello")
        .with_model_name("mock-fixed")
        .with_usage(TokenUsage {
            prompt_tokens: Some(1),
            completion_tokens: Some(1),
            total_tokens: Some(2),
        });

    let output = model.invoke_text("ignored".to_string()).await?;

    assert_eq!(output.message.content_text(), "hello");
    assert_eq!(output.model_name.as_deref(), Some("mock-fixed"));
    assert_eq!(output.usage.and_then(|usage| usage.total_tokens), Some(2));
    Ok(())
}

#[tokio::test]
async fn mock_chat_model_echoes_latest_message() -> Result<()> {
    let model = MockChatModel::echo().with_echo_prefix("seen: ");
    let output = model
        .invoke_messages(vec![
            Message::system("system"),
            Message::human("latest user text"),
        ])
        .await?;

    assert_eq!(output.message.content_text(), "seen: latest user text");
    Ok(())
}

#[tokio::test]
async fn mock_chat_model_streams_chunks() -> Result<()> {
    let model = MockChatModel::new("hello streaming world");
    let stream = model
        .stream(
            ChatInput {
                messages: vec![Message::human("start")],
            },
            ChatModelOptions::default(),
        )
        .await?;
    let chunks = stream.collect::<Vec<_>>().await;
    let chunks = chunks.into_iter().collect::<Result<Vec<_>>>()?;
    let text_chunks = chunks
        .iter()
        .filter_map(|chunk| chunk.delta.as_ref().map(|delta| delta.as_text()))
        .collect::<Vec<_>>();

    assert_eq!(text_chunks, vec!["hello", "streaming", "world"]);
    assert_eq!(
        chunks
            .last()
            .and_then(|chunk| chunk.finish_reason.as_deref()),
        Some("stop")
    );
    Ok(())
}

#[tokio::test]
async fn mock_chat_model_emits_invoke_callbacks() -> Result<()> {
    let handler = InMemoryCallbackHandler::new();
    let model = MockChatModel::new("hello").with_model_name("mock-callback");
    let output = model
        .invoke(
            ChatInput {
                messages: vec![Message::human("start")],
            },
            ChatModelOptions::default().with_callback_manager(
                langchain_core::callbacks::CallbackManager::new().with_handler(handler.clone()),
            ),
        )
        .await?;
    let events = handler.events()?;

    assert_eq!(output.message.content_text(), "hello");
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].kind, CallbackEventKind::Start);
    assert_eq!(events[1].kind, CallbackEventKind::End);
    assert_eq!(events[0].run_name.as_deref(), Some("mock-callback"));
    Ok(())
}

#[tokio::test]
async fn mock_chat_model_emits_stream_callbacks() -> Result<()> {
    let handler = InMemoryCallbackHandler::new();
    let model = MockChatModel::new("hello streaming");
    let stream = model
        .stream(
            ChatInput {
                messages: vec![Message::human("start")],
            },
            ChatModelOptions::default().with_callback_manager(
                langchain_core::callbacks::CallbackManager::new().with_handler(handler.clone()),
            ),
        )
        .await?;
    let _chunks = stream.collect::<Vec<_>>().await;
    let events = handler.events()?;

    assert_eq!(events.len(), 4);
    assert_eq!(events[0].kind, CallbackEventKind::Start);
    assert_eq!(events[1].kind, CallbackEventKind::Stream);
    assert_eq!(events[2].kind, CallbackEventKind::Stream);
    assert_eq!(events[3].kind, CallbackEventKind::End);
    Ok(())
}

#[tokio::test]
async fn mock_chat_model_can_fail() {
    let model = MockChatModel::failing("provider unavailable");
    let error = model.invoke_text("hello".to_string()).await;

    assert!(matches!(error, Err(LangChainError::Model(_))));
}

#[tokio::test]
async fn mock_llm_returns_fixed_text() -> Result<()> {
    let llm = MockLlm::new("fixed");

    assert_eq!(llm.invoke("prompt".to_string()).await?, "fixed");
    Ok(())
}

#[tokio::test]
async fn mock_llm_can_echo_prompt_when_response_is_empty() -> Result<()> {
    let llm = MockLlm::new("");

    assert_eq!(llm.invoke("prompt".to_string()).await?, "prompt");
    Ok(())
}

#[tokio::test]
async fn mock_llm_can_fail() {
    let llm = MockLlm::failing("llm failure");
    let error = llm.invoke("prompt".to_string()).await;

    assert!(matches!(error, Err(LangChainError::Model(_))));
}

#[tokio::test]
async fn mock_embeddings_are_deterministic() -> Result<()> {
    let embeddings = MockEmbeddings::new(4)?;
    let first = embeddings.embed_query("same".to_string()).await?;
    let second = embeddings.embed_query("same".to_string()).await?;
    let documents = embeddings
        .embed_documents(vec!["a".to_string(), "b".to_string()])
        .await?;

    assert_eq!(first, second);
    assert_eq!(first.len(), 4);
    assert_eq!(documents.len(), 2);
    assert_eq!(documents[0].len(), 4);
    Ok(())
}

#[tokio::test]
async fn mock_embeddings_validate_dimension_and_can_fail() {
    let dimension_error = MockEmbeddings::new(0);
    assert!(matches!(dimension_error, Err(LangChainError::Config(_))));

    let embeddings = MockEmbeddings::failing("embedding failure");
    let invoke_error = embeddings.embed_query("query".to_string()).await;
    assert!(matches!(invoke_error, Err(LangChainError::Model(_))));
}
