use futures_util::StreamExt;
use langchain_core::{
    callbacks::{CallbackEventKind, CallbackManager, InMemoryCallbackHandler},
    messages::Message,
    models::chat::{ChatInput, ChatModel, ChatModelOptions},
};
use langchain_ollama::ChatOllama;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
    time::{Duration, sleep},
};

#[tokio::test]
async fn chat_ollama_uses_mock_http_response() -> langchain_core::Result<()> {
    let base_url = spawn_mock_server(
        "200 OK",
        r#"{"message":{"role":"assistant","content":"local response"},"done":true}"#,
    )
    .await?;
    let model = ChatOllama::builder()
        .base_url(base_url)
        .model("llama-mock")
        .build()?;

    let output = model.invoke_text("hi".to_string()).await?;

    assert_eq!(output.message.content_text(), "local response");
    assert_eq!(output.model_name.as_deref(), Some("llama-mock"));
    assert_eq!(output.finish_reason.as_deref(), Some("done"));
    Ok(())
}

#[tokio::test]
async fn chat_ollama_streams_native_json_lines() -> langchain_core::Result<()> {
    let base_url = spawn_stream_server(vec![
        r#"{"model":"llama-mock","message":{"role":"assistant","content":"local"},"done":false}"#,
        "\n",
        r#"{"model":"llama-mock","message":{"role":"assistant","content":" stream"},"done":false}"#,
        "\n",
        r#"{"model":"llama-mock","done":true,"done_reason":"stop"}"#,
        "\n",
    ])
    .await?;
    let model = ChatOllama::builder()
        .base_url(base_url)
        .model("llama-mock")
        .build()?;

    let mut stream = model
        .stream(
            ChatInput {
                messages: vec![Message::human("stream")],
            },
            ChatModelOptions::default(),
        )
        .await?;
    let mut text = String::new();
    let mut finish_reason = None;
    let mut saw_model_metadata = false;

    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        if let Some(delta) = chunk.delta {
            text.push_str(&delta.as_text());
        }
        if chunk.metadata.get("model").is_some() {
            saw_model_metadata = true;
        }
        if chunk.finish_reason.is_some() {
            finish_reason = chunk.finish_reason;
        }
    }

    assert_eq!(text, "local stream");
    assert_eq!(finish_reason.as_deref(), Some("stop"));
    assert!(saw_model_metadata);
    Ok(())
}

#[tokio::test]
async fn chat_ollama_emits_stream_callbacks() -> langchain_core::Result<()> {
    let handler = InMemoryCallbackHandler::new();
    let base_url = spawn_stream_server(vec![
        r#"{"model":"llama-mock","message":{"role":"assistant","content":"local"},"done":false}"#,
        "\n",
        r#"{"model":"llama-mock","done":true,"done_reason":"stop"}"#,
        "\n",
    ])
    .await?;
    let model = ChatOllama::builder()
        .base_url(base_url)
        .model("llama-mock")
        .build()?;

    let stream = model
        .stream(
            ChatInput {
                messages: vec![Message::human("stream")],
            },
            ChatModelOptions::default()
                .with_callback_manager(CallbackManager::new().with_handler(handler.clone())),
        )
        .await?;
    let chunks = stream.collect::<Vec<_>>().await;
    let _chunks = chunks
        .into_iter()
        .collect::<langchain_core::Result<Vec<_>>>()?;
    let events = handler.events()?;

    assert!(events.len() >= 3);
    assert_eq!(events[0].kind, CallbackEventKind::Start);
    assert!(
        events
            .iter()
            .any(|event| event.kind == CallbackEventKind::Stream)
    );
    assert_eq!(
        events.last().map(|event| &event.kind),
        Some(&CallbackEventKind::End)
    );
    assert_eq!(events[0].run_name.as_deref(), Some("ollama.chat"));
    assert_eq!(
        events[0].metadata.get("provider"),
        Some(&serde_json::json!("ollama"))
    );
    assert_eq!(
        events[0].metadata.get("stream"),
        Some(&serde_json::json!(true))
    );
    Ok(())
}

async fn spawn_mock_server(
    status: &'static str,
    body: &'static str,
) -> langchain_core::Result<String> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let address = listener.local_addr()?;
    tokio::spawn(async move {
        if let Ok((mut socket, _peer)) = listener.accept().await {
            let mut buffer = vec![0_u8; 4096];
            let _read_result = socket.read(&mut buffer).await;
            let response = format!(
                "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            let _write_result = socket.write_all(response.as_bytes()).await;
        }
    });

    Ok(format!("http://{address}"))
}

async fn spawn_stream_server(chunks: Vec<&'static str>) -> langchain_core::Result<String> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let address = listener.local_addr()?;
    tokio::spawn(async move {
        if let Ok((mut socket, _peer)) = listener.accept().await {
            let mut buffer = vec![0_u8; 4096];
            let _read_result = socket.read(&mut buffer).await;
            let content_length = chunks.iter().map(|chunk| chunk.len()).sum::<usize>();
            let header = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/x-ndjson\r\ncontent-length: {content_length}\r\nconnection: close\r\n\r\n"
            );
            if socket.write_all(header.as_bytes()).await.is_ok() {
                for chunk in chunks {
                    let _write_result = socket.write_all(chunk.as_bytes()).await;
                    let _flush_result = socket.flush().await;
                    sleep(Duration::from_millis(1)).await;
                }
            }
        }
    });

    Ok(format!("http://{address}"))
}
