use futures_util::StreamExt;
use langchain_core::{
    callbacks::{CallbackEventKind, CallbackManager, InMemoryCallbackHandler},
    messages::{Message, ToolCall},
    models::{
        chat::{ChatInput, ChatModel, ChatModelOptions},
        embeddings::Embeddings,
    },
    tools::{ToolCallDeltaAccumulator, ToolDefinition},
};
use langchain_openai::{ChatOpenAI, OpenAIEmbeddings};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
    sync::oneshot,
    time::{Duration, sleep},
};

#[tokio::test]
async fn chat_openai_uses_mock_http_response() -> langchain_core::Result<()> {
    let base_url = spawn_mock_server(
        "200 OK",
        r#"{"model":"mock-chat","choices":[{"message":{"content":"pong"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}"#,
    )
    .await?;
    let model = ChatOpenAI::builder()
        .api_key("test-key")
        .base_url(base_url)
        .model("mock-chat")
        .build()?;

    let output = model.invoke_text("ping".to_string()).await?;

    assert_eq!(output.message.content_text(), "pong");
    assert_eq!(output.model_name.as_deref(), Some("mock-chat"));
    assert_eq!(output.finish_reason.as_deref(), Some("stop"));
    Ok(())
}

#[tokio::test]
async fn chat_openai_emits_invoke_callbacks() -> langchain_core::Result<()> {
    let handler = InMemoryCallbackHandler::new();
    let base_url = spawn_mock_server(
        "200 OK",
        r#"{"model":"mock-chat","choices":[{"message":{"content":"pong"},"finish_reason":"stop"}]}"#,
    )
    .await?;
    let model = ChatOpenAI::builder()
        .api_key("test-key")
        .base_url(base_url)
        .model("mock-chat")
        .build()?;

    let output = model
        .invoke(
            ChatInput {
                messages: vec![Message::human("ping")],
            },
            ChatModelOptions::default()
                .with_callback_manager(CallbackManager::new().with_handler(handler.clone())),
        )
        .await?;
    let events = handler.events()?;

    assert_eq!(output.message.content_text(), "pong");
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].kind, CallbackEventKind::Start);
    assert_eq!(events[1].kind, CallbackEventKind::End);
    assert_eq!(events[0].run_name.as_deref(), Some("openai.chat"));
    assert_eq!(
        events[0].metadata.get("provider"),
        Some(&serde_json::json!("openai"))
    );
    assert_eq!(
        events[0].metadata.get("stream"),
        Some(&serde_json::json!(false))
    );
    Ok(())
}

#[tokio::test]
async fn chat_openai_emits_error_callbacks() -> langchain_core::Result<()> {
    let handler = InMemoryCallbackHandler::new();
    let base_url = spawn_mock_server(
        "401 Unauthorized",
        r#"{"error":{"message":"invalid api key"}}"#,
    )
    .await?;
    let model = ChatOpenAI::builder()
        .api_key("test-key")
        .base_url(base_url)
        .model("mock-chat")
        .build()?;

    let error = model
        .invoke(
            ChatInput {
                messages: vec![Message::human("ping")],
            },
            ChatModelOptions::default()
                .with_callback_manager(CallbackManager::new().with_handler(handler.clone())),
        )
        .await
        .err();
    let events = handler.events()?;

    assert!(matches!(
        error,
        Some(langchain_core::LangChainError::Model(_))
    ));
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].kind, CallbackEventKind::Start);
    assert_eq!(events[1].kind, CallbackEventKind::Error);
    assert!(
        events[1]
            .error
            .as_deref()
            .is_some_and(|message| message.contains("invalid api key"))
    );
    Ok(())
}

#[tokio::test]
async fn openai_embeddings_use_mock_http_response() -> langchain_core::Result<()> {
    let base_url = spawn_mock_server(
        "200 OK",
        r#"{"data":[{"index":0,"embedding":[0.1,0.2,0.3]}]}"#,
    )
    .await?;
    let embeddings = OpenAIEmbeddings::builder()
        .api_key("test-key")
        .base_url(base_url)
        .model("mock-embedding")
        .build()?;

    let vector = embeddings.embed_query("hello".to_string()).await?;

    assert_eq!(vector, vec![0.1, 0.2, 0.3]);
    Ok(())
}

#[tokio::test]
async fn openai_embeddings_emit_callbacks() -> langchain_core::Result<()> {
    let handler = InMemoryCallbackHandler::new();
    let base_url = spawn_mock_server(
        "200 OK",
        r#"{"data":[{"index":0,"embedding":[0.1,0.2,0.3]}]}"#,
    )
    .await?;
    let embeddings = OpenAIEmbeddings::builder()
        .api_key("test-key")
        .base_url(base_url)
        .model("mock-embedding")
        .build()?;

    let vector = embeddings
        .embed_query_with_callbacks(
            "hello".to_string(),
            CallbackManager::new().with_handler(handler.clone()),
        )
        .await?;
    let events = handler.events()?;

    assert_eq!(vector, vec![0.1, 0.2, 0.3]);
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].kind, CallbackEventKind::Start);
    assert_eq!(events[1].kind, CallbackEventKind::End);
    assert_eq!(events[0].run_name.as_deref(), Some("openai.embeddings"));
    assert_eq!(
        events[0].metadata.get("provider"),
        Some(&serde_json::json!("openai"))
    );
    assert_eq!(
        events[0].metadata.get("operation"),
        Some(&serde_json::json!("query"))
    );
    assert_eq!(
        events[1].payload,
        Some(serde_json::json!({"output_count":1,"dimension":3}))
    );
    Ok(())
}

#[tokio::test]
async fn openai_embeddings_emit_error_callbacks() -> langchain_core::Result<()> {
    let handler = InMemoryCallbackHandler::new();
    let base_url = spawn_mock_server(
        "400 Bad Request",
        r#"{"error":{"message":"bad embedding request"}}"#,
    )
    .await?;
    let embeddings = OpenAIEmbeddings::builder()
        .api_key("test-key")
        .base_url(base_url)
        .model("mock-embedding")
        .build()?;

    let error = embeddings
        .embed_documents_with_callbacks(
            vec!["hello".to_string()],
            CallbackManager::new().with_handler(handler.clone()),
        )
        .await
        .err();
    let events = handler.events()?;

    assert!(matches!(
        error,
        Some(langchain_core::LangChainError::Model(message))
            if message.contains("bad embedding request")
    ));
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].kind, CallbackEventKind::Start);
    assert_eq!(events[1].kind, CallbackEventKind::Error);
    Ok(())
}

#[tokio::test]
async fn chat_openai_reports_structured_error_response() -> langchain_core::Result<()> {
    let base_url = spawn_mock_server(
        "401 Unauthorized",
        r#"{"error":{"message":"invalid api key"}}"#,
    )
    .await?;
    let model = ChatOpenAI::builder()
        .api_key("test-key")
        .base_url(base_url)
        .model("mock-chat")
        .build()?;

    let error = model
        .invoke_messages(vec![Message::human("ping")])
        .await
        .err();

    assert!(matches!(
        error,
        Some(langchain_core::LangChainError::Model(message)) if message.contains("invalid api key")
    ));
    Ok(())
}

#[tokio::test]
async fn chat_openai_maps_tool_definitions_into_request_body() -> langchain_core::Result<()> {
    let (base_url, body_receiver) = spawn_capture_server(
        "200 OK",
        r#"{"model":"mock-chat","choices":[{"message":{"content":"tool ready"},"finish_reason":"stop"}]}"#,
    )
    .await?;
    let model = ChatOpenAI::builder()
        .api_key("test-key")
        .base_url(base_url)
        .model("mock-chat")
        .build()?;
    let tool = ToolDefinition::new(
        "lookup_weather",
        "Look up weather by city.",
        serde_json::json!({
            "type": "object",
            "properties": {
                "city": { "type": "string" }
            },
            "required": ["city"]
        }),
    )?;

    let output = model
        .invoke_messages_with_tools(vec![Message::human("weather")], vec![tool])
        .await?;
    let body = body_receiver.await.map_err(|error| {
        langchain_core::LangChainError::Other(format!("mock server did not send body: {error}"))
    })?;
    let body: serde_json::Value = serde_json::from_str(&body)?;

    assert_eq!(output.message.content_text(), "tool ready");
    assert_eq!(
        body.pointer("/tools/0/type"),
        Some(&serde_json::json!("function"))
    );
    assert_eq!(
        body.pointer("/tools/0/function/name"),
        Some(&serde_json::json!("lookup_weather"))
    );
    assert_eq!(
        body.pointer("/tools/0/function/parameters/properties/city/type"),
        Some(&serde_json::json!("string"))
    );
    Ok(())
}

#[tokio::test]
async fn chat_openai_streams_native_sse_chunks() -> langchain_core::Result<()> {
    let base_url = spawn_stream_server(vec![
        r#"data: {"choices":[{"delta":{"content":"hello"},"finish_reason":null}]}"#,
        "\n\n",
        r#"data: {"choices":[{"delta":{"content":" world"},"finish_reason":null}]}"#,
        "\n\n",
        r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call-1","function":{"name":"lookup_weather","arguments":"{\"city\":\"Paris\"}"}}]},"finish_reason":null}]}"#,
        "\n\n",
        r#"data: {"choices":[{"delta":{},"finish_reason":"stop"}]}"#,
        "\n\n",
        "data: [DONE]\n\n",
    ])
    .await?;
    let model = ChatOpenAI::builder()
        .api_key("test-key")
        .base_url(base_url)
        .model("mock-chat")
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
    let mut saw_tool_call_delta = false;
    let mut tool_call_accumulator = ToolCallDeltaAccumulator::new();

    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        tool_call_accumulator.push_chunk(&chunk)?;
        if let Some(delta) = chunk.delta {
            text.push_str(&delta.as_text());
        }
        if chunk.metadata.get("tool_calls").is_some() {
            saw_tool_call_delta = true;
        }
        if chunk.finish_reason.is_some() {
            finish_reason = chunk.finish_reason;
        }
    }

    assert_eq!(text, "hello world");
    assert_eq!(finish_reason.as_deref(), Some("stop"));
    assert!(saw_tool_call_delta);
    assert_eq!(
        tool_call_accumulator.finish()?,
        vec![ToolCall::new(
            "call-1",
            "lookup_weather",
            serde_json::json!({"city": "Paris"})
        )]
    );
    Ok(())
}

#[tokio::test]
async fn chat_openai_emits_stream_callbacks() -> langchain_core::Result<()> {
    let handler = InMemoryCallbackHandler::new();
    let base_url = spawn_stream_server(vec![
        r#"data: {"choices":[{"delta":{"content":"hello"},"finish_reason":null}]}"#,
        "\n\n",
        r#"data: {"choices":[{"delta":{},"finish_reason":"stop"}]}"#,
        "\n\n",
        "data: [DONE]\n\n",
    ])
    .await?;
    let model = ChatOpenAI::builder()
        .api_key("test-key")
        .base_url(base_url)
        .model("mock-chat")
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
    assert_eq!(
        events[0].metadata.get("stream"),
        Some(&serde_json::json!(true))
    );
    Ok(())
}

#[tokio::test]
#[ignore = "requires OPENAI_API_KEY and OPENAI_MODEL"]
async fn chat_openai_real_call() -> langchain_core::Result<()> {
    let Ok(api_key) = std::env::var("OPENAI_API_KEY") else {
        return Ok(());
    };
    let Ok(model_name) = std::env::var("OPENAI_MODEL") else {
        return Ok(());
    };

    let mut builder = ChatOpenAI::builder().api_key(api_key).model(model_name);
    if let Ok(base_url) = std::env::var("OPENAI_BASE_URL") {
        builder = builder.base_url(base_url);
    }

    let model = builder.build()?;
    let output = model.invoke_text("Hello".to_string()).await?;

    assert!(!output.message.content_text().is_empty());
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

async fn spawn_capture_server(
    status: &'static str,
    body: &'static str,
) -> langchain_core::Result<(String, oneshot::Receiver<String>)> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let address = listener.local_addr()?;
    let (sender, receiver) = oneshot::channel();
    tokio::spawn(async move {
        if let Ok((mut socket, _peer)) = listener.accept().await {
            if let Ok(request_body) = read_http_body(&mut socket).await {
                let _send_result = sender.send(request_body);
            }
            let response = format!(
                "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            let _write_result = socket.write_all(response.as_bytes()).await;
        }
    });

    Ok((format!("http://{address}"), receiver))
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
                "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {content_length}\r\nconnection: close\r\n\r\n"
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

async fn read_http_body(socket: &mut tokio::net::TcpStream) -> langchain_core::Result<String> {
    let mut buffer = Vec::new();
    let mut chunk = [0_u8; 1024];

    for _ in 0..16 {
        let read = socket.read(&mut chunk).await?;
        if read == 0 {
            break;
        }
        buffer.extend_from_slice(&chunk[..read]);
        if let Some(body) = try_parse_http_body(&buffer) {
            return Ok(body);
        }
    }

    Ok(String::new())
}

fn try_parse_http_body(buffer: &[u8]) -> Option<String> {
    let header_end = buffer
        .windows(4)
        .position(|window| window == b"\r\n\r\n")?
        .saturating_add(4);
    let headers = String::from_utf8_lossy(&buffer[..header_end]);
    let content_length = headers.lines().find_map(|line| {
        let lower = line.to_ascii_lowercase();
        lower
            .strip_prefix("content-length:")
            .and_then(|value| value.trim().parse::<usize>().ok())
    })?;
    let body_end = header_end.saturating_add(content_length);
    if buffer.len() < body_end {
        return None;
    }

    Some(String::from_utf8_lossy(&buffer[header_end..body_end]).to_string())
}
