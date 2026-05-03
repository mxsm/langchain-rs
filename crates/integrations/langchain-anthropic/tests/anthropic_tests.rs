use futures_util::StreamExt;
use langchain_anthropic::ChatAnthropic;
use langchain_core::{
    callbacks::{CallbackEventKind, CallbackManager, InMemoryCallbackHandler},
    messages::{Message, ToolCall},
    models::chat::{ChatInput, ChatModel, ChatModelOptions},
    tools::{ToolCallDeltaAccumulator, ToolDefinition},
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
    sync::oneshot,
    time::{Duration, sleep},
};

#[tokio::test]
async fn chat_anthropic_uses_mock_http_response() -> langchain_core::Result<()> {
    let base_url = spawn_mock_server(
        "200 OK",
        r#"{"model":"claude-mock","content":[{"type":"text","text":"hello"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}"#,
    )
    .await?;
    let model = ChatAnthropic::builder()
        .api_key("test-key")
        .base_url(base_url)
        .model("claude-mock")
        .build()?;

    let output = model.invoke_text("hi".to_string()).await?;

    assert_eq!(output.message.content_text(), "hello");
    assert_eq!(output.model_name.as_deref(), Some("claude-mock"));
    assert_eq!(output.finish_reason.as_deref(), Some("end_turn"));
    Ok(())
}

#[tokio::test]
async fn chat_anthropic_emits_invoke_callbacks() -> langchain_core::Result<()> {
    let handler = InMemoryCallbackHandler::new();
    let base_url = spawn_mock_server(
        "200 OK",
        r#"{"model":"claude-mock","content":[{"type":"text","text":"hello"}],"stop_reason":"end_turn"}"#,
    )
    .await?;
    let model = ChatAnthropic::builder()
        .api_key("test-key")
        .base_url(base_url)
        .model("claude-mock")
        .build()?;

    let output = model
        .invoke(
            ChatInput {
                messages: vec![Message::human("hi")],
            },
            ChatModelOptions::default()
                .with_callback_manager(CallbackManager::new().with_handler(handler.clone())),
        )
        .await?;
    let events = handler.events()?;

    assert_eq!(output.message.content_text(), "hello");
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].kind, CallbackEventKind::Start);
    assert_eq!(events[1].kind, CallbackEventKind::End);
    assert_eq!(events[0].run_name.as_deref(), Some("anthropic.chat"));
    assert_eq!(
        events[0].metadata.get("provider"),
        Some(&serde_json::json!("anthropic"))
    );
    Ok(())
}

#[tokio::test]
async fn chat_anthropic_reports_error_response() -> langchain_core::Result<()> {
    let base_url =
        spawn_mock_server("400 Bad Request", r#"{"error":{"message":"bad request"}}"#).await?;
    let model = ChatAnthropic::builder()
        .api_key("test-key")
        .base_url(base_url)
        .model("claude-mock")
        .build()?;

    let error = model.invoke_text("hi".to_string()).await.err();

    assert!(matches!(
        error,
        Some(langchain_core::LangChainError::Model(message)) if message.contains("bad request")
    ));
    Ok(())
}

#[tokio::test]
async fn chat_anthropic_emits_error_callbacks() -> langchain_core::Result<()> {
    let handler = InMemoryCallbackHandler::new();
    let base_url =
        spawn_mock_server("400 Bad Request", r#"{"error":{"message":"bad request"}}"#).await?;
    let model = ChatAnthropic::builder()
        .api_key("test-key")
        .base_url(base_url)
        .model("claude-mock")
        .build()?;

    let error = model
        .invoke(
            ChatInput {
                messages: vec![Message::human("hi")],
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
            .is_some_and(|message| message.contains("bad request"))
    );
    Ok(())
}

#[tokio::test]
async fn chat_anthropic_maps_tool_definitions_into_request_body() -> langchain_core::Result<()> {
    let (base_url, body_receiver) = spawn_capture_server(
        "200 OK",
        r#"{"model":"claude-mock","content":[{"type":"text","text":"tool ready"}],"stop_reason":"end_turn"}"#,
    )
    .await?;
    let model = ChatAnthropic::builder()
        .api_key("test-key")
        .base_url(base_url)
        .model("claude-mock")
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
        body.pointer("/tools/0/name"),
        Some(&serde_json::json!("lookup_weather"))
    );
    assert_eq!(
        body.pointer("/tools/0/input_schema/properties/city/type"),
        Some(&serde_json::json!("string"))
    );
    Ok(())
}

#[tokio::test]
async fn chat_anthropic_streams_native_sse_chunks() -> langchain_core::Result<()> {
    let base_url = spawn_stream_server(vec![
        "event: message_start\n",
        r#"data: {"type":"message_start","message":{"id":"msg-1","type":"message","role":"assistant","content":[],"model":"claude-mock"}}"#,
        "\n\n",
        "event: content_block_delta\n",
        r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hello"}}"#,
        "\n\n",
        "event: content_block_delta\n",
        r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" world"}}"#,
        "\n\n",
        "event: content_block_start\n",
        r#"data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu-1","name":"lookup_weather","input":{}}}"#,
        "\n\n",
        "event: content_block_delta\n",
        r#"data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\"city\":\"Paris\"}"}}"#,
        "\n\n",
        "event: message_delta\n",
        r#"data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":2}}"#,
        "\n\n",
        "event: message_stop\n",
        r#"data: {"type":"message_stop"}"#,
        "\n\n",
    ])
    .await?;
    let model = ChatAnthropic::builder()
        .api_key("test-key")
        .base_url(base_url)
        .model("claude-mock")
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
    let mut saw_tool_metadata = false;
    let mut tool_call_accumulator = ToolCallDeltaAccumulator::new();

    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        tool_call_accumulator.push_chunk(&chunk)?;
        if let Some(delta) = chunk.delta {
            text.push_str(&delta.as_text());
        }
        if chunk.metadata.get("content_block").is_some()
            || chunk.metadata.get("partial_json_delta").is_some()
        {
            saw_tool_metadata = true;
        }
        if chunk.finish_reason.is_some() {
            finish_reason = chunk.finish_reason;
        }
    }

    assert_eq!(text, "hello world");
    assert_eq!(finish_reason.as_deref(), Some("end_turn"));
    assert!(saw_tool_metadata);
    assert_eq!(
        tool_call_accumulator.finish()?,
        vec![ToolCall::new(
            "toolu-1",
            "lookup_weather",
            serde_json::json!({"city": "Paris"})
        )]
    );
    Ok(())
}

#[tokio::test]
async fn chat_anthropic_emits_stream_callbacks() -> langchain_core::Result<()> {
    let handler = InMemoryCallbackHandler::new();
    let base_url = spawn_stream_server(vec![
        "event: content_block_delta\n",
        r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hello"}}"#,
        "\n\n",
        "event: message_delta\n",
        r#"data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":2}}"#,
        "\n\n",
        "event: message_stop\n",
        r#"data: {"type":"message_stop"}"#,
        "\n\n",
    ])
    .await?;
    let model = ChatAnthropic::builder()
        .api_key("test-key")
        .base_url(base_url)
        .model("claude-mock")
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
