use langchain_core::messages::{
    AiMessage, HumanMessage, Message, MessageContent, MessagePart, ToolCall,
};

#[test]
fn message_serde_roundtrip() -> langchain_core::Result<()> {
    let message = Message::Human(langchain_core::messages::HumanMessage {
        content: MessageContent::Parts(vec![
            MessagePart::Text {
                text: "hello".to_string(),
            },
            MessagePart::Json {
                value: serde_json::json!({"k": "v"}),
            },
        ]),
        name: Some("tester".to_string()),
        metadata: serde_json::Map::new(),
    });

    let encoded = serde_json::to_string(&message)?;
    let decoded: Message = serde_json::from_str(&encoded)?;

    assert_eq!(decoded, message);
    assert_eq!(decoded.content_text(), "hello");
    Ok(())
}

#[test]
fn message_helpers_cover_roles_metadata_and_tool_calls() -> langchain_core::Result<()> {
    let tool_call = ToolCall::new("call-1", "lookup", serde_json::json!({"query": "rust"}));
    let message = Message::Ai(
        AiMessage::with_content(MessageContent::parts(vec![
            MessagePart::text("Use the tool"),
            MessagePart::image_url("https://example.com/image.png"),
        ]))
        .with_tool_call(tool_call.clone())
        .with_metadata_value("model", serde_json::json!("mock")),
    );

    assert_eq!(message.role(), "ai");
    assert_eq!(message.content_text(), "Use the tool");
    assert_eq!(
        message.metadata().get("model"),
        Some(&serde_json::json!("mock"))
    );

    let encoded = serde_json::to_value(&message)?;
    assert_eq!(encoded["type"], "ai");
    assert_eq!(tool_call.name, "lookup");
    Ok(())
}

#[test]
fn human_message_builder_sets_name_and_metadata() {
    let message = HumanMessage::new("hello")
        .with_name("alice")
        .with_metadata_value("tenant", serde_json::json!("test"));

    assert_eq!(message.name.as_deref(), Some("alice"));
    assert_eq!(
        message.metadata.get("tenant"),
        Some(&serde_json::json!("test"))
    );
}
