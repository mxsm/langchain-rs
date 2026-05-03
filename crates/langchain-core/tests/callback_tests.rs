use langchain_core::{
    LangChainError, Result,
    callbacks::{
        CallbackEvent, CallbackEventKind, CallbackHandler, CallbackManager,
        InMemoryCallbackHandler, TracingCallbackHandler,
    },
    runnable::RunnableConfig,
};
use uuid::Uuid;

#[test]
fn callback_manager_records_lifecycle_events() -> Result<()> {
    let handler = InMemoryCallbackHandler::new();
    let manager = CallbackManager::new().with_handler(handler.clone());
    let mut metadata = serde_json::Map::new();
    metadata.insert("component".to_string(), serde_json::json!("unit"));

    let run = manager.start_run(
        Some("callback-test".to_string()),
        vec!["test".to_string()],
        metadata,
        Some(serde_json::json!({"input": "hello"})),
    )?;
    run.stream(serde_json::json!({"delta": "he"}))?;
    run.end(serde_json::json!({"output": "hello"}))?;
    let events = handler.events()?;

    assert_eq!(events.len(), 3);
    assert_eq!(events[0].kind, CallbackEventKind::Start);
    assert_eq!(events[1].kind, CallbackEventKind::Stream);
    assert_eq!(events[2].kind, CallbackEventKind::End);
    assert_eq!(events[0].run_id, run.run_id());
    assert_eq!(events[0].run_name.as_deref(), Some("callback-test"));
    assert_eq!(events[0].tags, vec!["test".to_string()]);
    assert_eq!(
        events[0].payload.as_ref(),
        Some(&serde_json::json!({"input": "hello"}))
    );
    assert_eq!(
        events[2].payload.as_ref(),
        Some(&serde_json::json!({"output": "hello"}))
    );
    Ok(())
}

#[test]
fn callback_manager_records_child_and_error_events() -> Result<()> {
    let handler = InMemoryCallbackHandler::new();
    let manager = CallbackManager::new().with_handler(handler.clone());
    let parent_id = Uuid::new_v4();

    let run = manager.start_child_run(
        parent_id,
        Some("child".to_string()),
        Vec::new(),
        serde_json::Map::new(),
        None,
    )?;
    run.error("boom")?;
    let events = handler.events()?;

    assert_eq!(events.len(), 2);
    assert_eq!(events[0].parent_run_id, Some(parent_id));
    assert_eq!(events[1].kind, CallbackEventKind::Error);
    assert_eq!(events[1].error.as_deref(), Some("boom"));
    Ok(())
}

#[test]
fn callback_run_starts_child_run() -> Result<()> {
    let handler = InMemoryCallbackHandler::new();
    let manager = CallbackManager::new().with_handler(handler.clone());
    let parent = manager.start_run(
        Some("parent".to_string()),
        Vec::new(),
        serde_json::Map::new(),
        None,
    )?;
    let child = parent.start_child_run(
        Some("child".to_string()),
        Vec::new(),
        serde_json::Map::new(),
        Some(serde_json::json!({"input": true})),
    )?;
    child.end(serde_json::json!({"output": true}))?;
    parent.end(serde_json::json!({"done": true}))?;
    let events = handler.events()?;

    assert_eq!(events.len(), 4);
    assert_eq!(events[0].run_id, parent.run_id());
    assert_eq!(events[1].run_id, child.run_id());
    assert_eq!(events[1].parent_run_id, Some(parent.run_id()));
    assert_eq!(events[2].parent_run_id, Some(parent.run_id()));
    assert_eq!(events[3].run_id, parent.run_id());
    assert_eq!(events[1].run_name.as_deref(), Some("child"));
    Ok(())
}

#[test]
fn callback_manager_propagates_handler_errors() {
    let manager = CallbackManager::new().with_handler(FailingCallbackHandler);
    let event = CallbackEvent::new(Uuid::new_v4(), CallbackEventKind::Start);

    let error = manager.emit(event).err();

    assert!(matches!(
        error,
        Some(LangChainError::Other(message)) if message.contains("callback failed")
    ));
}

#[test]
fn runnable_config_carries_callbacks_but_skips_them_in_serde() -> Result<()> {
    let handler = InMemoryCallbackHandler::new();
    let config = RunnableConfig::new()
        .with_run_name("configured")
        .with_tag("observed")
        .with_callback_handler(handler);
    let serialized = serde_json::to_value(&config)?;
    let roundtrip: RunnableConfig = serde_json::from_value(serialized.clone())?;

    assert_eq!(
        serialized.pointer("/run_name"),
        Some(&serde_json::json!("configured"))
    );
    assert!(serialized.pointer("/callbacks").is_none());
    assert_eq!(config, roundtrip);
    assert_eq!(config.callbacks.handler_count(), 1);
    assert!(roundtrip.callbacks.is_empty());
    Ok(())
}

#[test]
fn tracing_callback_handler_accepts_events() -> Result<()> {
    let handler = TracingCallbackHandler::new();
    let event = CallbackEvent::new(Uuid::new_v4(), CallbackEventKind::Start).with_run_name("trace");

    handler.handle(&event)
}

struct FailingCallbackHandler;

impl CallbackHandler for FailingCallbackHandler {
    fn handle(&self, _event: &CallbackEvent) -> Result<()> {
        Err(LangChainError::Other("callback failed".to_string()))
    }
}
