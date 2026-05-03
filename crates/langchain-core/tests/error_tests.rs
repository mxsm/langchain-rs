use langchain_core::LangChainError;

#[test]
fn error_display_is_structured() {
    let error = LangChainError::Prompt("missing topic".to_string());
    assert_eq!(error.to_string(), "prompt error: missing topic");
}
