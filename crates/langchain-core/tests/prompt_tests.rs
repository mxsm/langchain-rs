use langchain_core::{
    LangChainError,
    messages::Message,
    prompts::{ChatPromptTemplate, PromptTemplate},
};

#[test]
fn prompt_formats_variables() -> langchain_core::Result<()> {
    let prompt = PromptTemplate::new("Tell me about {topic}")?;
    let rendered = prompt.format([("topic", "Rust")])?;

    assert_eq!(rendered, "Tell me about Rust");
    assert_eq!(prompt.input_variables(), &["topic".to_string()]);
    Ok(())
}

#[test]
fn prompt_supports_escaped_braces() -> langchain_core::Result<()> {
    let prompt = PromptTemplate::new("Use {{ and }} with {name}")?;
    let rendered = prompt.format([("name", "Rust")])?;

    assert_eq!(rendered, "Use { and } with Rust");
    Ok(())
}

#[test]
fn prompt_formats_from_map() -> langchain_core::Result<()> {
    let prompt = PromptTemplate::new("Hello {name}")?;
    let values = [("name".to_string(), "Ada".to_string())]
        .into_iter()
        .collect();

    assert_eq!(prompt.format_map(&values)?, "Hello Ada");
    Ok(())
}

#[test]
fn prompt_supports_partial_variables() -> langchain_core::Result<()> {
    let prompt = PromptTemplate::new("{greeting}, {name}")?.partial([("greeting", "Hello")])?;

    assert_eq!(prompt.input_variables(), &["name".to_string()]);
    assert_eq!(
        prompt.partial_variables().get("greeting"),
        Some(&"Hello".to_string())
    );
    assert_eq!(prompt.format([("name", "Ada")])?, "Hello, Ada");
    Ok(())
}

#[test]
fn prompt_rejects_unknown_partial_variables() -> langchain_core::Result<()> {
    let prompt = PromptTemplate::new("Hello {name}")?;
    let error = prompt.partial([("missing", "value")]);

    assert!(matches!(error, Err(LangChainError::Prompt(_))));
    Ok(())
}

#[test]
fn prompt_rejects_missing_variables() -> langchain_core::Result<()> {
    let prompt = PromptTemplate::new("Hello {name}")?;
    let error = prompt.format(std::iter::empty::<(&str, &str)>());

    assert!(matches!(error, Err(LangChainError::Prompt(_))));
    Ok(())
}

#[test]
fn prompt_rejects_extra_variables() -> langchain_core::Result<()> {
    let prompt = PromptTemplate::new("Hello {name}")?;
    let error = prompt.format([("name", "Ada"), ("extra", "ignored")]);

    assert!(matches!(error, Err(LangChainError::Prompt(_))));
    Ok(())
}

#[test]
fn chat_prompt_formats_messages() -> langchain_core::Result<()> {
    let prompt = ChatPromptTemplate::from_messages([
        ("system", "You are {name}."),
        ("human", "Tell me about {topic}."),
    ])?;
    let messages = prompt.format([("name", "R2D2"), ("topic", "Rust")])?;

    assert_eq!(messages.len(), 2);
    assert!(matches!(messages[0], Message::System(_)));
    assert_eq!(messages[1].content_text(), "Tell me about Rust.");
    Ok(())
}

#[test]
fn chat_prompt_supports_from_template_and_partial() -> langchain_core::Result<()> {
    let prompt = ChatPromptTemplate::from_template("Hello {name} from {place}")?
        .partial([("place", "Rust")])?;
    let messages = prompt.format([("name", "Ada")])?;

    assert_eq!(prompt.input_variables(), &["name".to_string()]);
    assert!(matches!(messages[0], Message::Human(_)));
    assert_eq!(messages[0].content_text(), "Hello Ada from Rust");
    Ok(())
}

#[test]
fn chat_prompt_rejects_unknown_partial_variables() -> langchain_core::Result<()> {
    let prompt = ChatPromptTemplate::from_messages([("human", "Hello {name}")])?;
    let error = prompt.partial([("other", "value")]);

    assert!(matches!(error, Err(LangChainError::Prompt(_))));
    Ok(())
}
