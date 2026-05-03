use langchain_core::{
    LangChainError,
    output_parsers::{JsonOutputParser, OutputParser, StringOutputParser, StructuredOutputParser},
};
use schemars::JsonSchema;
use serde::Deserialize;

#[derive(Debug, Deserialize, JsonSchema, PartialEq)]
struct Person {
    name: String,
}

#[test]
fn string_parser_returns_input() -> langchain_core::Result<()> {
    let parser = StringOutputParser::new();
    assert_eq!(parser.parse("hello")?, "hello");
    Ok(())
}

#[test]
fn json_parser_deserializes() -> langchain_core::Result<()> {
    let parser = JsonOutputParser::<Person>::new();
    let person = parser.parse(r#"{"name":"Alice"}"#)?;

    assert_eq!(
        person,
        Person {
            name: "Alice".to_string()
        }
    );
    Ok(())
}

#[test]
fn json_parser_reports_parser_errors() {
    let parser = JsonOutputParser::<Person>::new();
    let error = parser.parse("not json");

    assert!(matches!(error, Err(LangChainError::Parser(_))));
}

#[test]
fn structured_parser_exposes_schema_hint() -> langchain_core::Result<()> {
    let parser = StructuredOutputParser::<Person>::new();
    let schema = parser
        .schema_hint()
        .ok_or_else(|| LangChainError::Parser("schema should be generated".to_string()))?;
    let person = parser.parse(r#"{"name":"Alice"}"#)?;

    assert_eq!(schema["title"], "Person");
    assert_eq!(person.name, "Alice");
    Ok(())
}
