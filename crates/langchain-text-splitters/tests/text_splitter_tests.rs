use langchain_core::documents::Document;
use langchain_text_splitters::{
    CharacterTextSplitter, RecursiveCharacterTextSplitter, TextSplitter, TokenTextSplitter,
};

#[test]
fn character_splitter_splits_deterministically() -> langchain_core::Result<()> {
    let splitter = CharacterTextSplitter::builder()
        .separator(" ")
        .chunk_size(10)
        .chunk_overlap(0)
        .build()?;

    let chunks = splitter.split_text("alpha beta gamma")?;

    assert_eq!(chunks, vec!["alpha beta".to_string(), "gamma".to_string()]);
    Ok(())
}

#[test]
fn recursive_splitter_splits_long_text() -> langchain_core::Result<()> {
    let splitter = RecursiveCharacterTextSplitter::builder()
        .chunk_size(8)
        .chunk_overlap(0)
        .build()?;

    let chunks = splitter.split_text("alpha beta gamma")?;

    assert_eq!(
        chunks,
        vec!["alpha".to_string(), "beta".to_string(), "gamma".to_string()]
    );
    Ok(())
}

#[test]
fn splitter_preserves_document_metadata() -> langchain_core::Result<()> {
    let splitter = CharacterTextSplitter::builder()
        .separator(" ")
        .chunk_size(1)
        .chunk_overlap(0)
        .build()?;
    let mut metadata = serde_json::Map::new();
    metadata.insert("source".to_string(), serde_json::json!("unit"));

    let documents = splitter.split_documents(&[Document::with_metadata("a b c", metadata)])?;

    assert_eq!(documents.len(), 3);
    assert_eq!(
        documents[0].metadata.get("source"),
        Some(&serde_json::json!("unit"))
    );
    assert_eq!(
        documents[0].metadata.get("source_chunk"),
        Some(&serde_json::json!(true))
    );
    Ok(())
}

#[test]
fn splitter_can_record_start_indices() -> langchain_core::Result<()> {
    let splitter = CharacterTextSplitter::builder()
        .separator(" ")
        .chunk_size(1)
        .chunk_overlap(0)
        .add_start_index(true)
        .build()?;

    let documents = splitter.split_documents(&[Document::new("a b c")])?;

    assert_eq!(documents.len(), 3);
    assert_eq!(
        documents[0]
            .metadata
            .get("start_index")
            .and_then(serde_json::Value::as_u64),
        Some(0)
    );
    assert_eq!(
        documents[1]
            .metadata
            .get("start_index")
            .and_then(serde_json::Value::as_u64),
        Some(2)
    );
    Ok(())
}

#[test]
fn character_splitter_keeps_separators_when_configured() -> langchain_core::Result<()> {
    let splitter = CharacterTextSplitter::builder()
        .separator(",")
        .chunk_size(2)
        .chunk_overlap(0)
        .keep_separator(true)
        .build()?;

    let chunks = splitter.split_text("a,b,c")?;

    assert_eq!(
        chunks,
        vec!["a,".to_string(), "b,".to_string(), "c".to_string()]
    );
    Ok(())
}

#[test]
fn splitter_can_preserve_outer_whitespace() -> langchain_core::Result<()> {
    let splitter = CharacterTextSplitter::builder()
        .separator("|")
        .chunk_size(100)
        .chunk_overlap(0)
        .strip_whitespace(false)
        .build()?;

    let chunks = splitter.split_text(" a | b ")?;

    assert_eq!(chunks, vec![" a | b ".to_string()]);
    Ok(())
}

#[test]
fn recursive_splitter_accepts_custom_separators() -> langchain_core::Result<()> {
    let splitter = RecursiveCharacterTextSplitter::builder()
        .separators(["|", ""])
        .chunk_size(2)
        .chunk_overlap(0)
        .keep_separator(false)
        .build()?;

    let chunks = splitter.split_text("aa|bb|cc")?;

    assert_eq!(
        chunks,
        vec!["aa".to_string(), "bb".to_string(), "cc".to_string()]
    );
    Ok(())
}

#[test]
fn splitter_rejects_invalid_overlap() {
    let error = CharacterTextSplitter::builder()
        .chunk_size(2)
        .chunk_overlap(3)
        .build()
        .err();

    assert!(matches!(
        error,
        Some(langchain_core::LangChainError::Config(_))
    ));
}

#[test]
fn token_splitter_splits_on_whitespace_tokens() -> langchain_core::Result<()> {
    let splitter = TokenTextSplitter::builder()
        .chunk_size(3)
        .chunk_overlap(1)
        .build()?;

    let chunks = splitter.split_text("alpha beta gamma delta epsilon")?;

    assert_eq!(
        chunks,
        vec![
            "alpha beta gamma".to_string(),
            "gamma delta epsilon".to_string()
        ]
    );
    Ok(())
}

#[test]
fn token_splitter_preserves_inner_whitespace() -> langchain_core::Result<()> {
    let splitter = TokenTextSplitter::builder()
        .chunk_size(3)
        .chunk_overlap(0)
        .build()?;

    let chunks = splitter.split_text("alpha\tbeta\n gamma")?;

    assert_eq!(chunks, vec!["alpha\tbeta\n gamma".to_string()]);
    Ok(())
}

#[test]
fn token_splitter_records_document_start_indices() -> langchain_core::Result<()> {
    let splitter = TokenTextSplitter::builder()
        .chunk_size(2)
        .chunk_overlap(1)
        .add_start_index(true)
        .build()?;

    let documents = splitter.split_documents(&[Document::new("one two three")])?;

    assert_eq!(documents.len(), 2);
    assert_eq!(
        documents[0]
            .metadata
            .get("start_index")
            .and_then(serde_json::Value::as_u64),
        Some(0)
    );
    assert_eq!(
        documents[1]
            .metadata
            .get("start_index")
            .and_then(serde_json::Value::as_u64),
        Some(4)
    );
    Ok(())
}
