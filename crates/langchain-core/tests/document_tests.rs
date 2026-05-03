use langchain_core::documents::Document;

#[test]
fn document_serde_roundtrip_and_metadata_helpers() -> langchain_core::Result<()> {
    let document = Document::new("hello")
        .with_metadata_value("source", serde_json::json!("unit"))
        .with_metadata_value("page", serde_json::json!(1));

    let encoded = serde_json::to_string(&document)?;
    let decoded: Document = serde_json::from_str(&encoded)?;

    assert_eq!(decoded, document);
    assert_eq!(
        decoded.metadata_value("source"),
        Some(&serde_json::json!("unit"))
    );
    assert!(!decoded.is_empty());
    Ok(())
}

#[test]
fn empty_document_reports_empty_content() {
    let document = Document::new("");
    assert!(document.is_empty());
}
