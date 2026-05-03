use langchain_core::messages::Message;

/// Assert that a message contains non-empty text.
pub fn assert_non_empty_message(message: &Message) {
    assert!(!message.content_text().is_empty());
}
