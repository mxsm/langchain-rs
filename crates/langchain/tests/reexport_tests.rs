use langchain::prelude::*;

#[test]
fn prelude_reexports_core_message() {
    let message = Message::human("hello");
    assert_eq!(message.content_text(), "hello");
}
