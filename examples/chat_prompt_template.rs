use langchain_core::prompts::ChatPromptTemplate;

fn main() -> langchain_core::Result<()> {
    let prompt = ChatPromptTemplate::from_messages([
        ("system", "You are {name}."),
        ("human", "Explain {topic}."),
    ])?;
    let messages = prompt.format([("name", "a concise assistant"), ("topic", "Tokio")])?;

    for message in messages {
        println!("{}", message.content_text());
    }

    Ok(())
}
