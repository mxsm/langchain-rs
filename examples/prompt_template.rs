use langchain_core::prompts::PromptTemplate;

fn main() -> langchain_core::Result<()> {
    let prompt = PromptTemplate::new("Tell me about {topic}")?;
    let rendered = prompt.format([("topic", "Rust")])?;

    println!("{rendered}");
    Ok(())
}
