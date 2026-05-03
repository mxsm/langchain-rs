use langchain_text_splitters::{RecursiveCharacterTextSplitter, TextSplitter};

fn main() -> langchain_core::Result<()> {
    let splitter = RecursiveCharacterTextSplitter::builder()
        .chunk_size(16)
        .chunk_overlap(0)
        .build()?;
    let chunks = splitter.split_text("Rust async with Tokio")?;

    for chunk in chunks {
        println!("{chunk}");
    }

    Ok(())
}
