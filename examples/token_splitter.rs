use langchain_text_splitters::{TextSplitter, TokenTextSplitter};

fn main() -> langchain_core::Result<()> {
    let splitter = TokenTextSplitter::builder()
        .chunk_size(4)
        .chunk_overlap(1)
        .build()?;

    for chunk in splitter.split_text("Rust async code stays explicit and typed")? {
        println!("{chunk}");
    }

    Ok(())
}
