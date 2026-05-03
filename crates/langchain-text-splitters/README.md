# langchain-text-splitters

Synchronous text splitting utilities inspired by the LangChain Python
`langchain-text-splitters` package.

## Core API

- `TextSplitter`
- `CharacterTextSplitter`
- `RecursiveCharacterTextSplitter`
- `TokenTextSplitter`
- document splitting with `source_chunk` metadata
- optional `start_index` metadata on concrete splitter document methods

## Minimal Example

```rust
use langchain_text_splitters::{RecursiveCharacterTextSplitter, TextSplitter};

let splitter = RecursiveCharacterTextSplitter::builder()
    .chunk_size(100)
    .chunk_overlap(10)
    .build()?;
let chunks = splitter.split_text("hello world")?;
# Ok::<(), langchain_core::LangChainError>(())
```

## Token Splitter

`TokenTextSplitter` uses Unicode whitespace boundaries as a lightweight,
dependency-free token approximation.

## Feature Flags

No optional features are currently defined.

## Testing

```bash
cargo test -p langchain-text-splitters
```
