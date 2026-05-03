# langchain

Public re-export crate for the Rust-native LangChain workspace.

## Core API

This crate re-exports `langchain-core` and provides a `prelude` for application
code.

## Minimal Example

```rust
use langchain::prelude::*;

let message = Message::human("hello");
assert_eq!(message.content_text(), "hello");
```

## Feature Flags

- `text-splitters` (default): re-export `langchain-text-splitters`.

## Testing

```bash
cargo test -p langchain
```
