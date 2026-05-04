# langchain-classic

Compatibility boundary for future LangChain classic-style APIs in
`langchain-rs`.

This crate is intentionally small today. It keeps the workspace shape aligned
with the Python package mapping while newer Rust-native APIs live in
`langchain-core` and `langchain`.

## Usage

```toml
[dependencies]
langchain-classic = "0.1"
```

## Testing

```bash
cargo test -p langchain-classic
```
