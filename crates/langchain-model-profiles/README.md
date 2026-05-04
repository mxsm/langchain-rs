# langchain-model-profiles

Model profile data structures for `langchain-rs` provider capability metadata.

This crate is the Rust-native counterpart for model profile information that
can be shared by provider crates without placing provider-specific clients in
`langchain-core`.

## Usage

```toml
[dependencies]
langchain-model-profiles = "0.1"
```

## Testing

```bash
cargo test -p langchain-model-profiles
```
