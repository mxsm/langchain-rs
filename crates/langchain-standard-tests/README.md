# langchain-standard-tests

Shared provider conformance test helpers for `langchain-rs` crates.

The crate provides small provider-independent contract helpers that provider
crates can reuse as OpenAI, Anthropic, Ollama, Qdrant, and OpenAI-compatible
wrappers grow toward broader parity.

## Core API

- `ChatModelContract`
- `assert_chat_model_contract`
- `assert_chat_model_stream_contract`
- `collect_chat_stream_text`
- `EmbeddingsContract`
- `assert_embeddings_contract`
- `VectorStoreContract`
- `assert_vector_store_contract`
- `RetrieverContract`
- `assert_retriever_contract`
- `assert_non_empty_message`
- `assert_non_empty_documents`

## Usage

```toml
[dev-dependencies]
langchain-standard-tests = "0.1"
```

```rust
use langchain_core::models::mock::MockChatModel;
use langchain_standard_tests::{ChatModelContract, assert_chat_model_contract};

# async fn run() -> langchain_core::Result<()> {
let model = MockChatModel::echo();
let output = assert_chat_model_contract(
    &model,
    ChatModelContract::new()
        .with_input("hello")
        .with_expected_substring("hello")
        .requiring_model_name(),
)
.await?;

assert!(!output.message.content_text().is_empty());
# Ok(())
# }
```

## Testing

```bash
cargo test -p langchain-standard-tests
```
