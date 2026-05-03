# langchain-openai

OpenAI integration for langchain-rs.

This crate contains provider-specific HTTP code for OpenAI-compatible chat and
embeddings APIs. It depends on `langchain-core`; core does not depend on this
crate.

## APIs

- `ChatOpenAI`
- `OpenAIEmbeddings`
- builder-based configuration
- environment loading through `OPENAI_API_KEY`, `OPENAI_MODEL`,
  `OPENAI_EMBEDDINGS_MODEL`, and optional `OPENAI_BASE_URL`
- structured API error parsing
- provider-neutral `ToolDefinition` mapping to OpenAI `tools`
- native SSE parsing for chat completion streaming
- callback emission for chat invoke, tool-enabled invoke, streaming, and
  embeddings paths

## Example

```rust
use langchain_core::models::chat::ChatModel;
use langchain_openai::ChatOpenAI;

# async fn run() -> langchain_core::Result<()> {
let model = ChatOpenAI::builder()
    .api_key("redacted")
    .model("configured-model")
    .build()?;

let output = model.invoke_text("Hello".to_string()).await?;
println!("{}", output.message.content_text());
# Ok(())
# }
```

## Streaming

`ChatOpenAI::stream` sends OpenAI chat completion requests with `stream: true`
and parses provider SSE events into `ChatStreamChunk` values. Text deltas are
returned as `MessageContent::Text`; streamed tool-call deltas are preserved in
chunk metadata under `tool_calls` and can be assembled with
`langchain_core::tools::ToolCallDeltaAccumulator`.

## Callbacks

Attach a `CallbackManager` through `ChatModelOptions::with_callback_manager` to
receive start/end/error events for chat calls and start/stream/end/error events
for streaming calls. Use `OpenAIEmbeddings::embed_query_with_callbacks` or
`OpenAIEmbeddings::embed_documents_with_callbacks` for embeddings lifecycle
events. Callback metadata includes provider and model information without
recording API keys.

## Tests

Mock HTTP tests run by default:

```bash
cargo test -p langchain-openai
```

Real network tests are ignored and require explicit environment configuration:

```bash
OPENAI_API_KEY=... OPENAI_MODEL=... cargo test -p langchain-openai -- --ignored
```
