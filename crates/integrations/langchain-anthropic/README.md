# langchain-anthropic

Anthropic chat integration for langchain-rs.

## APIs

- `ChatAnthropic`
- builder-based configuration
- env loading through `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL`, and optional
  `ANTHROPIC_BASE_URL`
- structured API errors
- provider-neutral `ToolDefinition` mapping to Anthropic `tools`
- native SSE parsing for Messages API streaming
- callback emission for chat invoke, tool-enabled invoke, and streaming paths

## Streaming

`ChatAnthropic::stream` sends Anthropic Messages API requests with streaming
enabled and parses SSE events into `ChatStreamChunk` values. Text deltas are
returned as `MessageContent::Text`; tool-use content block and partial JSON
deltas are preserved in chunk metadata and can be assembled with
`langchain_core::tools::ToolCallDeltaAccumulator`.

## Callbacks

Attach a `CallbackManager` through `ChatModelOptions::with_callback_manager` to
receive start/end/error events for chat calls and start/stream/end/error events
for streaming calls. Callback metadata includes the provider, model, stream
mode, and tool count without recording API keys.

## Tests

```bash
cargo test -p langchain-anthropic
```

Anthropic integration boundary for langchain-rs.
