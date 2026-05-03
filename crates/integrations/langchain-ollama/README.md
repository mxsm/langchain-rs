# langchain-ollama

Ollama chat integration for langchain-rs.

## APIs

- `ChatOllama`
- builder-based configuration
- env loading through `OLLAMA_MODEL` and optional `OLLAMA_BASE_URL`
- native newline-delimited JSON parsing for `/api/chat` streaming
- callback emission for invoke and streaming paths

## Streaming

`ChatOllama::stream` sends `/api/chat` requests with `stream: true` and parses
Ollama's native JSON-line response into `ChatStreamChunk` values.

## Callbacks

Attach a `CallbackManager` through `ChatModelOptions::with_callback_manager` to
receive start/end/error events for normal calls and start/stream/end/error
events for streaming calls. Callback metadata includes provider, model, and
stream mode without recording request payloads.

## Tests

```bash
cargo test -p langchain-ollama
```

Ollama integration boundary for langchain-rs.
