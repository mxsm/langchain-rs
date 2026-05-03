# langchain-core

Core Rust-native LangChain abstractions: errors, runnables, messages, prompts,
models, embeddings, documents, retrievers, vector stores, tools, callbacks, and
output parsers.

## Callbacks

`CallbackManager` fans lifecycle events out to synchronous handlers without
`async-trait`. `InMemoryCallbackHandler` is useful for tests, and
`TracingCallbackHandler` emits lifecycle events through `tracing`.
`RunnableConfig` can carry a callback manager for callback-capable components.
`CallbackRun::start_child_run` supports parent/child run trees for composite
operations.
Callbacks are wired into `RunnableLambda`, structured tool execution,
`SimpleToolCallingAgent`, `SimpleRetriever`, `InMemoryVectorStore` helper
methods, and `MockChatModel`.

## Tools

`StructuredTool` accepts JSON values directly. `TypedStructuredTool` derives a
JSON schema from a Rust input type implementing `schemars::JsonSchema`, parses
tool-call JSON with `serde`, and serializes typed output back to JSON.
`ToolCallDeltaAccumulator` assembles bundled OpenAI and Anthropic streamed
tool-call metadata into complete `ToolCall` values.

## Minimal Example

```rust
use langchain_core::prompts::PromptTemplate;

let prompt = PromptTemplate::new("Hello {name}")?;
let rendered = prompt.format([("name", "Rust")])?;
# Ok::<(), langchain_core::LangChainError>(())
```

## Feature Flags

No optional features are currently defined.

## Testing

Run from the workspace root:

```bash
cargo test -p langchain-core
```
