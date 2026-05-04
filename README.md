# langchain-rs

[![CI](https://github.com/langchain-rs/langchain-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/langchain-rs/langchain-rs/actions/workflows/ci.yml)
[![Package](https://github.com/langchain-rs/langchain-rs/actions/workflows/package.yml/badge.svg)](https://github.com/langchain-rs/langchain-rs/actions/workflows/package.yml)

![langchain-rs](resources/langchain-rs.png)

Rust 2024 implementation of LangChain concepts, built with Tokio and standard
Rust async.

This is an unofficial Rust implementation inspired by the LangChain Python
project. It is not maintained by, endorsed by, or affiliated with the official
LangChain project.

## Status

This repository is a Rust-native migration of the core LangChain programming
model. It is not a line-by-line Python port. The implementation favors explicit
Rust APIs, typed data structures, Tokio async I/O, and provider-specific crates
kept outside `langchain-core`.

The workspace currently includes:

- `langchain-core`: errors, messages, prompts, output parsers, documents,
  runnables, callbacks, chat/LLM/embedding traits, retrievers, vector stores,
  tools, simple agents, mock models, and streaming tool-call accumulation.
- `langchain`: public re-export crate with a prelude.
- `langchain-classic`: compile-ready compatibility boundary for later classic
  APIs.
- `langchain-text-splitters`: character, recursive character, token, and
  document splitting utilities.
- `langchain-standard-tests`: reusable contract helpers for chat models,
  streaming, embeddings, retrievers, and vector stores.
- `langchain-model-profiles`: minimal model profile data types.
- Provider crates for OpenAI, Anthropic, Ollama, DeepSeek, Groq, Mistral AI,
  Qdrant, and xAI.

The implementation intentionally does not use the `async-trait` crate or
`#[async_trait]`. Public async traits use Rust's native `async fn in trait`
syntax with `#[allow(async_fn_in_trait)]`.

## Requirements

- Rust 1.85 or newer.
- Rust 2024 edition.
- Tokio for async runtime integration.

The workspace uses Cargo resolver 3 and keeps provider implementations outside
the core crate.

## Workspace Layout

```text
langchain-rs/
+-- Cargo.toml
+-- crates/
|   +-- langchain-core/
|   +-- langchain/
|   +-- langchain-classic/
|   +-- langchain-text-splitters/
|   +-- langchain-standard-tests/
|   +-- langchain-model-profiles/
|   +-- integrations/
|       +-- langchain-openai/
|       +-- langchain-anthropic/
|       +-- langchain-ollama/
|       +-- langchain-deepseek/
|       +-- langchain-groq/
|       +-- langchain-mistralai/
|       +-- langchain-qdrant/
|       +-- langchain-xai/
+-- examples/
+-- docs/
+-- migration/
```

Python source is not copied into this repository. The `migration/` directory
contains analysis reports, API mapping notes, phase reports, and post-phase
implementation records.

## Async Design

This workspace uses Rust's native async functions in traits. See the Rust blog
post
[Announcing `async fn` and return-position `impl Trait` in traits](https://blog.rust-lang.org/2023/12/21/async-fn-rpit-in-traits/).

The Rust compiler warns for `async fn` in public traits because downstream users
cannot add extra auto-trait bounds such as `Send` to the hidden future. This
project intentionally accepts that tradeoff to keep the public traits written in
native Rust async syntax, and marks those traits with `#[allow(async_fn_in_trait)]`.

```rust
use langchain_core::{Result, messages::Message};
use langchain_core::models::chat::{ChatInput, ChatModelOptions, ChatOutput};

#[allow(async_fn_in_trait)]
pub trait ChatModelLike: Send + Sync {
    async fn invoke(
        &self,
        input: ChatInput,
        options: ChatModelOptions,
    ) -> Result<ChatOutput>;

    async fn invoke_text(
        &self,
        text: String,
    ) -> Result<ChatOutput> {
        self.invoke(
            ChatInput {
                messages: vec![Message::human(text)],
            },
            ChatModelOptions::default(),
        )
        .await
    }
}
```

Dynamic dispatch is handled through explicit object-safe adapters such as
`DynRunnable` and `DynTool`, where boxed futures are used only at that boundary.
Because native `async fn in trait` does not expose a `Send` guarantee on the
hidden future, these boxed adapter futures do not add an extra `Send` bound.
Streaming payloads such as `ChatStream` remain `Send` streams.

## Quickstart

```rust
use langchain_core::prompts::PromptTemplate;

fn main() -> langchain_core::Result<()> {
    let prompt = PromptTemplate::new("Tell me about {topic}")?;
    let rendered = prompt.format([("topic", "Rust")])?;

    assert_eq!(rendered, "Tell me about Rust");
    Ok(())
}
```

Run it:

```bash
cargo run --example prompt_template
```

## Chat

Rust APIs avoid Python-style dynamic invocation. Use explicit methods for text
and message inputs:

```rust
use langchain_core::{
    Result,
    messages::Message,
    models::chat::{ChatInput, ChatModel, ChatModelOptions, ChatOutput},
};

struct EchoChatModel;

impl ChatModel for EchoChatModel {
    async fn invoke(
        &self,
        input: ChatInput,
        _options: ChatModelOptions,
    ) -> Result<ChatOutput> {
        let text = input
            .messages
            .last()
            .map(Message::content_text)
            .unwrap_or_default();

        Ok(ChatOutput {
            message: Message::ai(format!("echo: {text}")),
            usage: None,
            model_name: Some("echo-chat".to_string()),
            finish_reason: Some("stop".to_string()),
        })
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let model = EchoChatModel;
    let output = model.invoke_text("Hello".to_string()).await?;

    println!("{}", output.message.content_text());
    Ok(())
}
```

Run the workspace example:

```bash
cargo run --example quickstart_chat
```

## Prompts

`PromptTemplate` supports `{variable}` interpolation, escaped braces with `{{`
and `}}`, missing-variable validation, and extra-variable validation.

`ChatPromptTemplate` formats ordered chat message templates into typed
`Message` values.

```bash
cargo run --example prompt_template
cargo run --example chat_prompt_template
```

## Text Splitters

```rust
use langchain_text_splitters::{RecursiveCharacterTextSplitter, TextSplitter};

fn main() -> langchain_core::Result<()> {
    let splitter = RecursiveCharacterTextSplitter::builder()
        .chunk_size(16)
        .chunk_overlap(0)
        .build()?;

    let chunks = splitter.split_text("Rust async with Tokio")?;
    assert!(!chunks.is_empty());
    Ok(())
}
```

Available splitters include:

- `CharacterTextSplitter`
- `RecursiveCharacterTextSplitter`
- `TokenTextSplitter`
- document splitting with metadata propagation and optional start indexes

Run examples:

```bash
cargo run --example text_splitter
cargo run --example token_splitter
```

## Retrieval And Vector Stores

`langchain-core` includes `Document`, `Retriever`, `VectorStore`,
`InMemoryVectorStore`, `MockEmbeddings`, and `SimpleRetriever` for local tests
and examples.

```bash
cargo run --example in_memory_vector_store
cargo run --example simple_rag
```

## OpenAI

`langchain-openai` supports chat completions, embeddings, native SSE streaming,
provider-neutral tool schemas, structured error handling, reusable reqwest
clients, timeout configuration, and callback emission. Secrets are supplied
through explicit builder configuration or environment variables.

```rust
use langchain_core::{
    messages::Message,
    models::chat::ChatModel,
};
use langchain_openai::ChatOpenAI;

# async fn run() -> langchain_core::Result<()> {
let model = ChatOpenAI::builder()
    .api_key_from_env("OPENAI_API_KEY")
    .model("gpt-4o-mini")
    .build()?;

let output = model
    .invoke_messages(vec![Message::human("Hello")])
    .await?;

println!("{}", output.message.content_text());
# Ok(())
# }
```

Embeddings:

```rust
use langchain_core::models::embeddings::Embeddings;
use langchain_openai::OpenAIEmbeddings;

# async fn run() -> langchain_core::Result<()> {
let embeddings = OpenAIEmbeddings::builder()
    .api_key_from_env("OPENAI_API_KEY")
    .model("text-embedding-3-small")
    .build()?;

let vector = embeddings.embed_query("Rust async".to_string()).await?;
println!("{}", vector.len());
# Ok(())
# }
```

Real OpenAI tests are ignored by default:

```bash
OPENAI_API_KEY=... OPENAI_MODEL=... cargo test -p langchain-openai -- --ignored
```

## Anthropic

`langchain-anthropic` supports chat, native SSE streaming, provider-neutral tool
schema mapping, structured error handling, and callbacks.

```rust
use langchain_core::models::chat::ChatModel;
use langchain_anthropic::ChatAnthropic;

# async fn run() -> langchain_core::Result<()> {
let model = ChatAnthropic::builder()
    .api_key_from_env("ANTHROPIC_API_KEY")
    .model("claude-3-5-haiku-latest")
    .build()?;

let output = model.invoke_text("Hello".to_string()).await?;
println!("{}", output.message.content_text());
# Ok(())
# }
```

Real Anthropic tests are ignored by default and require `ANTHROPIC_API_KEY`.

## Ollama

`langchain-ollama` supports local chat calls, native JSON-line streaming, and
callbacks.

```rust
use langchain_core::models::chat::ChatModel;
use langchain_ollama::ChatOllama;

# async fn run() -> langchain_core::Result<()> {
let model = ChatOllama::builder()
    .base_url("http://localhost:11434")
    .model("llama3.2")
    .build()?;

let output = model.invoke_text("Hello".to_string()).await?;
println!("{}", output.message.content_text());
# Ok(())
# }
```

## OpenAI-Compatible Providers

DeepSeek, Groq, Mistral AI, and xAI are implemented as OpenAI-compatible chat
wrappers with provider-labeled callback metadata and explicit builder
configuration. Provider API keys are loaded only from explicit values or
environment variables.

## Streaming

`ChatModel::stream` returns a `ChatStream` of `ChatStreamChunk` values.
OpenAI and Anthropic use native SSE parsers. Ollama uses a native JSON-line
stream parser. Unsupported providers return a clear model error.

```bash
cargo run --example streaming
```

Streaming tool-call deltas can be accumulated into complete provider-neutral
tool calls:

```bash
cargo run --example streamed_tool_call_accumulator
```

## Tools And Agents

`langchain-core` includes:

- `Tool`
- `DynTool`
- `ToolDefinition`
- `StructuredTool`
- `TypedStructuredTool`
- `ToolCallRequest`
- `ToolResult`
- `SimpleToolCallingAgent`

Typed tools derive JSON schema from Rust input types with `schemars`, and the
same provider-neutral `ToolDefinition` can be mapped to OpenAI and Anthropic
tool request formats.

```bash
cargo run --example tool_calling
```

## Callbacks

Callbacks are available through `CallbackManager`, `CallbackRun`,
`InMemoryCallbackHandler`, and `TracingCallbackHandler`. Callback-capable paths
currently include runnable lambdas, tool execution, retriever/vector store
operations, OpenAI chat/streaming/embeddings, Anthropic chat/streaming, Ollama
chat/streaming, OpenAI-compatible provider wrappers, and Qdrant operations.

`CallbackRun::start_child_run` supports parent/child run trees. Qdrant
`ensure_collection` uses this for nested collection-exists and create-collection
operations.

```rust
use langchain_core::{
    callbacks::{CallbackManager, InMemoryCallbackHandler},
    messages::Message,
    models::chat::{ChatInput, ChatModel, ChatModelOptions},
};
use langchain_openai::ChatOpenAI;

# async fn run() -> langchain_core::Result<()> {
let handler = InMemoryCallbackHandler::new();
let callbacks = CallbackManager::new().with_handler(handler.clone());
let model = ChatOpenAI::builder()
    .api_key("redacted")
    .model("configured-model")
    .build()?;

let _output = model
    .invoke(
        ChatInput {
            messages: vec![Message::human("hello")],
        },
        ChatModelOptions::default().with_callback_manager(callbacks),
    )
    .await?;

let events = handler.events()?;
println!("{}", events.len());
# Ok(())
# }
```

## Qdrant

`langchain-qdrant` provides an HTTP vector store integration with:

- collection lifecycle management
- payload index creation and deletion
- metadata filter support
- document upsert through configured embeddings
- `/points/query` similarity search
- typed advanced query compositions
- raw and typed batch Query API calls
- provider operation callbacks

```rust
use langchain_qdrant::{
    QdrantAdvancedQuery, QdrantFusion, QdrantPrefetch, QdrantQuery, QdrantVectorStore,
};

# async fn run() -> langchain_core::Result<()> {
let store = QdrantVectorStore::builder()
    .base_url("http://localhost:6333")
    .collection_name("documents")
    .build()?;

let sparse = QdrantQuery::sparse_vector(vec![1, 5], vec![0.25, 0.5])?;
let query = QdrantAdvancedQuery::fusion(QdrantFusion::Rrf)
    .with_prefetch(QdrantPrefetch::vector(vec![0.1, 0.2]).using("dense"))
    .with_prefetch(QdrantPrefetch::new(sparse).using("sparse"))
    .with_limit(5);

let results = store.query_points(query).await?;
println!("{}", results.len());
# Ok(())
# }
```

Advanced Qdrant query support includes sparse vectors, fusion, recommendation,
sampling, formula expressions, MMR, typed search params, payload/vector
selectors, lookup-from, and raw escape hatches for newer Qdrant request shapes.

## Examples

Root examples:

- `chat_prompt_template`
- `embeddings`
- `in_memory_vector_store`
- `mock_models`
- `prompt_template`
- `quickstart_chat`
- `runnable_composition`
- `simple_rag`
- `streamed_tool_call_accumulator`
- `streaming`
- `text_splitter`
- `token_splitter`
- `tool_calling`

Run any example with:

```bash
cargo run --example <name>
```

## Validation

The expected local verification loop is:

```bash
cargo fmt --all
cargo check --workspace
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

Network integration tests are ignored or gated by environment variables. They
are not required for the default workspace test run.

Common provider test environment variables:

- `OPENAI_API_KEY`
- `OPENAI_MODEL`
- `ANTHROPIC_API_KEY`
- `OLLAMA_BASE_URL`
- `QDRANT_URL`
- `QDRANT_API_KEY`

Release and packaging checks are documented in `docs/release.md`. Notable
changes are recorded in `CHANGELOG.md`.

## Migration Notes

The migration is organized by phases in `migration/`:

- Phase 0 analyzed the local LangChain Python repository and mapped Python
  packages to Rust crates.
- Phase 1 created the Rust 2024 workspace and first compile-ready APIs.
- Later phases added messages, prompts, parsers, runnables, models, text
  splitters, vector stores, provider integrations, tools, agents, callbacks,
  streaming parsers, Qdrant collection/filter/query support, and provider
  callback parity.
- `migration/python_alignment_audit.md` records the current Python alignment
  status. The project is concept-aligned with key LangChain Python packages,
  but it is not full Python package parity.
- `docs/release.md` records the release checklist, package dry-run commands,
  provider test gating, and publish order.

## Current Limitations

- Full LangChain Classic compatibility is not implemented.
- LangGraph-style stateful orchestration is not implemented.
- Provider-specific tokenizer accounting is limited.
- Some provider crates are intentionally thin OpenAI-compatible wrappers.
- More parent/child callback propagation can still be added to higher-level
  agent and RAG workflows.

## Roadmap

- Broader provider parity and more real integration tests.
- More text splitters and tokenizer-backed splitters.
- Conversational memory primitives.
- More complete agent orchestration.
- Broader provider use of `langchain-standard-tests` contract helpers.
- Additional vector store integrations.

## License

MIT. See `LICENSE`.
