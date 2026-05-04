# Changelog

All notable changes to `langchain-rs` are recorded here.

This project is an unofficial Rust implementation inspired by the LangChain
Python project. It follows semantic versioning for Rust crate releases.

## Unreleased

### Added

- Rust 2024 workspace using Cargo resolver 3.
- Native `async fn in trait` public APIs with `#[allow(async_fn_in_trait)]` and
  no `async-trait` dependency.
- `langchain-core` abstractions for messages, prompts, callbacks, runnables,
  chat models, LLMs, embeddings, output parsers, tools, retrievers, vector
  stores, simple agents, and streaming tool-call accumulation.
- `langchain-text-splitters` with character, recursive character, token, and
  document splitting utilities.
- Provider crates for OpenAI, Anthropic, Ollama, DeepSeek, Groq, Mistral AI,
  Qdrant, and xAI.
- Native streaming parsers for OpenAI SSE, Anthropic SSE, and Ollama JSON-line
  streams.
- Qdrant collection lifecycle, payload index, filter, newer Query API, advanced
  query composition, and callback support.
- GitHub issue templates, PR template, CI workflow, and package dry-run
  workflow.
- `langchain-standard-tests` contract helpers for chat models, streaming,
  embeddings, retrievers, and vector stores.

### Changed

- Public async trait design now follows Rust native async trait syntax instead
  of manual RPITIT method declarations.
- Migration docs now distinguish concept alignment from full Python package
  parity.

### Known Gaps

- Full LangChain Classic compatibility is not complete.
- LangGraph-style stateful orchestration is not implemented.
- Provider parity is strongest for OpenAI, Anthropic, Ollama, and Qdrant; other
  provider crates are currently thinner OpenAI-compatible wrappers.

## 0.1.0

Initial migration target. No crates have been published from this workspace yet.
