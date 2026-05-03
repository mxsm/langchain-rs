# langchain-rs Docs

User-facing documentation currently lives in the root `README.md`, crate
READMEs, examples, and migration reports.

## Guides

- Core concepts: `crates/langchain-core/README.md`
- Text splitters: `crates/langchain-text-splitters/README.md`
- OpenAI integration: `crates/integrations/langchain-openai/README.md`
- Migration history: `migration/`

## Validation

Run from the workspace root:

```bash
cargo fmt --all
cargo check --workspace
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```
