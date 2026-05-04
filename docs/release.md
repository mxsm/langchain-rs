# Release Checklist

This document records the local release readiness flow for `langchain-rs`.

## Scope

The workspace is an unofficial Rust implementation inspired by LangChain
Python. Release notes must avoid implying official LangChain ownership or
endorsement.

## Preflight

Run these commands before cutting a release:

```bash
cargo fmt --all
cargo fmt --all -- --check
cargo check --workspace
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

Confirm forbidden dependencies and source patterns are absent:

```bash
cargo tree --workspace -i async-trait
```

The command above should report that no `async-trait` package matches.

On Windows PowerShell, scan source files with:

```powershell
Get-ChildItem -Path . -Recurse -Include *.rs,*.toml |
  Where-Object { $_.FullName -notmatch '\\target\\' } |
  Select-String -Pattern 'async-trait|#\[async_trait\]|todo!\(|unimplemented!\(|unsafe|\.unwrap\(|\.expect\('
```

## Package Dry Run

Check packaged file contents for every crate before tagging:

```bash
cargo package -p langchain-core --list
cargo package -p langchain --list
cargo package -p langchain-text-splitters --list
cargo package -p langchain-classic --list
cargo package -p langchain-standard-tests --list
cargo package -p langchain-model-profiles --list
cargo package -p langchain-openai --list
cargo package -p langchain-anthropic --list
cargo package -p langchain-ollama --list
cargo package -p langchain-deepseek --list
cargo package -p langchain-groq --list
cargo package -p langchain-mistralai --list
cargo package -p langchain-qdrant --list
cargo package -p langchain-xai --list
cargo package -p langchain-rs --list
```

Before the first crates are published, full `cargo package` verification can be
run only for crates that do not depend on unpublished workspace crates:

```bash
cargo package -p langchain-core
cargo package -p langchain-model-profiles
```

Dependent crates should be fully packaged after their local workspace
dependencies have been published and are visible in the crates.io index. The
GitHub `Package` workflow therefore runs `cargo package --list` for every crate
and full `cargo package` verification for the independent crates above.

## Publish Order

If crates are published to crates.io, publish dependency crates before crates
that depend on them:

1. `langchain-core`
2. `langchain-text-splitters`
3. `langchain-model-profiles`
4. `langchain-standard-tests`
5. provider crates
6. `langchain-classic`
7. `langchain`
8. `langchain-rs`

Wait for crates.io index propagation between dependent publishes.

After each dependency tier is visible in the crates.io index, rerun full package
verification for the next tier before publishing it.

## Provider Tests

Network tests are skipped by default. Run them only with explicit environment
variables:

```bash
OPENAI_API_KEY=... cargo test -p langchain-openai -- --ignored
ANTHROPIC_API_KEY=... cargo test -p langchain-anthropic -- --ignored
OLLAMA_BASE_URL=http://localhost:11434 cargo test -p langchain-ollama -- --ignored
QDRANT_URL=http://localhost:6333 cargo test -p langchain-qdrant -- --ignored
```

Never commit API keys, tokens, endpoints containing credentials, or captured
provider responses that include secrets.

## Release Notes

Before tagging:

- Update `CHANGELOG.md`.
- Update `migration/final_migration_report.md` if the migration scope changed.
- Confirm README examples still match public APIs.
- Confirm `README.md` keeps the unofficial implementation statement.
- Confirm all public async traits still use native Rust async trait syntax and
  no `async-trait` dependency has been added.
