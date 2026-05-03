# Summary

Describe the change and the user-facing behavior it affects.

## Changes

- 

## Related Issue

Closes #

## Design Notes

- Rust 2024 edition compatibility:
- Tokio async behavior:
- Public async trait impact:
- Provider/core boundary impact:

## Checklist

- [ ] I did not add `async-trait`.
- [ ] I did not use `#[async_trait]`.
- [ ] I did not hardcode API keys, tokens, secrets, or private endpoints.
- [ ] I avoided `unsafe`.
- [ ] I avoided `unwrap()` and `expect()` in normal error paths.
- [ ] Network integration tests are ignored or gated by environment variables.
- [ ] Core crate changes do not depend on provider crates.
- [ ] Public API changes include rustdoc or documentation updates.
- [ ] Examples or docs were updated when behavior changed.

## Validation

Paste the commands run and summarize the result:

```bash
cargo fmt --all
cargo check --workspace
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

## Migration Notes

Mention any LangChain Python API mapping, compatibility difference, or migration
report updated by this PR.
