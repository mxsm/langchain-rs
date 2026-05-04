# CI

GitHub Actions runs the same default verification loop expected for local
development:

```bash
cargo fmt --all -- --check
cargo check --workspace
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

The CI workflow also verifies that `async-trait` is not present in the workspace
dependency graph and scans Rust/TOML source files for prohibited patterns:

- `async-trait`
- `#[async_trait]`
- `todo!(...)`
- `unimplemented!(...)`
- `unsafe`
- `.unwrap(...)`
- `.expect(...)`

Provider tests that require real network services must remain ignored or gated
by environment variables. The default CI workflow does not require provider API
keys or private endpoints.
