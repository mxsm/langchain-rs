# Async Traits

This project implements async traits with Rust's standard language features:
native `async fn in trait`, `#[allow(async_fn_in_trait)]` on public async
traits, and boxed futures only at object-safe adapter boundaries.

The design follows the Rust blog post
[Announcing `async fn` and return-position `impl Trait` in traits](https://blog.rust-lang.org/2023/12/21/async-fn-rpit-in-traits/).

## Policy

- Do not add `async-trait`.
- Do not use `#[async_trait]`.
- Write public provider/core async traits with native `async fn`.
- Add `#[allow(async_fn_in_trait)]` to public async traits because Rust warns
  when hidden future auto-trait bounds cannot be customized downstream.
- Implement trait methods with `async fn`.
- Use generic static dispatch by default.
- Use object-safe adapters with boxed futures only for heterogeneous storage or
  dynamic dispatch.

## Public Trait Pattern

```rust
use crate::Result;

#[allow(async_fn_in_trait)]
pub trait ExampleProvider: Send + Sync {
    async fn invoke(&self, input: String) -> Result<String>;
}
```

This is the most direct native Rust spelling. The compiler lint is allowed
intentionally. The tradeoff is that callers cannot require the returned hidden
future to be `Send` through the trait signature.

## Implementation Pattern

```rust
use crate::Result;

pub struct EchoProvider;

impl ExampleProvider for EchoProvider {
    async fn invoke(&self, input: String) -> Result<String> {
        Ok(input)
    }
}
```

## Object-Safe Boundary

Native async traits are not object-safe. When dynamic dispatch is required,
define a separate adapter trait that returns a boxed future:

```rust
use std::{future::Future, pin::Pin};

use crate::Result;

pub type BoxFutureResult<'a, T> =
    Pin<Box<dyn Future<Output = Result<T>> + 'a>>;

pub trait DynExampleProvider: Send + Sync {
    fn invoke_boxed<'a>(&'a self, input: String) -> BoxFutureResult<'a, String>;
}

impl<T> DynExampleProvider for T
where
    T: ExampleProvider,
{
    fn invoke_boxed<'a>(&'a self, input: String) -> BoxFutureResult<'a, String> {
        Box::pin(self.invoke(input))
    }
}
```

The core crate already uses this split for `Runnable`/`DynRunnable` and
`Tool`/`DynTool`.

Native `async fn in trait` does not let the public trait promise a `Send`
future. For that reason, object-safe adapters in this project do not add `Send`
to the boxed future itself. The adapter traits remain `Send + Sync`, and
streaming values such as `ChatStream` still use `Send` streams.

## Current Trait Families

The current public async trait families follow this policy:

- `ChatModel`
- `Llm`
- `Embeddings`
- `Retriever`
- `VectorStore`
- `Runnable`
- `Tool`

Provider-specific inherent methods may use `async fn` because they are not trait
contract methods and do not hide a public trait future bound.
