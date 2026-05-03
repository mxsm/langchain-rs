mod config;
mod lambda;
mod map;
mod parallel;
mod sequence;

use std::{future::Future, pin::Pin};

pub use config::RunnableConfig;
pub use lambda::RunnableLambda;
pub use map::RunnableMap;
pub use parallel::{ParallelOutput, RunnableParallel};
pub use sequence::RunnableSequence;

use crate::Result;

/// Boxed future result used by object-safe adapters.
pub type BoxFutureResult<'a, T> = Pin<Box<dyn Future<Output = Result<T>> + 'a>>;

/// A composable unit of work.
#[allow(async_fn_in_trait)]
pub trait Runnable<Input, Output>: Send + Sync {
    /// Invoke the runnable once.
    async fn invoke(&self, input: Input, config: RunnableConfig) -> Result<Output>
    where
        Input: Send,
        Output: Send;

    /// Invoke the runnable for a batch of inputs.
    async fn batch(&self, inputs: Vec<Input>, config: RunnableConfig) -> Result<Vec<Output>>
    where
        Input: Send,
        Output: Send,
    {
        let mut outputs = Vec::with_capacity(inputs.len());
        for input in inputs {
            outputs.push(self.invoke(input, config.clone()).await?);
        }
        Ok(outputs)
    }
}

/// Object-safe runnable adapter for heterogenous storage.
pub trait DynRunnable<Input, Output>: Send + Sync {
    /// Invoke the runnable through a boxed future.
    fn invoke_boxed<'a>(
        &'a self,
        input: Input,
        config: RunnableConfig,
    ) -> BoxFutureResult<'a, Output>
    where
        Input: Send + 'a,
        Output: Send + 'a;
}

impl<Input, Output, R> DynRunnable<Input, Output> for R
where
    R: Runnable<Input, Output>,
{
    fn invoke_boxed<'a>(
        &'a self,
        input: Input,
        config: RunnableConfig,
    ) -> BoxFutureResult<'a, Output>
    where
        Input: Send + 'a,
        Output: Send + 'a,
    {
        Box::pin(self.invoke(input, config))
    }
}
