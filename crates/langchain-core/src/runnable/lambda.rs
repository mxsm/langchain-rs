use std::{future::Future, marker::PhantomData};

use crate::Result;

use super::{Runnable, RunnableConfig};

/// Runnable backed by a Rust closure or function.
#[derive(Clone, Debug)]
pub struct RunnableLambda<Input, Output, F> {
    function: F,
    marker: PhantomData<fn(Input) -> Output>,
}

impl<Input, Output, F> RunnableLambda<Input, Output, F> {
    /// Create a runnable from a closure that accepts input and config.
    pub fn new(function: F) -> Self {
        Self {
            function,
            marker: PhantomData,
        }
    }

    /// Borrow the underlying function.
    pub fn function(&self) -> &F {
        &self.function
    }
}

impl<Input, Output, F, Fut> Runnable<Input, Output> for RunnableLambda<Input, Output, F>
where
    F: Fn(Input, RunnableConfig) -> Fut + Send + Sync,
    Fut: Future<Output = Result<Output>> + Send,
{
    async fn invoke(&self, input: Input, config: RunnableConfig) -> Result<Output>
    where
        Input: Send,
        Output: Send,
    {
        let callbacks = config.callbacks.clone();
        let run = callbacks.start_run(
            config.run_name.clone(),
            config.tags.clone(),
            config.metadata.clone(),
            None,
        )?;
        let result = (self.function)(input, config).await;
        match result {
            Ok(output) => {
                run.end(serde_json::json!({ "status": "ok" }))?;
                Ok(output)
            }
            Err(error) => {
                run.error(error.to_string())?;
                Err(error)
            }
        }
    }
}
