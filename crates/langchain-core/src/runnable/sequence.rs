use std::marker::PhantomData;

use crate::Result;

use super::{Runnable, RunnableConfig};

/// Sequential composition of two runnables.
#[derive(Clone, Debug)]
pub struct RunnableSequence<Input, Middle, Output, First, Second> {
    first: First,
    second: Second,
    marker: PhantomData<fn(Input) -> (Middle, Output)>,
}

impl<Input, Middle, Output, First, Second> RunnableSequence<Input, Middle, Output, First, Second> {
    /// Create a sequence that invokes `first`, then passes its output into `second`.
    pub fn new(first: First, second: Second) -> Self {
        Self {
            first,
            second,
            marker: PhantomData,
        }
    }

    /// Borrow the first runnable.
    pub fn first(&self) -> &First {
        &self.first
    }

    /// Borrow the second runnable.
    pub fn second(&self) -> &Second {
        &self.second
    }
}

impl<Input, Middle, Output, First, Second> Runnable<Input, Output>
    for RunnableSequence<Input, Middle, Output, First, Second>
where
    First: Runnable<Input, Middle>,
    Second: Runnable<Middle, Output>,
    Middle: Send,
{
    async fn invoke(&self, input: Input, config: RunnableConfig) -> Result<Output>
    where
        Input: Send,
        Output: Send,
    {
        let middle = self.first.invoke(input, config.clone()).await?;
        self.second.invoke(middle, config).await
    }
}
