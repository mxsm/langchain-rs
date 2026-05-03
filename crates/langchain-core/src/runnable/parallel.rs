use std::marker::PhantomData;

use crate::Result;

use super::{Runnable, RunnableConfig};

/// Output from a two-branch parallel runnable.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ParallelOutput<LeftOutput, RightOutput> {
    /// Output from the left branch.
    pub left: LeftOutput,
    /// Output from the right branch.
    pub right: RightOutput,
}

/// Parallel composition of two runnables that receive the same input.
#[derive(Clone, Debug)]
pub struct RunnableParallel<Input, LeftOutput, RightOutput, Left, Right> {
    left: Left,
    right: Right,
    marker: PhantomData<fn(Input) -> (LeftOutput, RightOutput)>,
}

impl<Input, LeftOutput, RightOutput, Left, Right>
    RunnableParallel<Input, LeftOutput, RightOutput, Left, Right>
{
    /// Create a parallel runnable with left and right branches.
    pub fn new(left: Left, right: Right) -> Self {
        Self {
            left,
            right,
            marker: PhantomData,
        }
    }

    /// Borrow the left runnable.
    pub fn left(&self) -> &Left {
        &self.left
    }

    /// Borrow the right runnable.
    pub fn right(&self) -> &Right {
        &self.right
    }
}

impl<Input, LeftOutput, RightOutput, Left, Right>
    Runnable<Input, ParallelOutput<LeftOutput, RightOutput>>
    for RunnableParallel<Input, LeftOutput, RightOutput, Left, Right>
where
    Input: Clone,
    LeftOutput: Send,
    RightOutput: Send,
    Left: Runnable<Input, LeftOutput>,
    Right: Runnable<Input, RightOutput>,
{
    async fn invoke(
        &self,
        input: Input,
        config: RunnableConfig,
    ) -> Result<ParallelOutput<LeftOutput, RightOutput>>
    where
        Input: Send,
    {
        let left_input = input.clone();
        let left_config = config.clone();
        let left_future = self.left.invoke(left_input, left_config);
        let right_future = self.right.invoke(input, config);
        let (left, right) = tokio::try_join!(left_future, right_future)?;

        Ok(ParallelOutput { left, right })
    }
}
