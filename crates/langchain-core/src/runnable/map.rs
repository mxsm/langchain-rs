use std::{collections::BTreeMap, marker::PhantomData};

use futures_util::future::join_all;

use crate::{LangChainError, Result};

use super::{Runnable, RunnableConfig};

/// Homogeneous named parallel runnable map.
#[derive(Clone, Debug)]
pub struct RunnableMap<Input, Output, Step> {
    steps: BTreeMap<String, Step>,
    marker: PhantomData<fn(Input) -> Output>,
}

impl<Input, Output, Step> Default for RunnableMap<Input, Output, Step> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Input, Output, Step> RunnableMap<Input, Output, Step> {
    /// Create an empty runnable map.
    pub fn new() -> Self {
        Self {
            steps: BTreeMap::new(),
            marker: PhantomData,
        }
    }

    /// Create a runnable map from named steps.
    pub fn from_steps<I, K>(steps: I) -> Self
    where
        I: IntoIterator<Item = (K, Step)>,
        K: Into<String>,
    {
        Self {
            steps: steps
                .into_iter()
                .map(|(name, step)| (name.into(), step))
                .collect(),
            marker: PhantomData,
        }
    }

    /// Insert a named step.
    pub fn insert(&mut self, name: impl Into<String>, step: Step) -> Option<Step> {
        self.steps.insert(name.into(), step)
    }

    /// Return the number of steps.
    pub fn len(&self) -> usize {
        self.steps.len()
    }

    /// Return true if there are no steps.
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// Borrow all named steps.
    pub fn steps(&self) -> &BTreeMap<String, Step> {
        &self.steps
    }
}

impl<Input, Output, Step> Runnable<Input, BTreeMap<String, Output>>
    for RunnableMap<Input, Output, Step>
where
    Input: Clone,
    Output: Send,
    Step: Runnable<Input, Output>,
{
    async fn invoke(&self, input: Input, config: RunnableConfig) -> Result<BTreeMap<String, Output>>
    where
        Input: Send,
    {
        let futures = self.steps.iter().map(|(name, step)| {
            let name = name.clone();
            let input = input.clone();
            let config = config.clone();

            async move {
                let output = step.invoke(input, config).await?;
                Ok::<(String, Output), LangChainError>((name, output))
            }
        });

        let mut outputs = BTreeMap::new();
        for result in join_all(futures).await {
            let (name, output) = result?;
            outputs.insert(name, output);
        }
        Ok(outputs)
    }
}
