use crate::Result;

/// Text-in/text-out language model trait.
#[allow(async_fn_in_trait)]
pub trait Llm: Send + Sync {
    /// Invoke the model with a text prompt.
    async fn invoke(&self, prompt: String) -> Result<String>;
}
