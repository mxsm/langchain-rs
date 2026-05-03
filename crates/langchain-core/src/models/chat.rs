use std::pin::Pin;

use futures_core::Stream;
use serde::{Deserialize, Serialize};

use crate::{
    LangChainError, Result,
    callbacks::CallbackManager,
    messages::{Message, MessageContent},
};

/// Provider-independent chat model options.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChatModelOptions {
    /// Provider model identifier override.
    pub model: Option<String>,
    /// Sampling temperature.
    pub temperature: Option<f32>,
    /// Maximum completion tokens.
    pub max_tokens: Option<u32>,
    /// Request timeout in milliseconds.
    pub timeout_ms: Option<u64>,
    /// Provider-specific metadata.
    pub metadata: serde_json::Map<String, serde_json::Value>,
    /// Callback manager used by callback-capable chat models.
    #[serde(skip, default)]
    pub callbacks: CallbackManager,
}

impl Default for ChatModelOptions {
    fn default() -> Self {
        Self {
            model: None,
            temperature: None,
            max_tokens: None,
            timeout_ms: None,
            metadata: serde_json::Map::new(),
            callbacks: CallbackManager::new(),
        }
    }
}

impl PartialEq for ChatModelOptions {
    fn eq(&self, other: &Self) -> bool {
        self.model == other.model
            && self.temperature == other.temperature
            && self.max_tokens == other.max_tokens
            && self.timeout_ms == other.timeout_ms
            && self.metadata == other.metadata
    }
}

impl ChatModelOptions {
    /// Add callbacks to these options.
    pub fn with_callback_manager(mut self, callbacks: CallbackManager) -> Self {
        self.callbacks = callbacks;
        self
    }
}

/// Chat model input.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChatInput {
    /// Ordered conversation messages.
    pub messages: Vec<Message>,
}

/// Chat model output.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChatOutput {
    /// Final model message.
    pub message: Message,
    /// Optional token usage.
    pub usage: Option<TokenUsage>,
    /// Provider model identifier used for the response.
    pub model_name: Option<String>,
    /// Provider finish reason.
    pub finish_reason: Option<String>,
}

/// Token usage metadata.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TokenUsage {
    /// Prompt token count.
    pub prompt_tokens: Option<u32>,
    /// Completion token count.
    pub completion_tokens: Option<u32>,
    /// Total token count.
    pub total_tokens: Option<u32>,
}

/// Stream of chat chunks.
pub type ChatStream<'a> = Pin<Box<dyn Stream<Item = Result<ChatStreamChunk>> + Send + 'a>>;

/// Chat streaming chunk.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChatStreamChunk {
    /// Delta content for this chunk.
    pub delta: Option<MessageContent>,
    /// Optional finish reason.
    pub finish_reason: Option<String>,
    /// Provider-specific metadata.
    pub metadata: serde_json::Map<String, serde_json::Value>,
}

/// Provider-independent chat model trait.
#[allow(async_fn_in_trait)]
pub trait ChatModel: Send + Sync {
    /// Invoke the model with explicit chat input and options.
    async fn invoke(&self, input: ChatInput, options: ChatModelOptions) -> Result<ChatOutput>;

    /// Invoke the model with messages and default options.
    async fn invoke_messages(&self, messages: Vec<Message>) -> Result<ChatOutput> {
        self.invoke(ChatInput { messages }, ChatModelOptions::default())
            .await
    }

    /// Invoke the model with a single human text message.
    async fn invoke_text(&self, text: String) -> Result<ChatOutput> {
        self.invoke_messages(vec![Message::human(text)]).await
    }

    /// Stream model output.
    async fn stream<'a>(
        &'a self,
        _input: ChatInput,
        _options: ChatModelOptions,
    ) -> Result<ChatStream<'a>> {
        Err(LangChainError::Model(
            "streaming is not supported by this model".to_string(),
        ))
    }
}
