use crate::{
    LangChainError, Result,
    messages::{Message, MessageContent},
    models::{
        chat::{
            ChatInput, ChatModel, ChatModelOptions, ChatOutput, ChatStream, ChatStreamChunk,
            TokenUsage,
        },
        embeddings::Embeddings,
        llm::Llm,
    },
};

/// Deterministic mock chat behavior.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MockChatBehavior {
    /// Always return the configured text.
    Fixed(String),
    /// Echo the latest input message text with a prefix.
    Echo { prefix: String },
}

/// Provider-independent mock chat model for tests and examples.
#[derive(Clone, Debug)]
pub struct MockChatModel {
    behavior: MockChatBehavior,
    model_name: Option<String>,
    usage: Option<TokenUsage>,
    fail_with: Option<String>,
}

/// Provider-independent text LLM mock.
#[derive(Clone, Debug)]
pub struct MockLlm {
    response: String,
    fail_with: Option<String>,
}

/// Deterministic mock embeddings for tests and local examples.
#[derive(Clone, Debug)]
pub struct MockEmbeddings {
    dimension: usize,
    fail_with: Option<String>,
}

impl MockChatModel {
    /// Create a chat model that always returns a fixed AI message.
    pub fn new(response: impl Into<String>) -> Self {
        Self {
            behavior: MockChatBehavior::Fixed(response.into()),
            model_name: Some("mock-chat".to_string()),
            usage: None,
            fail_with: None,
        }
    }

    /// Create a chat model that echoes the latest input message text.
    pub fn echo() -> Self {
        Self {
            behavior: MockChatBehavior::Echo {
                prefix: "echo: ".to_string(),
            },
            model_name: Some("mock-chat-echo".to_string()),
            usage: None,
            fail_with: None,
        }
    }

    /// Set the prefix used by echo mode.
    pub fn with_echo_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.behavior = MockChatBehavior::Echo {
            prefix: prefix.into(),
        };
        self
    }

    /// Set the reported model name.
    pub fn with_model_name(mut self, model_name: impl Into<String>) -> Self {
        self.model_name = Some(model_name.into());
        self
    }

    /// Set token usage reported by this model.
    pub fn with_usage(mut self, usage: TokenUsage) -> Self {
        self.usage = Some(usage);
        self
    }

    /// Return a model that fails every invocation with a model error.
    pub fn failing(message: impl Into<String>) -> Self {
        Self {
            behavior: MockChatBehavior::Fixed(String::new()),
            model_name: Some("mock-chat-failing".to_string()),
            usage: None,
            fail_with: Some(message.into()),
        }
    }

    fn response_text(&self, input: &ChatInput) -> String {
        match &self.behavior {
            MockChatBehavior::Fixed(text) => text.clone(),
            MockChatBehavior::Echo { prefix } => {
                let input_text = input
                    .messages
                    .last()
                    .map(Message::content_text)
                    .unwrap_or_default();
                format!("{prefix}{input_text}")
            }
        }
    }
}

impl ChatModel for MockChatModel {
    async fn invoke(&self, input: ChatInput, options: ChatModelOptions) -> Result<ChatOutput> {
        let run = options.callbacks.start_run(
            self.model_name.clone(),
            Vec::new(),
            options.metadata.clone(),
            None,
        )?;
        if let Some(message) = &self.fail_with {
            let error = LangChainError::Model(message.clone());
            run.error(error.to_string())?;
            return Err(error);
        }

        let output = ChatOutput {
            message: Message::ai(self.response_text(&input)),
            usage: self.usage.clone(),
            model_name: self.model_name.clone(),
            finish_reason: Some("stop".to_string()),
        };
        run.end(serde_json::json!({ "finish_reason": output.finish_reason.clone() }))?;
        Ok(output)
    }

    async fn stream<'a>(
        &'a self,
        input: ChatInput,
        options: ChatModelOptions,
    ) -> Result<ChatStream<'a>> {
        let run = options.callbacks.start_run(
            self.model_name.clone(),
            Vec::new(),
            options.metadata.clone(),
            None,
        )?;
        if let Some(message) = &self.fail_with {
            let error = LangChainError::Model(message.clone());
            run.error(error.to_string())?;
            return Err(error);
        }

        let text = self.response_text(&input);
        let mut chunks = Vec::new();
        for part in text.split_whitespace() {
            run.stream(serde_json::json!({ "delta": part }))?;
            chunks.push(Ok(ChatStreamChunk {
                delta: Some(MessageContent::text(part)),
                finish_reason: None,
                metadata: serde_json::Map::new(),
            }));
        }
        run.end(serde_json::json!({ "finish_reason": "stop" }))?;
        chunks.push(Ok(ChatStreamChunk {
            delta: None,
            finish_reason: Some("stop".to_string()),
            metadata: serde_json::Map::new(),
        }));

        Ok(Box::pin(tokio_stream::iter(chunks)) as ChatStream<'a>)
    }
}

impl MockLlm {
    /// Create a text LLM that returns a fixed response.
    pub fn new(response: impl Into<String>) -> Self {
        Self {
            response: response.into(),
            fail_with: None,
        }
    }

    /// Return a text LLM that fails every invocation.
    pub fn failing(message: impl Into<String>) -> Self {
        Self {
            response: String::new(),
            fail_with: Some(message.into()),
        }
    }
}

impl Llm for MockLlm {
    async fn invoke(&self, prompt: String) -> Result<String> {
        if let Some(message) = &self.fail_with {
            return Err(LangChainError::Model(message.clone()));
        }

        if self.response.is_empty() {
            Ok(prompt)
        } else {
            Ok(self.response.clone())
        }
    }
}

impl Default for MockEmbeddings {
    fn default() -> Self {
        Self {
            dimension: 8,
            fail_with: None,
        }
    }
}

impl MockEmbeddings {
    /// Create mock embeddings with a fixed dimension.
    pub fn new(dimension: usize) -> Result<Self> {
        if dimension == 0 {
            return Err(LangChainError::Config(
                "embedding dimension must be greater than zero".to_string(),
            ));
        }
        Ok(Self {
            dimension,
            fail_with: None,
        })
    }

    /// Return mock embeddings that fail every invocation.
    pub fn failing(message: impl Into<String>) -> Self {
        Self {
            dimension: 8,
            fail_with: Some(message.into()),
        }
    }

    /// Return the embedding dimension.
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    fn embed_one(&self, text: &str) -> Vec<f32> {
        let mut vector = vec![0.0_f32; self.dimension];
        for (index, byte) in text.bytes().enumerate() {
            let slot = index % self.dimension;
            vector[slot] += f32::from(byte) / 255.0;
        }
        vector
    }
}

impl Embeddings for MockEmbeddings {
    async fn embed_query(&self, text: String) -> Result<Vec<f32>> {
        if let Some(message) = &self.fail_with {
            return Err(LangChainError::Model(message.clone()));
        }
        Ok(self.embed_one(&text))
    }

    async fn embed_documents(&self, documents: Vec<String>) -> Result<Vec<Vec<f32>>> {
        if let Some(message) = &self.fail_with {
            return Err(LangChainError::Model(message.clone()));
        }
        Ok(documents
            .iter()
            .map(|document| self.embed_one(document))
            .collect())
    }
}
