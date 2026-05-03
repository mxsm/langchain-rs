use langchain_core::{
    Result,
    models::chat::{ChatInput, ChatModel, ChatModelOptions, ChatOutput, ChatStream},
};
use langchain_openai::ChatOpenAI;

const DEFAULT_BASE_URL: &str = "https://api.mistral.ai/v1";

/// Mistral chat client backed by an OpenAI-compatible API surface.
#[derive(Clone)]
pub struct ChatMistralAI {
    inner: ChatOpenAI,
}

/// Builder for `ChatMistralAI`.
#[derive(Default)]
pub struct ChatMistralAIBuilder {
    api_key: Option<String>,
    base_url: Option<String>,
    model: Option<String>,
    temperature: Option<f32>,
    timeout_ms: Option<u64>,
}

impl ChatMistralAI {
    /// Create a builder.
    pub fn builder() -> ChatMistralAIBuilder {
        ChatMistralAIBuilder::default()
    }

    /// Build from `MISTRAL_API_KEY`, `MISTRAL_MODEL`, and optional
    /// `MISTRAL_BASE_URL`.
    pub fn from_env() -> Result<Self> {
        Self::builder()
            .api_key_from_env("MISTRAL_API_KEY")
            .model_from_env("MISTRAL_MODEL")
            .base_url_from_env("MISTRAL_BASE_URL")
            .build()
    }
}

impl ChatMistralAIBuilder {
    /// Set the API key.
    pub fn api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    /// Load the API key from an environment variable.
    pub fn api_key_from_env(mut self, name: impl AsRef<str>) -> Self {
        if let Ok(value) = std::env::var(name.as_ref()) {
            self.api_key = Some(value);
        }
        self
    }

    /// Set the base URL.
    pub fn base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }

    /// Load the base URL from an environment variable if present.
    pub fn base_url_from_env(mut self, name: impl AsRef<str>) -> Self {
        if let Ok(value) = std::env::var(name.as_ref()) {
            self.base_url = Some(value);
        }
        self
    }

    /// Set the model identifier.
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Load the model identifier from an environment variable.
    pub fn model_from_env(mut self, name: impl AsRef<str>) -> Self {
        if let Ok(value) = std::env::var(name.as_ref()) {
            self.model = Some(value);
        }
        self
    }

    /// Set sampling temperature.
    pub fn temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// Set timeout in milliseconds.
    pub fn timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = Some(timeout_ms);
        self
    }

    /// Build the client.
    pub fn build(self) -> Result<ChatMistralAI> {
        let mut builder = ChatOpenAI::builder()
            .provider_name("mistralai")
            .api_key(self.api_key.unwrap_or_default())
            .base_url(
                self.base_url
                    .unwrap_or_else(|| DEFAULT_BASE_URL.to_string()),
            )
            .model(self.model.unwrap_or_default());
        if let Some(temperature) = self.temperature {
            builder = builder.temperature(temperature);
        }
        if let Some(timeout_ms) = self.timeout_ms {
            builder = builder.timeout_ms(timeout_ms);
        }
        Ok(ChatMistralAI {
            inner: builder.build()?,
        })
    }
}

impl ChatModel for ChatMistralAI {
    async fn invoke(&self, input: ChatInput, options: ChatModelOptions) -> Result<ChatOutput> {
        self.inner.invoke(input, options).await
    }

    async fn stream<'a>(
        &'a self,
        input: ChatInput,
        options: ChatModelOptions,
    ) -> Result<ChatStream<'a>> {
        self.inner.stream(input, options).await
    }
}

#[cfg(test)]
mod tests {
    use super::ChatMistralAI;
    use langchain_core::{
        callbacks::{CallbackEventKind, CallbackManager, InMemoryCallbackHandler},
        messages::Message,
        models::chat::{ChatInput, ChatModel, ChatModelOptions},
    };
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::TcpListener,
    };

    #[test]
    fn builder_validates_required_config() {
        assert!(ChatMistralAI::builder().build().is_err());
    }

    #[tokio::test]
    async fn chat_mistralai_emits_provider_callbacks() -> langchain_core::Result<()> {
        let handler = InMemoryCallbackHandler::new();
        let base_url = spawn_mock_server(
            "200 OK",
            r#"{"model":"mistral-mock","choices":[{"message":{"content":"pong"},"finish_reason":"stop"}]}"#,
        )
        .await?;
        let model = ChatMistralAI::builder()
            .api_key("test-key")
            .base_url(base_url)
            .model("mistral-mock")
            .build()?;

        let output = model
            .invoke(
                ChatInput {
                    messages: vec![Message::human("ping")],
                },
                ChatModelOptions::default()
                    .with_callback_manager(CallbackManager::new().with_handler(handler.clone())),
            )
            .await?;
        let events = handler.events()?;

        assert_eq!(output.message.content_text(), "pong");
        assert_eq!(events[0].kind, CallbackEventKind::Start);
        assert_eq!(events[1].kind, CallbackEventKind::End);
        assert_eq!(events[0].run_name.as_deref(), Some("mistralai.chat"));
        assert_eq!(
            events[0]
                .metadata
                .get("provider")
                .and_then(|value| value.as_str()),
            Some("mistralai")
        );
        Ok(())
    }

    async fn spawn_mock_server(
        status: &'static str,
        body: &'static str,
    ) -> langchain_core::Result<String> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let address = listener.local_addr()?;
        tokio::spawn(async move {
            if let Ok((mut socket, _peer)) = listener.accept().await {
                let mut buffer = vec![0_u8; 4096];
                let _read_result = socket.read(&mut buffer).await;
                let response = format!(
                    "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _write_result = socket.write_all(response.as_bytes()).await;
            }
        });

        Ok(format!("http://{address}"))
    }
}
