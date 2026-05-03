use std::{pin::Pin, time::Duration};

use futures_core::Stream;
use futures_util::StreamExt;
use langchain_core::{
    LangChainError, Result,
    callbacks::{CallbackManager, CallbackRun},
    messages::{AiMessage, Message, MessageContent, MessagePart, ToolCall},
    models::{
        chat::{
            ChatInput, ChatModel, ChatModelOptions, ChatOutput, ChatStream, ChatStreamChunk,
            TokenUsage,
        },
        embeddings::Embeddings,
    },
    tools::ToolDefinition,
};
use serde::{Deserialize, Serialize};

const DEFAULT_OPENAI_BASE_URL: &str = "https://api.openai.com/v1";

type OpenAiByteStream =
    Pin<Box<dyn Stream<Item = std::result::Result<bytes::Bytes, reqwest::Error>> + Send>>;

/// OpenAI chat model client.
#[derive(Clone)]
pub struct ChatOpenAI {
    client: reqwest::Client,
    config: OpenAiConfig,
}

/// OpenAI embeddings client.
#[derive(Clone)]
pub struct OpenAIEmbeddings {
    client: reqwest::Client,
    config: OpenAiConfig,
}

#[derive(Clone)]
struct OpenAiConfig {
    provider_name: String,
    api_key: String,
    base_url: String,
    model: String,
    temperature: Option<f32>,
    timeout_ms: Option<u64>,
}

/// Builder for `ChatOpenAI`.
#[derive(Default)]
pub struct ChatOpenAIBuilder {
    provider_name: Option<String>,
    api_key: Option<String>,
    base_url: Option<String>,
    model: Option<String>,
    temperature: Option<f32>,
    timeout_ms: Option<u64>,
    client: Option<reqwest::Client>,
}

/// Builder for `OpenAIEmbeddings`.
#[derive(Default)]
pub struct OpenAIEmbeddingsBuilder {
    provider_name: Option<String>,
    api_key: Option<String>,
    base_url: Option<String>,
    model: Option<String>,
    timeout_ms: Option<u64>,
    client: Option<reqwest::Client>,
}

impl ChatOpenAI {
    /// Create a chat model builder.
    pub fn builder() -> ChatOpenAIBuilder {
        ChatOpenAIBuilder::default()
    }

    /// Build from `OPENAI_API_KEY`, `OPENAI_MODEL`, and optional `OPENAI_BASE_URL`.
    pub fn from_env() -> Result<Self> {
        Self::builder()
            .api_key_from_env("OPENAI_API_KEY")
            .model_from_env("OPENAI_MODEL")
            .base_url_from_env("OPENAI_BASE_URL")
            .build()
    }

    /// Invoke the model with messages and provider-neutral tool definitions.
    pub async fn invoke_messages_with_tools(
        &self,
        messages: Vec<Message>,
        tools: Vec<ToolDefinition>,
    ) -> Result<ChatOutput> {
        self.invoke_with_tools(ChatInput { messages }, ChatModelOptions::default(), tools)
            .await
    }

    /// Invoke the model with explicit input, options, and provider-neutral tools.
    pub async fn invoke_with_tools(
        &self,
        input: ChatInput,
        options: ChatModelOptions,
        tools: Vec<ToolDefinition>,
    ) -> Result<ChatOutput> {
        let run = openai_chat_callback_run(&self.config, &options, false, tools.len())?;
        let result = async {
            let request = self.chat_request_with_tools(input, options, false, tools)?;
            let timeout_ms = request.timeout_ms;
            let response = post_json(
                &self.client,
                &self.config,
                "chat/completions",
                &request.body,
                timeout_ms,
            )
            .await?;
            let response = response.json::<OpenAiChatResponse>().await?;
            chat_output_from_response(response)
        }
        .await;
        finish_chat_callback_run(&run, &result)?;
        result
    }
}

impl OpenAIEmbeddings {
    /// Create an embeddings builder.
    pub fn builder() -> OpenAIEmbeddingsBuilder {
        OpenAIEmbeddingsBuilder::default()
    }

    /// Build from `OPENAI_API_KEY`, `OPENAI_EMBEDDINGS_MODEL`, and optional `OPENAI_BASE_URL`.
    pub fn from_env() -> Result<Self> {
        Self::builder()
            .api_key_from_env("OPENAI_API_KEY")
            .model_from_env("OPENAI_EMBEDDINGS_MODEL")
            .base_url_from_env("OPENAI_BASE_URL")
            .build()
    }

    /// Embed a query and emit callback lifecycle events.
    pub async fn embed_query_with_callbacks(
        &self,
        text: String,
        callbacks: CallbackManager,
    ) -> Result<Vec<f32>> {
        let run = openai_embeddings_callback_run(&self.config, &callbacks, "query", 1)?;
        let result: Result<Vec<f32>> = async {
            let mut embeddings = self.embed_documents_request(vec![text]).await?;
            embeddings.pop().ok_or_else(|| {
                LangChainError::Model("OpenAI embeddings response was empty".to_string())
            })
        }
        .await;
        finish_embeddings_callback_run(&run, &result, |embedding| {
            serde_json::json!({
                "output_count": 1,
                "dimension": embedding.len(),
            })
        })?;
        result
    }

    /// Embed documents and emit callback lifecycle events.
    pub async fn embed_documents_with_callbacks(
        &self,
        documents: Vec<String>,
        callbacks: CallbackManager,
    ) -> Result<Vec<Vec<f32>>> {
        let input_count = documents.len();
        let run =
            openai_embeddings_callback_run(&self.config, &callbacks, "documents", input_count)?;
        let result = self.embed_documents_request(documents).await;
        finish_embeddings_callback_run(&run, &result, |embeddings| {
            serde_json::json!({
                "output_count": embeddings.len(),
                "dimension": embeddings.first().map(Vec::len),
            })
        })?;
        result
    }
}

impl ChatOpenAIBuilder {
    /// Set the provider label used in callback metadata.
    ///
    /// OpenAI-compatible wrapper crates use this to expose their own provider
    /// names while reusing the OpenAI-compatible transport.
    pub fn provider_name(mut self, provider_name: impl Into<String>) -> Self {
        self.provider_name = Some(provider_name.into());
        self
    }

    /// Set the API key explicitly.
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

    /// Set the OpenAI-compatible base URL.
    pub fn base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }

    /// Load the base URL from an environment variable when it is present.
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

    /// Set request timeout in milliseconds.
    pub fn timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = Some(timeout_ms);
        self
    }

    /// Use an existing reqwest client.
    pub fn client(mut self, client: reqwest::Client) -> Self {
        self.client = Some(client);
        self
    }

    /// Build the chat model.
    pub fn build(self) -> Result<ChatOpenAI> {
        Ok(ChatOpenAI {
            client: self.client.unwrap_or_default(),
            config: OpenAiConfig {
                provider_name: self.provider_name.unwrap_or_else(|| "openai".to_string()),
                api_key: required_secret(self.api_key, "OpenAI API key")?,
                base_url: self
                    .base_url
                    .unwrap_or_else(|| DEFAULT_OPENAI_BASE_URL.to_string()),
                model: required_value(self.model, "OpenAI model")?,
                temperature: self.temperature,
                timeout_ms: self.timeout_ms,
            },
        })
    }
}

impl OpenAIEmbeddingsBuilder {
    /// Set the provider label used in callback metadata.
    pub fn provider_name(mut self, provider_name: impl Into<String>) -> Self {
        self.provider_name = Some(provider_name.into());
        self
    }

    /// Set the API key explicitly.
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

    /// Set the OpenAI-compatible base URL.
    pub fn base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }

    /// Load the base URL from an environment variable when it is present.
    pub fn base_url_from_env(mut self, name: impl AsRef<str>) -> Self {
        if let Ok(value) = std::env::var(name.as_ref()) {
            self.base_url = Some(value);
        }
        self
    }

    /// Set the embeddings model identifier.
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Load the embeddings model identifier from an environment variable.
    pub fn model_from_env(mut self, name: impl AsRef<str>) -> Self {
        if let Ok(value) = std::env::var(name.as_ref()) {
            self.model = Some(value);
        }
        self
    }

    /// Set request timeout in milliseconds.
    pub fn timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = Some(timeout_ms);
        self
    }

    /// Use an existing reqwest client.
    pub fn client(mut self, client: reqwest::Client) -> Self {
        self.client = Some(client);
        self
    }

    /// Build the embeddings model.
    pub fn build(self) -> Result<OpenAIEmbeddings> {
        Ok(OpenAIEmbeddings {
            client: self.client.unwrap_or_default(),
            config: OpenAiConfig {
                provider_name: self.provider_name.unwrap_or_else(|| "openai".to_string()),
                api_key: required_secret(self.api_key, "OpenAI API key")?,
                base_url: self
                    .base_url
                    .unwrap_or_else(|| DEFAULT_OPENAI_BASE_URL.to_string()),
                model: required_value(self.model, "OpenAI embeddings model")?,
                temperature: None,
                timeout_ms: self.timeout_ms,
            },
        })
    }
}

impl ChatModel for ChatOpenAI {
    async fn invoke(&self, input: ChatInput, options: ChatModelOptions) -> Result<ChatOutput> {
        let run = openai_chat_callback_run(&self.config, &options, false, 0)?;
        let result: Result<ChatOutput> = async {
            let request = self.chat_request(input, options, false)?;
            let timeout_ms = request.timeout_ms;
            let response = post_json(
                &self.client,
                &self.config,
                "chat/completions",
                &request.body,
                timeout_ms,
            )
            .await?;
            let response = response.json::<OpenAiChatResponse>().await?;
            chat_output_from_response(response)
        }
        .await;
        finish_chat_callback_run(&run, &result)?;
        result
    }

    async fn stream<'a>(
        &'a self,
        input: ChatInput,
        options: ChatModelOptions,
    ) -> Result<ChatStream<'a>> {
        let run = openai_chat_callback_run(&self.config, &options, true, 0)?;
        let result: Result<ChatStream<'a>> = async {
            let request = self.chat_request(input, options, true)?;
            let timeout_ms = request.timeout_ms;
            let response = post_json(
                &self.client,
                &self.config,
                "chat/completions",
                &request.body,
                timeout_ms,
            )
            .await?;
            Ok(wrap_chat_stream_with_callbacks(
                openai_sse_chat_stream(response),
                run.clone(),
            ))
        }
        .await;
        if let Err(error) = &result {
            run.error(error.to_string())?;
        }
        result
    }
}

impl Embeddings for OpenAIEmbeddings {
    async fn embed_query(&self, text: String) -> Result<Vec<f32>> {
        self.embed_query_with_callbacks(text, CallbackManager::new())
            .await
    }

    async fn embed_documents(&self, documents: Vec<String>) -> Result<Vec<Vec<f32>>> {
        self.embed_documents_with_callbacks(documents, CallbackManager::new())
            .await
    }
}

impl OpenAIEmbeddings {
    async fn embed_documents_request(&self, documents: Vec<String>) -> Result<Vec<Vec<f32>>> {
        let request = OpenAiEmbeddingsRequest {
            model: self.config.model.clone(),
            input: documents,
        };
        let response = post_json(
            &self.client,
            &self.config,
            "embeddings",
            &request,
            self.config.timeout_ms,
        )
        .await?;
        let mut response = response.json::<OpenAiEmbeddingsResponse>().await?;
        response.data.sort_by_key(|item| item.index);
        Ok(response
            .data
            .into_iter()
            .map(|item| item.embedding)
            .collect())
    }
}

impl ChatOpenAI {
    fn chat_request(
        &self,
        input: ChatInput,
        options: ChatModelOptions,
        stream: bool,
    ) -> Result<PreparedChatRequest> {
        self.chat_request_with_tools(input, options, stream, Vec::new())
    }

    fn chat_request_with_tools(
        &self,
        input: ChatInput,
        options: ChatModelOptions,
        stream: bool,
        tools: Vec<ToolDefinition>,
    ) -> Result<PreparedChatRequest> {
        let messages = input
            .messages
            .iter()
            .map(message_to_openai)
            .collect::<Result<Vec<_>>>()?;
        let body = OpenAiChatRequest {
            model: options.model.unwrap_or_else(|| self.config.model.clone()),
            messages,
            temperature: options.temperature.or(self.config.temperature),
            max_tokens: options.max_tokens,
            stream: if stream { Some(true) } else { None },
            tools: if tools.is_empty() {
                None
            } else {
                Some(tools.into_iter().map(OpenAiToolDefinition::from).collect())
            },
        };

        Ok(PreparedChatRequest {
            body,
            timeout_ms: options.timeout_ms.or(self.config.timeout_ms),
        })
    }
}

struct PreparedChatRequest {
    body: OpenAiChatRequest,
    timeout_ms: Option<u64>,
}

#[derive(Serialize)]
struct OpenAiChatRequest {
    model: String,
    messages: Vec<OpenAiChatRequestMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<OpenAiToolDefinition>>,
}

#[derive(Serialize)]
struct OpenAiChatRequestMessage {
    role: &'static str,
    content: serde_json::Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<OpenAiToolCallRequest>>,
}

#[derive(Serialize)]
struct OpenAiToolCallRequest {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    function: OpenAiFunctionCallRequest,
}

#[derive(Serialize)]
struct OpenAiFunctionCallRequest {
    name: String,
    arguments: String,
}

#[derive(Serialize)]
struct OpenAiToolDefinition {
    #[serde(rename = "type")]
    kind: &'static str,
    function: OpenAiToolFunctionDefinition,
}

#[derive(Serialize)]
struct OpenAiToolFunctionDefinition {
    name: String,
    description: String,
    parameters: serde_json::Value,
}

impl From<ToolDefinition> for OpenAiToolDefinition {
    fn from(value: ToolDefinition) -> Self {
        Self {
            kind: "function",
            function: OpenAiToolFunctionDefinition {
                name: value.name,
                description: value.description,
                parameters: value.schema,
            },
        }
    }
}

#[derive(Serialize)]
struct OpenAiEmbeddingsRequest {
    model: String,
    input: Vec<String>,
}

#[derive(Deserialize)]
struct OpenAiChatResponse {
    model: Option<String>,
    choices: Vec<OpenAiChoice>,
    usage: Option<OpenAiUsage>,
}

#[derive(Deserialize)]
struct OpenAiChoice {
    message: OpenAiResponseMessage,
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct OpenAiResponseMessage {
    content: Option<String>,
    tool_calls: Option<Vec<OpenAiToolCallResponse>>,
}

#[derive(Deserialize)]
struct OpenAiToolCallResponse {
    id: String,
    function: OpenAiFunctionCallResponse,
}

#[derive(Deserialize)]
struct OpenAiFunctionCallResponse {
    name: String,
    arguments: String,
}

#[derive(Deserialize)]
struct OpenAiUsage {
    prompt_tokens: Option<u32>,
    completion_tokens: Option<u32>,
    total_tokens: Option<u32>,
}

#[derive(Deserialize)]
struct OpenAiStreamResponse {
    choices: Vec<OpenAiStreamChoice>,
}

#[derive(Deserialize)]
struct OpenAiStreamChoice {
    delta: Option<OpenAiStreamDelta>,
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct OpenAiStreamDelta {
    content: Option<String>,
}

#[derive(Deserialize)]
struct OpenAiEmbeddingsResponse {
    data: Vec<OpenAiEmbeddingData>,
}

#[derive(Deserialize)]
struct OpenAiEmbeddingData {
    index: usize,
    embedding: Vec<f32>,
}

#[derive(Deserialize)]
struct OpenAiErrorResponse {
    error: OpenAiError,
}

#[derive(Deserialize)]
struct OpenAiError {
    message: String,
}

fn required_secret(value: Option<String>, label: &str) -> Result<String> {
    let Some(value) = value else {
        return Err(LangChainError::Config(format!("{label} is required")));
    };
    if value.trim().is_empty() {
        return Err(LangChainError::Config(format!("{label} is required")));
    }
    Ok(value)
}

fn required_value(value: Option<String>, label: &str) -> Result<String> {
    let Some(value) = value else {
        return Err(LangChainError::Config(format!("{label} is required")));
    };
    let value = value.trim();
    if value.is_empty() {
        return Err(LangChainError::Config(format!("{label} is required")));
    }
    Ok(value.to_string())
}

async fn post_json<T>(
    client: &reqwest::Client,
    config: &OpenAiConfig,
    path: &str,
    body: &T,
    timeout_ms: Option<u64>,
) -> Result<reqwest::Response>
where
    T: Serialize + ?Sized,
{
    let url = format!("{}/{}", config.base_url.trim_end_matches('/'), path);
    let mut request = client.post(url).bearer_auth(&config.api_key).json(body);
    if let Some(timeout_ms) = timeout_ms {
        request = request.timeout(Duration::from_millis(timeout_ms));
    }

    let response = request.send().await?;
    if response.status().is_success() {
        Ok(response)
    } else {
        Err(openai_api_error(response).await)
    }
}

async fn openai_api_error(response: reqwest::Response) -> LangChainError {
    let status = response.status();
    match response.text().await {
        Ok(body) => match serde_json::from_str::<OpenAiErrorResponse>(&body) {
            Ok(error) => LangChainError::Model(format!(
                "OpenAI API error {status}: {}",
                error.error.message
            )),
            Err(_) => LangChainError::Model(format!("OpenAI API error {status}: {body}")),
        },
        Err(error) => LangChainError::Http(error),
    }
}

fn message_to_openai(message: &Message) -> Result<OpenAiChatRequestMessage> {
    match message {
        Message::Human(message) => Ok(OpenAiChatRequestMessage {
            role: "user",
            content: content_to_openai(&message.content),
            name: message.name.clone(),
            tool_call_id: None,
            tool_calls: None,
        }),
        Message::Ai(message) => Ok(OpenAiChatRequestMessage {
            role: "assistant",
            content: content_to_openai(&message.content),
            name: None,
            tool_call_id: None,
            tool_calls: if message.tool_calls.is_empty() {
                None
            } else {
                Some(
                    message
                        .tool_calls
                        .iter()
                        .map(tool_call_to_openai)
                        .collect::<Result<Vec<_>>>()?,
                )
            },
        }),
        Message::System(message) => Ok(OpenAiChatRequestMessage {
            role: "system",
            content: content_to_openai(&message.content),
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }),
        Message::Tool(message) => Ok(OpenAiChatRequestMessage {
            role: "tool",
            content: content_to_openai(&message.content),
            name: None,
            tool_call_id: Some(message.tool_call_id.clone()),
            tool_calls: None,
        }),
    }
}

fn content_to_openai(content: &MessageContent) -> serde_json::Value {
    match content {
        MessageContent::Text(text) => serde_json::Value::String(text.clone()),
        MessageContent::Parts(parts) => serde_json::Value::Array(
            parts
                .iter()
                .map(|part| match part {
                    MessagePart::Text { text } => {
                        serde_json::json!({ "type": "text", "text": text })
                    }
                    MessagePart::ImageUrl { url } => {
                        serde_json::json!({ "type": "image_url", "image_url": { "url": url } })
                    }
                    MessagePart::Json { value } => {
                        serde_json::json!({ "type": "text", "text": value.to_string() })
                    }
                })
                .collect(),
        ),
    }
}

fn tool_call_to_openai(tool_call: &ToolCall) -> Result<OpenAiToolCallRequest> {
    Ok(OpenAiToolCallRequest {
        id: tool_call.id.clone(),
        kind: "function",
        function: OpenAiFunctionCallRequest {
            name: tool_call.name.clone(),
            arguments: serde_json::to_string(&tool_call.arguments)?,
        },
    })
}

fn chat_output_from_response(response: OpenAiChatResponse) -> Result<ChatOutput> {
    let Some(choice) = response.choices.into_iter().next() else {
        return Err(LangChainError::Model(
            "OpenAI chat response did not include choices".to_string(),
        ));
    };

    let mut ai_message = AiMessage::new(choice.message.content.unwrap_or_default());
    for tool_call in choice.message.tool_calls.unwrap_or_default() {
        ai_message.tool_calls.push(ToolCall::new(
            tool_call.id,
            tool_call.function.name,
            parse_tool_arguments(&tool_call.function.arguments),
        ));
    }

    Ok(ChatOutput {
        message: Message::Ai(ai_message),
        usage: response.usage.map(|usage| TokenUsage {
            prompt_tokens: usage.prompt_tokens,
            completion_tokens: usage.completion_tokens,
            total_tokens: usage.total_tokens,
        }),
        model_name: response.model,
        finish_reason: choice.finish_reason,
    })
}

fn parse_tool_arguments(arguments: &str) -> serde_json::Value {
    if arguments.trim().is_empty() {
        return serde_json::Value::Object(serde_json::Map::new());
    }

    match serde_json::from_str(arguments) {
        Ok(value) => value,
        Err(_) => serde_json::Value::String(arguments.to_string()),
    }
}

fn openai_chat_callback_run(
    config: &OpenAiConfig,
    options: &ChatModelOptions,
    stream: bool,
    tools_count: usize,
) -> Result<CallbackRun> {
    let mut metadata = options.metadata.clone();
    metadata.insert(
        "provider".to_string(),
        serde_json::json!(config.provider_name),
    );
    metadata.insert(
        "model".to_string(),
        serde_json::json!(options.model.as_deref().unwrap_or(&config.model)),
    );
    metadata.insert("stream".to_string(), serde_json::json!(stream));
    metadata.insert("tools_count".to_string(), serde_json::json!(tools_count));
    options.callbacks.start_run(
        Some(format!("{}.chat", config.provider_name)),
        Vec::new(),
        metadata,
        None,
    )
}

fn openai_embeddings_callback_run(
    config: &OpenAiConfig,
    callbacks: &CallbackManager,
    operation: &'static str,
    input_count: usize,
) -> Result<CallbackRun> {
    let mut metadata = serde_json::Map::new();
    metadata.insert(
        "provider".to_string(),
        serde_json::json!(config.provider_name),
    );
    metadata.insert("model".to_string(), serde_json::json!(config.model));
    metadata.insert("operation".to_string(), serde_json::json!(operation));
    metadata.insert("input_count".to_string(), serde_json::json!(input_count));
    callbacks.start_run(
        Some(format!("{}.embeddings", config.provider_name)),
        Vec::new(),
        metadata,
        None,
    )
}

fn finish_embeddings_callback_run<T>(
    run: &CallbackRun,
    result: &Result<T>,
    payload: impl FnOnce(&T) -> serde_json::Value,
) -> Result<()> {
    match result {
        Ok(output) => run.end(payload(output)),
        Err(error) => run.error(error.to_string()),
    }
}

fn finish_chat_callback_run(run: &CallbackRun, result: &Result<ChatOutput>) -> Result<()> {
    match result {
        Ok(output) => run.end(serde_json::json!({
            "model": output.model_name.clone(),
            "finish_reason": output.finish_reason.clone(),
        })),
        Err(error) => run.error(error.to_string()),
    }
}

fn wrap_chat_stream_with_callbacks<'a>(stream: ChatStream<'a>, run: CallbackRun) -> ChatStream<'a> {
    Box::pin(stream.map(move |item| {
        let callback_result = match &item {
            Ok(chunk) => if chunk.delta.is_some() || !chunk.metadata.is_empty() {
                run.stream(serde_json::json!({
                    "has_delta": chunk.delta.is_some(),
                    "metadata_keys": chunk.metadata.keys().cloned().collect::<Vec<_>>(),
                }))
            } else {
                Ok(())
            }
            .and_then(|()| {
                if let Some(finish_reason) = &chunk.finish_reason {
                    run.end(serde_json::json!({ "finish_reason": finish_reason }))
                } else {
                    Ok(())
                }
            }),
            Err(error) => run.error(error.to_string()),
        };

        match callback_result {
            Ok(()) => item,
            Err(error) => Err(error),
        }
    }))
}

struct OpenAiSseState {
    bytes: OpenAiByteStream,
    buffer: Vec<u8>,
    finished: bool,
}

enum OpenAiSseEvent {
    Chunk(ChatStreamChunk),
    Done,
    Ignore,
}

fn openai_sse_chat_stream<'a>(response: reqwest::Response) -> ChatStream<'a> {
    let state = OpenAiSseState {
        bytes: Box::pin(response.bytes_stream()),
        buffer: Vec::new(),
        finished: false,
    };

    Box::pin(futures_util::stream::unfold(state, next_openai_sse_chunk))
}

async fn next_openai_sse_chunk(
    mut state: OpenAiSseState,
) -> Option<(Result<ChatStreamChunk>, OpenAiSseState)> {
    loop {
        if state.finished {
            return None;
        }

        if let Some(event) = pop_sse_event(&mut state.buffer) {
            match parse_openai_sse_event(&event) {
                Ok(OpenAiSseEvent::Chunk(chunk)) => return Some((Ok(chunk), state)),
                Ok(OpenAiSseEvent::Done) => {
                    state.finished = true;
                    return None;
                }
                Ok(OpenAiSseEvent::Ignore) => continue,
                Err(error) => {
                    state.finished = true;
                    return Some((Err(error), state));
                }
            }
        }

        match state.bytes.next().await {
            Some(Ok(bytes)) => state.buffer.extend_from_slice(&bytes),
            Some(Err(error)) => {
                state.finished = true;
                return Some((Err(LangChainError::Http(error)), state));
            }
            None => {
                state.finished = true;
                if state.buffer.iter().all(u8::is_ascii_whitespace) {
                    return None;
                }
                let event = std::mem::take(&mut state.buffer);
                return match parse_openai_sse_event(&event) {
                    Ok(OpenAiSseEvent::Chunk(chunk)) => Some((Ok(chunk), state)),
                    Ok(OpenAiSseEvent::Done | OpenAiSseEvent::Ignore) => None,
                    Err(error) => Some((Err(error), state)),
                };
            }
        }
    }
}

fn pop_sse_event(buffer: &mut Vec<u8>) -> Option<Vec<u8>> {
    let (index, delimiter_len) = find_sse_delimiter(buffer)?;
    let event = buffer[..index].to_vec();
    buffer.drain(..index.saturating_add(delimiter_len));
    Some(event)
}

fn find_sse_delimiter(buffer: &[u8]) -> Option<(usize, usize)> {
    let lf = buffer
        .windows(2)
        .position(|window| window == b"\n\n")
        .map(|index| (index, 2));
    let crlf = buffer
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map(|index| (index, 4));

    match (lf, crlf) {
        (Some(left), Some(right)) => Some(if left.0 <= right.0 { left } else { right }),
        (Some(value), None) | (None, Some(value)) => Some(value),
        (None, None) => None,
    }
}

fn parse_openai_sse_event(event: &[u8]) -> Result<OpenAiSseEvent> {
    let event = std::str::from_utf8(event).map_err(|error| {
        LangChainError::Model(format!("OpenAI stream contained invalid UTF-8: {error}"))
    })?;
    let data = event
        .lines()
        .filter_map(|line| {
            let line = line.trim_end_matches('\r');
            line.strip_prefix("data:").map(str::trim_start)
        })
        .collect::<Vec<_>>()
        .join("\n");
    let data = data.trim();

    if data.is_empty() {
        return Ok(OpenAiSseEvent::Ignore);
    }
    if data == "[DONE]" {
        return Ok(OpenAiSseEvent::Done);
    }

    let value = serde_json::from_str::<serde_json::Value>(data)?;
    let response = serde_json::from_value::<OpenAiStreamResponse>(value.clone())?;
    let Some(choice) = response.choices.into_iter().next() else {
        return Ok(OpenAiSseEvent::Ignore);
    };

    let content = choice.delta.and_then(|delta| delta.content);
    let tool_calls = value.pointer("/choices/0/delta/tool_calls").cloned();
    let mut metadata = serde_json::Map::new();
    if let Some(tool_calls) = tool_calls {
        metadata.insert("tool_calls".to_string(), tool_calls);
    }

    if content.is_none() && choice.finish_reason.is_none() && metadata.is_empty() {
        return Ok(OpenAiSseEvent::Ignore);
    }

    Ok(OpenAiSseEvent::Chunk(ChatStreamChunk {
        delta: content.map(MessageContent::text),
        finish_reason: choice.finish_reason,
        metadata,
    }))
}
