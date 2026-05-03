use std::{pin::Pin, time::Duration};

use futures_core::Stream;
use futures_util::StreamExt;
use langchain_core::{
    LangChainError, Result,
    callbacks::CallbackRun,
    messages::{Message, MessageContent},
    models::chat::{
        ChatInput, ChatModel, ChatModelOptions, ChatOutput, ChatStream, ChatStreamChunk, TokenUsage,
    },
    tools::ToolDefinition,
};
use serde::{Deserialize, Serialize};

const DEFAULT_ANTHROPIC_BASE_URL: &str = "https://api.anthropic.com/v1";
const DEFAULT_ANTHROPIC_VERSION: &str = "2023-06-01";
const DEFAULT_MAX_TOKENS: u32 = 1024;

type AnthropicByteStream =
    Pin<Box<dyn Stream<Item = std::result::Result<bytes::Bytes, reqwest::Error>> + Send>>;

/// Anthropic chat model client.
#[derive(Clone)]
pub struct ChatAnthropic {
    client: reqwest::Client,
    config: AnthropicConfig,
}

#[derive(Clone)]
struct AnthropicConfig {
    api_key: String,
    base_url: String,
    model: String,
    anthropic_version: String,
    temperature: Option<f32>,
    max_tokens: u32,
    timeout_ms: Option<u64>,
}

/// Builder for `ChatAnthropic`.
#[derive(Default)]
pub struct ChatAnthropicBuilder {
    api_key: Option<String>,
    base_url: Option<String>,
    model: Option<String>,
    anthropic_version: Option<String>,
    temperature: Option<f32>,
    max_tokens: Option<u32>,
    timeout_ms: Option<u64>,
    client: Option<reqwest::Client>,
}

impl ChatAnthropic {
    /// Create a builder.
    pub fn builder() -> ChatAnthropicBuilder {
        ChatAnthropicBuilder::default()
    }

    /// Build from `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL`, and optional
    /// `ANTHROPIC_BASE_URL`.
    pub fn from_env() -> Result<Self> {
        Self::builder()
            .api_key_from_env("ANTHROPIC_API_KEY")
            .model_from_env("ANTHROPIC_MODEL")
            .base_url_from_env("ANTHROPIC_BASE_URL")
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
        let run = anthropic_chat_callback_run(&self.config, &options, false, tools.len())?;
        let result = async {
            let request = anthropic_request(&self.config, input, options, tools, false)?;
            let url = format!("{}/messages", self.config.base_url.trim_end_matches('/'));
            let mut builder = self
                .client
                .post(url)
                .header("x-api-key", &self.config.api_key)
                .header("anthropic-version", &self.config.anthropic_version)
                .json(&request);
            if let Some(timeout_ms) = self.config.timeout_ms {
                builder = builder.timeout(Duration::from_millis(timeout_ms));
            }

            let response = builder.send().await?;
            if !response.status().is_success() {
                return Err(anthropic_error(response).await);
            }

            let response = response.json::<AnthropicResponse>().await?;
            anthropic_output(response)
        }
        .await;
        finish_chat_callback_run(&run, &result)?;
        result
    }
}

impl ChatAnthropicBuilder {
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

    /// Set the Anthropic API version header.
    pub fn anthropic_version(mut self, version: impl Into<String>) -> Self {
        self.anthropic_version = Some(version.into());
        self
    }

    /// Set sampling temperature.
    pub fn temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// Set maximum output tokens.
    pub fn max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// Set timeout in milliseconds.
    pub fn timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = Some(timeout_ms);
        self
    }

    /// Use an existing reqwest client.
    pub fn client(mut self, client: reqwest::Client) -> Self {
        self.client = Some(client);
        self
    }

    /// Build the client.
    pub fn build(self) -> Result<ChatAnthropic> {
        Ok(ChatAnthropic {
            client: self.client.unwrap_or_default(),
            config: AnthropicConfig {
                api_key: required(self.api_key, "Anthropic API key")?,
                base_url: self
                    .base_url
                    .unwrap_or_else(|| DEFAULT_ANTHROPIC_BASE_URL.to_string()),
                model: required(self.model, "Anthropic model")?,
                anthropic_version: self
                    .anthropic_version
                    .unwrap_or_else(|| DEFAULT_ANTHROPIC_VERSION.to_string()),
                temperature: self.temperature,
                max_tokens: self.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS),
                timeout_ms: self.timeout_ms,
            },
        })
    }
}

impl ChatModel for ChatAnthropic {
    async fn invoke(&self, input: ChatInput, options: ChatModelOptions) -> Result<ChatOutput> {
        let run = anthropic_chat_callback_run(&self.config, &options, false, 0)?;
        let result: Result<ChatOutput> = async {
            let request = anthropic_request(&self.config, input, options, Vec::new(), false)?;
            let url = format!("{}/messages", self.config.base_url.trim_end_matches('/'));
            let mut builder = self
                .client
                .post(url)
                .header("x-api-key", &self.config.api_key)
                .header("anthropic-version", &self.config.anthropic_version)
                .json(&request);
            if let Some(timeout_ms) = self.config.timeout_ms {
                builder = builder.timeout(Duration::from_millis(timeout_ms));
            }

            let response = builder.send().await?;
            if !response.status().is_success() {
                return Err(anthropic_error(response).await);
            }

            let response = response.json::<AnthropicResponse>().await?;
            anthropic_output(response)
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
        let run = anthropic_chat_callback_run(&self.config, &options, true, 0)?;
        let result: Result<ChatStream<'a>> = async {
            let request = anthropic_request(&self.config, input, options, Vec::new(), true)?;
            let url = format!("{}/messages", self.config.base_url.trim_end_matches('/'));
            let mut builder = self
                .client
                .post(url)
                .header("x-api-key", &self.config.api_key)
                .header("anthropic-version", &self.config.anthropic_version)
                .json(&request);
            if let Some(timeout_ms) = self.config.timeout_ms {
                builder = builder.timeout(Duration::from_millis(timeout_ms));
            }

            let response = builder.send().await?;
            if !response.status().is_success() {
                return Err(anthropic_error(response).await);
            }

            Ok(wrap_chat_stream_with_callbacks(
                anthropic_sse_chat_stream(response),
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

#[derive(Serialize)]
struct AnthropicRequest {
    model: String,
    max_tokens: u32,
    messages: Vec<AnthropicMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<AnthropicToolDefinition>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream: Option<bool>,
}

#[derive(Serialize)]
struct AnthropicMessage {
    role: &'static str,
    content: String,
}

#[derive(Serialize)]
struct AnthropicToolDefinition {
    name: String,
    description: String,
    input_schema: serde_json::Value,
}

impl From<ToolDefinition> for AnthropicToolDefinition {
    fn from(value: ToolDefinition) -> Self {
        Self {
            name: value.name,
            description: value.description,
            input_schema: value.schema,
        }
    }
}

#[derive(Deserialize)]
struct AnthropicResponse {
    model: Option<String>,
    content: Vec<AnthropicContentBlock>,
    stop_reason: Option<String>,
    usage: Option<AnthropicUsage>,
}

#[derive(Deserialize)]
struct AnthropicContentBlock {
    text: Option<String>,
}

#[derive(Deserialize)]
struct AnthropicUsage {
    input_tokens: Option<u32>,
    output_tokens: Option<u32>,
}

#[derive(Deserialize)]
struct AnthropicErrorResponse {
    error: AnthropicError,
}

#[derive(Deserialize)]
struct AnthropicError {
    message: String,
}

struct AnthropicSseState {
    bytes: AnthropicByteStream,
    buffer: Vec<u8>,
    finished: bool,
}

enum AnthropicSseEvent {
    Chunk(ChatStreamChunk),
    Done,
    Ignore,
}

#[derive(Deserialize)]
struct AnthropicStreamData {
    #[serde(rename = "type")]
    kind: Option<String>,
    index: Option<usize>,
    delta: Option<AnthropicStreamDelta>,
    content_block: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct AnthropicStreamDelta {
    text: Option<String>,
    stop_reason: Option<String>,
    partial_json: Option<String>,
}

fn required(value: Option<String>, label: &str) -> Result<String> {
    let Some(value) = value else {
        return Err(LangChainError::Config(format!("{label} is required")));
    };
    let value = value.trim();
    if value.is_empty() {
        return Err(LangChainError::Config(format!("{label} is required")));
    }
    Ok(value.to_string())
}

fn anthropic_request(
    config: &AnthropicConfig,
    input: ChatInput,
    options: ChatModelOptions,
    tools: Vec<ToolDefinition>,
    stream: bool,
) -> Result<AnthropicRequest> {
    let mut system = Vec::new();
    let mut messages = Vec::new();

    for message in input.messages {
        match message {
            Message::System(message) => system.push(message.content.as_text()),
            Message::Human(message) => messages.push(AnthropicMessage {
                role: "user",
                content: message.content.as_text(),
            }),
            Message::Ai(message) => messages.push(AnthropicMessage {
                role: "assistant",
                content: message.content.as_text(),
            }),
            Message::Tool(message) => messages.push(AnthropicMessage {
                role: "user",
                content: message.content.as_text(),
            }),
        }
    }

    if messages.is_empty() {
        return Err(LangChainError::Model(
            "Anthropic requests require at least one non-system message".to_string(),
        ));
    }

    Ok(AnthropicRequest {
        model: options.model.unwrap_or_else(|| config.model.clone()),
        max_tokens: options.max_tokens.unwrap_or(config.max_tokens),
        messages,
        system: if system.is_empty() {
            None
        } else {
            Some(system.join("\n\n"))
        },
        temperature: options.temperature.or(config.temperature),
        tools: if tools.is_empty() {
            None
        } else {
            Some(
                tools
                    .into_iter()
                    .map(AnthropicToolDefinition::from)
                    .collect(),
            )
        },
        stream: if stream { Some(true) } else { None },
    })
}

async fn anthropic_error(response: reqwest::Response) -> LangChainError {
    let status = response.status();
    match response.text().await {
        Ok(body) => match serde_json::from_str::<AnthropicErrorResponse>(&body) {
            Ok(error) => LangChainError::Model(format!(
                "Anthropic API error {status}: {}",
                error.error.message
            )),
            Err(_) => LangChainError::Model(format!("Anthropic API error {status}: {body}")),
        },
        Err(error) => LangChainError::Http(error),
    }
}

fn anthropic_output(response: AnthropicResponse) -> Result<ChatOutput> {
    let text = response
        .content
        .into_iter()
        .filter_map(|block| block.text)
        .collect::<Vec<_>>()
        .join("");
    let usage = response.usage.map(|usage| {
        let total_tokens = match (usage.input_tokens, usage.output_tokens) {
            (Some(input), Some(output)) => Some(input + output),
            _ => None,
        };
        TokenUsage {
            prompt_tokens: usage.input_tokens,
            completion_tokens: usage.output_tokens,
            total_tokens,
        }
    });

    Ok(ChatOutput {
        message: Message::ai(text),
        usage,
        model_name: response.model,
        finish_reason: response.stop_reason,
    })
}

fn anthropic_chat_callback_run(
    config: &AnthropicConfig,
    options: &ChatModelOptions,
    stream: bool,
    tools_count: usize,
) -> Result<CallbackRun> {
    let mut metadata = options.metadata.clone();
    metadata.insert("provider".to_string(), serde_json::json!("anthropic"));
    metadata.insert(
        "model".to_string(),
        serde_json::json!(options.model.as_deref().unwrap_or(&config.model)),
    );
    metadata.insert("stream".to_string(), serde_json::json!(stream));
    metadata.insert("tools_count".to_string(), serde_json::json!(tools_count));
    options.callbacks.start_run(
        Some("anthropic.chat".to_string()),
        Vec::new(),
        metadata,
        None,
    )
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

fn anthropic_sse_chat_stream<'a>(response: reqwest::Response) -> ChatStream<'a> {
    let state = AnthropicSseState {
        bytes: Box::pin(response.bytes_stream()),
        buffer: Vec::new(),
        finished: false,
    };

    Box::pin(futures_util::stream::unfold(
        state,
        next_anthropic_sse_chunk,
    ))
}

async fn next_anthropic_sse_chunk(
    mut state: AnthropicSseState,
) -> Option<(Result<ChatStreamChunk>, AnthropicSseState)> {
    loop {
        if state.finished {
            return None;
        }

        if let Some(event) = pop_sse_event(&mut state.buffer) {
            match parse_anthropic_sse_event(&event) {
                Ok(AnthropicSseEvent::Chunk(chunk)) => return Some((Ok(chunk), state)),
                Ok(AnthropicSseEvent::Done) => {
                    state.finished = true;
                    return None;
                }
                Ok(AnthropicSseEvent::Ignore) => continue,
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
                if state.buffer.is_empty() {
                    return None;
                }
                let event = std::mem::take(&mut state.buffer);
                return match parse_anthropic_sse_event(&event) {
                    Ok(AnthropicSseEvent::Chunk(chunk)) => Some((Ok(chunk), state)),
                    Ok(AnthropicSseEvent::Done | AnthropicSseEvent::Ignore) => None,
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

fn parse_anthropic_sse_event(event: &[u8]) -> Result<AnthropicSseEvent> {
    let event = std::str::from_utf8(event).map_err(|error| {
        LangChainError::Model(format!("Anthropic stream contained invalid UTF-8: {error}"))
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
        return Ok(AnthropicSseEvent::Ignore);
    }
    if data == "[DONE]" {
        return Ok(AnthropicSseEvent::Done);
    }

    let value = serde_json::from_str::<serde_json::Value>(data)?;
    let event = serde_json::from_value::<AnthropicStreamData>(value)?;
    if event.kind.as_deref() == Some("message_stop") {
        return Ok(AnthropicSseEvent::Done);
    }

    let mut metadata = serde_json::Map::new();
    if let Some(kind) = event.kind {
        metadata.insert("event_type".to_string(), serde_json::Value::String(kind));
    }
    if let Some(index) = event.index {
        metadata.insert("index".to_string(), serde_json::json!(index));
    }
    if let Some(content_block) = event.content_block {
        metadata.insert("content_block".to_string(), content_block);
    }

    let mut content = None;
    let mut finish_reason = None;
    if let Some(delta) = event.delta {
        if let Some(text) = delta.text {
            content = Some(text);
        }
        if let Some(stop_reason) = delta.stop_reason {
            finish_reason = Some(stop_reason);
        }
        if let Some(partial_json) = delta.partial_json {
            metadata.insert(
                "partial_json_delta".to_string(),
                serde_json::Value::String(partial_json),
            );
        }
    }

    if content.is_none() && finish_reason.is_none() && metadata.is_empty() {
        return Ok(AnthropicSseEvent::Ignore);
    }

    Ok(AnthropicSseEvent::Chunk(ChatStreamChunk {
        delta: content.map(MessageContent::text),
        finish_reason,
        metadata,
    }))
}
