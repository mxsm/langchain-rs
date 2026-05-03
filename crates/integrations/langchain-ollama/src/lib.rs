use std::{pin::Pin, time::Duration};

use futures_core::Stream;
use futures_util::StreamExt;
use langchain_core::{
    LangChainError, Result,
    callbacks::CallbackRun,
    messages::{Message, MessageContent},
    models::chat::{
        ChatInput, ChatModel, ChatModelOptions, ChatOutput, ChatStream, ChatStreamChunk,
    },
};
use serde::{Deserialize, Serialize};

const DEFAULT_OLLAMA_BASE_URL: &str = "http://localhost:11434";

type OllamaByteStream =
    Pin<Box<dyn Stream<Item = std::result::Result<bytes::Bytes, reqwest::Error>> + Send>>;

/// Ollama chat model client.
#[derive(Clone)]
pub struct ChatOllama {
    client: reqwest::Client,
    config: OllamaConfig,
}

#[derive(Clone)]
struct OllamaConfig {
    base_url: String,
    model: String,
    temperature: Option<f32>,
    timeout_ms: Option<u64>,
}

/// Builder for `ChatOllama`.
#[derive(Default)]
pub struct ChatOllamaBuilder {
    base_url: Option<String>,
    model: Option<String>,
    temperature: Option<f32>,
    timeout_ms: Option<u64>,
    client: Option<reqwest::Client>,
}

impl ChatOllama {
    /// Create a builder.
    pub fn builder() -> ChatOllamaBuilder {
        ChatOllamaBuilder::default()
    }

    /// Build from `OLLAMA_MODEL` and optional `OLLAMA_BASE_URL`.
    pub fn from_env() -> Result<Self> {
        Self::builder()
            .model_from_env("OLLAMA_MODEL")
            .base_url_from_env("OLLAMA_BASE_URL")
            .build()
    }
}

impl ChatOllamaBuilder {
    /// Set the Ollama base URL.
    pub fn base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }

    /// Load the base URL from an environment variable when present.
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

    /// Use an existing reqwest client.
    pub fn client(mut self, client: reqwest::Client) -> Self {
        self.client = Some(client);
        self
    }

    /// Build the client.
    pub fn build(self) -> Result<ChatOllama> {
        Ok(ChatOllama {
            client: self.client.unwrap_or_default(),
            config: OllamaConfig {
                base_url: self
                    .base_url
                    .unwrap_or_else(|| DEFAULT_OLLAMA_BASE_URL.to_string()),
                model: required(self.model, "Ollama model")?,
                temperature: self.temperature,
                timeout_ms: self.timeout_ms,
            },
        })
    }
}

impl ChatModel for ChatOllama {
    async fn invoke(&self, input: ChatInput, options: ChatModelOptions) -> Result<ChatOutput> {
        let run = ollama_chat_callback_run(&self.config, &options, false)?;
        let result: Result<ChatOutput> = async {
            let request = OllamaChatRequest {
                model: options.model.unwrap_or_else(|| self.config.model.clone()),
                messages: input.messages.iter().map(message_to_ollama).collect(),
                stream: false,
                options: OllamaOptions {
                    temperature: options.temperature.or(self.config.temperature),
                },
            };
            let url = format!("{}/api/chat", self.config.base_url.trim_end_matches('/'));
            let mut builder = self.client.post(url).json(&request);
            if let Some(timeout_ms) = options.timeout_ms.or(self.config.timeout_ms) {
                builder = builder.timeout(Duration::from_millis(timeout_ms));
            }

            let response = builder.send().await?;
            if !response.status().is_success() {
                return Err(ollama_error(response).await);
            }

            let response = response.json::<OllamaChatResponse>().await?;
            Ok(ChatOutput {
                message: Message::ai(response.message.content),
                usage: None,
                model_name: Some(request.model),
                finish_reason: if response.done {
                    Some("done".to_string())
                } else {
                    None
                },
            })
        }
        .await;
        finish_ollama_chat_callback_run(&run, &result)?;
        result
    }

    async fn stream<'a>(
        &'a self,
        input: ChatInput,
        options: ChatModelOptions,
    ) -> Result<ChatStream<'a>> {
        let run = ollama_chat_callback_run(&self.config, &options, true)?;
        let result: Result<ChatStream<'a>> = async {
            let request = OllamaChatRequest {
                model: options.model.unwrap_or_else(|| self.config.model.clone()),
                messages: input.messages.iter().map(message_to_ollama).collect(),
                stream: true,
                options: OllamaOptions {
                    temperature: options.temperature.or(self.config.temperature),
                },
            };
            let url = format!("{}/api/chat", self.config.base_url.trim_end_matches('/'));
            let mut builder = self.client.post(url).json(&request);
            if let Some(timeout_ms) = options.timeout_ms.or(self.config.timeout_ms) {
                builder = builder.timeout(Duration::from_millis(timeout_ms));
            }

            let response = builder.send().await?;
            if !response.status().is_success() {
                return Err(ollama_error(response).await);
            }

            Ok(wrap_chat_stream_with_callbacks(
                ollama_chat_stream(response),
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
struct OllamaChatRequest {
    model: String,
    messages: Vec<OllamaMessage>,
    stream: bool,
    options: OllamaOptions,
}

#[derive(Serialize)]
struct OllamaOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
}

#[derive(Serialize)]
struct OllamaMessage {
    role: &'static str,
    content: String,
}

#[derive(Deserialize)]
struct OllamaChatResponse {
    message: OllamaResponseMessage,
    done: bool,
}

#[derive(Deserialize)]
struct OllamaResponseMessage {
    content: String,
}

struct OllamaStreamState {
    bytes: OllamaByteStream,
    buffer: Vec<u8>,
    finished: bool,
}

enum OllamaStreamEvent {
    Chunk(ChatStreamChunk),
    Ignore,
}

#[derive(Deserialize)]
struct OllamaStreamResponse {
    model: Option<String>,
    message: Option<OllamaStreamMessage>,
    done: bool,
    done_reason: Option<String>,
}

#[derive(Deserialize)]
struct OllamaStreamMessage {
    content: Option<String>,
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

fn message_to_ollama(message: &Message) -> OllamaMessage {
    let role = match message {
        Message::Human(_) => "user",
        Message::Ai(_) => "assistant",
        Message::System(_) => "system",
        Message::Tool(_) => "tool",
    };
    OllamaMessage {
        role,
        content: message.content_text(),
    }
}

async fn ollama_error(response: reqwest::Response) -> LangChainError {
    let status = response.status();
    match response.text().await {
        Ok(body) => LangChainError::Model(format!("Ollama API error {status}: {body}")),
        Err(error) => LangChainError::Http(error),
    }
}

fn ollama_chat_callback_run(
    config: &OllamaConfig,
    options: &ChatModelOptions,
    stream: bool,
) -> Result<CallbackRun> {
    let mut metadata = options.metadata.clone();
    metadata.insert("provider".to_string(), serde_json::json!("ollama"));
    metadata.insert(
        "model".to_string(),
        serde_json::json!(options.model.as_deref().unwrap_or(&config.model)),
    );
    metadata.insert("stream".to_string(), serde_json::json!(stream));
    options
        .callbacks
        .start_run(Some("ollama.chat".to_string()), Vec::new(), metadata, None)
}

fn finish_ollama_chat_callback_run(run: &CallbackRun, result: &Result<ChatOutput>) -> Result<()> {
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

fn ollama_chat_stream<'a>(response: reqwest::Response) -> ChatStream<'a> {
    let state = OllamaStreamState {
        bytes: Box::pin(response.bytes_stream()),
        buffer: Vec::new(),
        finished: false,
    };

    Box::pin(futures_util::stream::unfold(
        state,
        next_ollama_stream_chunk,
    ))
}

async fn next_ollama_stream_chunk(
    mut state: OllamaStreamState,
) -> Option<(Result<ChatStreamChunk>, OllamaStreamState)> {
    loop {
        if state.finished {
            return None;
        }

        if let Some(line) = pop_json_line(&mut state.buffer) {
            match parse_ollama_stream_line(&line) {
                Ok(OllamaStreamEvent::Chunk(chunk)) => return Some((Ok(chunk), state)),
                Ok(OllamaStreamEvent::Ignore) => continue,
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
                let line = std::mem::take(&mut state.buffer);
                return match parse_ollama_stream_line(&line) {
                    Ok(OllamaStreamEvent::Chunk(chunk)) => Some((Ok(chunk), state)),
                    Ok(OllamaStreamEvent::Ignore) => None,
                    Err(error) => Some((Err(error), state)),
                };
            }
        }
    }
}

fn pop_json_line(buffer: &mut Vec<u8>) -> Option<Vec<u8>> {
    let index = buffer.iter().position(|byte| *byte == b'\n')?;
    let mut line = buffer[..index].to_vec();
    buffer.drain(..index.saturating_add(1));
    if line.last() == Some(&b'\r') {
        line.pop();
    }
    Some(line)
}

fn parse_ollama_stream_line(line: &[u8]) -> Result<OllamaStreamEvent> {
    if line.iter().all(u8::is_ascii_whitespace) {
        return Ok(OllamaStreamEvent::Ignore);
    }
    let line = std::str::from_utf8(line).map_err(|error| {
        LangChainError::Model(format!("Ollama stream contained invalid UTF-8: {error}"))
    })?;
    let response = serde_json::from_str::<OllamaStreamResponse>(line)?;
    let content = response.message.and_then(|message| message.content);
    let finish_reason = if response.done {
        Some(response.done_reason.unwrap_or_else(|| "done".to_string()))
    } else {
        None
    };
    let mut metadata = serde_json::Map::new();
    if let Some(model) = response.model {
        metadata.insert("model".to_string(), serde_json::Value::String(model));
    }

    if content.is_none() && finish_reason.is_none() && metadata.is_empty() {
        return Ok(OllamaStreamEvent::Ignore);
    }

    Ok(OllamaStreamEvent::Chunk(ChatStreamChunk {
        delta: content.map(MessageContent::text),
        finish_reason,
        metadata,
    }))
}
