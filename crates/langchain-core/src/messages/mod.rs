use serde::{Deserialize, Serialize};

/// Role-specific chat message.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Message {
    /// User-authored message.
    Human(HumanMessage),
    /// Model-authored message.
    Ai(AiMessage),
    /// System instruction message.
    System(SystemMessage),
    /// Tool response message.
    Tool(ToolMessage),
}

/// Message content represented as plain text or typed content parts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum MessageContent {
    /// Plain text content.
    Text(String),
    /// Structured multi-part content.
    Parts(Vec<MessagePart>),
}

/// Single structured content part.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MessagePart {
    /// Text content part.
    Text { text: String },
    /// Image URL content part.
    ImageUrl { url: String },
    /// Arbitrary JSON content part.
    Json { value: serde_json::Value },
}

/// User-authored message.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HumanMessage {
    /// Message content.
    pub content: MessageContent,
    /// Optional human-readable name.
    pub name: Option<String>,
    /// JSON-serializable metadata.
    pub metadata: serde_json::Map<String, serde_json::Value>,
}

/// Model-authored message.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AiMessage {
    /// Message content.
    pub content: MessageContent,
    /// Tool calls requested by the model.
    pub tool_calls: Vec<ToolCall>,
    /// JSON-serializable metadata.
    pub metadata: serde_json::Map<String, serde_json::Value>,
}

/// System instruction message.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SystemMessage {
    /// Message content.
    pub content: MessageContent,
    /// JSON-serializable metadata.
    pub metadata: serde_json::Map<String, serde_json::Value>,
}

/// Tool result message.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolMessage {
    /// Message content.
    pub content: MessageContent,
    /// Provider-specific tool call id this message responds to.
    pub tool_call_id: String,
    /// JSON-serializable metadata.
    pub metadata: serde_json::Map<String, serde_json::Value>,
}

/// Model-requested tool call.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    /// Tool call id.
    pub id: String,
    /// Tool name.
    pub name: String,
    /// Tool arguments as JSON.
    pub arguments: serde_json::Value,
}

impl MessageContent {
    /// Create plain text message content.
    pub fn text(content: impl Into<String>) -> Self {
        Self::Text(content.into())
    }

    /// Create structured multi-part message content.
    pub fn parts(parts: Vec<MessagePart>) -> Self {
        Self::Parts(parts)
    }

    /// Borrow structured parts if this content is multi-part.
    pub fn as_parts(&self) -> Option<&[MessagePart]> {
        match self {
            Self::Text(_) => None,
            Self::Parts(parts) => Some(parts),
        }
    }

    /// Return all textual content concatenated together.
    pub fn as_text(&self) -> String {
        match self {
            Self::Text(text) => text.clone(),
            Self::Parts(parts) => parts
                .iter()
                .filter_map(|part| match part {
                    MessagePart::Text { text } => Some(text.as_str()),
                    MessagePart::ImageUrl { .. } | MessagePart::Json { .. } => None,
                })
                .collect(),
        }
    }

    /// Return true if there is no textual content and no structured parts.
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Text(text) => text.is_empty(),
            Self::Parts(parts) => parts.is_empty(),
        }
    }
}

impl From<String> for MessageContent {
    fn from(value: String) -> Self {
        Self::Text(value)
    }
}

impl From<&str> for MessageContent {
    fn from(value: &str) -> Self {
        Self::Text(value.to_string())
    }
}

impl MessagePart {
    /// Create a text part.
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text { text: text.into() }
    }

    /// Create an image URL part.
    pub fn image_url(url: impl Into<String>) -> Self {
        Self::ImageUrl { url: url.into() }
    }

    /// Create a JSON part.
    pub fn json(value: serde_json::Value) -> Self {
        Self::Json { value }
    }
}

impl HumanMessage {
    /// Create a human message with text content.
    pub fn new(content: impl Into<String>) -> Self {
        Self {
            content: MessageContent::text(content),
            name: None,
            metadata: serde_json::Map::new(),
        }
    }

    /// Create a human message with explicit content.
    pub fn with_content(content: impl Into<MessageContent>) -> Self {
        Self {
            content: content.into(),
            name: None,
            metadata: serde_json::Map::new(),
        }
    }

    /// Set the optional message name.
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Insert a metadata value.
    pub fn with_metadata_value(mut self, key: impl Into<String>, value: serde_json::Value) -> Self {
        self.metadata.insert(key.into(), value);
        self
    }
}

impl AiMessage {
    /// Create an AI message with text content.
    pub fn new(content: impl Into<String>) -> Self {
        Self {
            content: MessageContent::text(content),
            tool_calls: Vec::new(),
            metadata: serde_json::Map::new(),
        }
    }

    /// Create an AI message with explicit content.
    pub fn with_content(content: impl Into<MessageContent>) -> Self {
        Self {
            content: content.into(),
            tool_calls: Vec::new(),
            metadata: serde_json::Map::new(),
        }
    }

    /// Add a tool call to this AI message.
    pub fn with_tool_call(mut self, tool_call: ToolCall) -> Self {
        self.tool_calls.push(tool_call);
        self
    }

    /// Insert a metadata value.
    pub fn with_metadata_value(mut self, key: impl Into<String>, value: serde_json::Value) -> Self {
        self.metadata.insert(key.into(), value);
        self
    }
}

impl SystemMessage {
    /// Create a system message with text content.
    pub fn new(content: impl Into<String>) -> Self {
        Self {
            content: MessageContent::text(content),
            metadata: serde_json::Map::new(),
        }
    }

    /// Create a system message with explicit content.
    pub fn with_content(content: impl Into<MessageContent>) -> Self {
        Self {
            content: content.into(),
            metadata: serde_json::Map::new(),
        }
    }

    /// Insert a metadata value.
    pub fn with_metadata_value(mut self, key: impl Into<String>, value: serde_json::Value) -> Self {
        self.metadata.insert(key.into(), value);
        self
    }
}

impl ToolMessage {
    /// Create a tool message with text content and a tool call id.
    pub fn new(content: impl Into<String>, tool_call_id: impl Into<String>) -> Self {
        Self {
            content: MessageContent::text(content),
            tool_call_id: tool_call_id.into(),
            metadata: serde_json::Map::new(),
        }
    }

    /// Create a tool message with explicit content and a tool call id.
    pub fn with_content(
        content: impl Into<MessageContent>,
        tool_call_id: impl Into<String>,
    ) -> Self {
        Self {
            content: content.into(),
            tool_call_id: tool_call_id.into(),
            metadata: serde_json::Map::new(),
        }
    }

    /// Insert a metadata value.
    pub fn with_metadata_value(mut self, key: impl Into<String>, value: serde_json::Value) -> Self {
        self.metadata.insert(key.into(), value);
        self
    }
}

impl ToolCall {
    /// Create a tool call.
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        arguments: serde_json::Value,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            arguments,
        }
    }
}

impl Message {
    /// Create a human text message.
    pub fn human(content: impl Into<String>) -> Self {
        Self::Human(HumanMessage::new(content))
    }

    /// Create an AI text message.
    pub fn ai(content: impl Into<String>) -> Self {
        Self::Ai(AiMessage::new(content))
    }

    /// Create a system text message.
    pub fn system(content: impl Into<String>) -> Self {
        Self::System(SystemMessage::new(content))
    }

    /// Create a tool text message.
    pub fn tool(content: impl Into<String>, tool_call_id: impl Into<String>) -> Self {
        Self::Tool(ToolMessage::new(content, tool_call_id))
    }

    /// Return the provider-independent role name.
    pub fn role(&self) -> &'static str {
        match self {
            Self::Human(_) => "human",
            Self::Ai(_) => "ai",
            Self::System(_) => "system",
            Self::Tool(_) => "tool",
        }
    }

    /// Borrow the message content.
    pub fn content(&self) -> &MessageContent {
        match self {
            Self::Human(message) => &message.content,
            Self::Ai(message) => &message.content,
            Self::System(message) => &message.content,
            Self::Tool(message) => &message.content,
        }
    }

    /// Borrow message metadata.
    pub fn metadata(&self) -> &serde_json::Map<String, serde_json::Value> {
        match self {
            Self::Human(message) => &message.metadata,
            Self::Ai(message) => &message.metadata,
            Self::System(message) => &message.metadata,
            Self::Tool(message) => &message.metadata,
        }
    }

    /// Return all textual content concatenated together.
    pub fn content_text(&self) -> String {
        self.content().as_text()
    }
}
