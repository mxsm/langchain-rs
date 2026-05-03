use thiserror::Error;

/// Common result type used by langchain-rs.
pub type Result<T> = std::result::Result<T, LangChainError>;

/// Error type for langchain-rs.
#[derive(Debug, Error)]
pub enum LangChainError {
    /// Model invocation or model configuration failed.
    #[error("model error: {0}")]
    Model(String),

    /// Prompt rendering or template validation failed.
    #[error("prompt error: {0}")]
    Prompt(String),

    /// Output parsing failed.
    #[error("parser error: {0}")]
    Parser(String),

    /// Retrieval failed.
    #[error("retriever error: {0}")]
    Retriever(String),

    /// Vector store operation failed.
    #[error("vector store error: {0}")]
    VectorStore(String),

    /// Tool execution failed.
    #[error("tool error: {0}")]
    Tool(String),

    /// Configuration is invalid.
    #[error("configuration error: {0}")]
    Config(String),

    /// HTTP operation failed.
    #[error("http error: {0}")]
    Http(#[from] reqwest::Error),

    /// JSON serialization or deserialization failed.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),

    /// I/O operation failed.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    /// Other structured error.
    #[error("other error: {0}")]
    Other(String),
}
