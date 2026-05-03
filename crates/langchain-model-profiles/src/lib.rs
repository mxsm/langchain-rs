use serde::{Deserialize, Serialize};

/// Minimal model capability profile.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct ModelProfile {
    /// Provider name.
    pub provider: String,
    /// Model identifier.
    pub model: String,
    /// Whether tool calling is supported.
    pub supports_tool_calling: bool,
    /// Whether streaming is supported.
    pub supports_streaming: bool,
    /// Optional context window size.
    pub context_window: Option<u32>,
}
