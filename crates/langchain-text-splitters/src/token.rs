use langchain_core::{Result, documents::Document};

use crate::{SplitterConfig, TextSplitter, split_documents_with_config};

/// Token-like splitter based on Unicode whitespace boundaries.
#[derive(Clone, Debug)]
pub struct TokenTextSplitter {
    config: SplitterConfig,
}

/// Builder for `TokenTextSplitter`.
#[derive(Clone, Debug)]
pub struct TokenTextSplitterBuilder {
    chunk_size: usize,
    chunk_overlap: usize,
    strip_whitespace: bool,
    add_start_index: bool,
}

#[derive(Clone, Copy, Debug)]
struct TokenSpan {
    start: usize,
    end: usize,
}

impl Default for TokenTextSplitterBuilder {
    fn default() -> Self {
        Self {
            chunk_size: 1000,
            chunk_overlap: 100,
            strip_whitespace: true,
            add_start_index: false,
        }
    }
}

impl TokenTextSplitter {
    /// Create a builder.
    pub fn builder() -> TokenTextSplitterBuilder {
        TokenTextSplitterBuilder::default()
    }

    /// Split documents using this splitter's document metadata options.
    pub fn split_documents(&self, docs: &[Document]) -> Result<Vec<Document>> {
        split_documents_with_config(self, docs, &self.config)
    }

    /// Return the configured maximum chunk size in tokens.
    #[must_use]
    pub fn chunk_size(&self) -> usize {
        self.config.chunk_size
    }

    /// Return the configured token overlap.
    #[must_use]
    pub fn chunk_overlap(&self) -> usize {
        self.config.chunk_overlap
    }
}

impl TokenTextSplitterBuilder {
    /// Set maximum chunk size in whitespace tokens.
    pub fn chunk_size(mut self, chunk_size: usize) -> Self {
        self.chunk_size = chunk_size;
        self
    }

    /// Set token overlap between adjacent chunks.
    pub fn chunk_overlap(mut self, chunk_overlap: usize) -> Self {
        self.chunk_overlap = chunk_overlap;
        self
    }

    /// Strip leading and trailing whitespace from emitted chunks.
    pub fn strip_whitespace(mut self, strip_whitespace: bool) -> Self {
        self.strip_whitespace = strip_whitespace;
        self
    }

    /// Include byte start offsets for chunks in document metadata.
    pub fn add_start_index(mut self, add_start_index: bool) -> Self {
        self.add_start_index = add_start_index;
        self
    }

    /// Build the splitter.
    pub fn build(self) -> Result<TokenTextSplitter> {
        Ok(TokenTextSplitter {
            config: SplitterConfig::new(
                self.chunk_size,
                self.chunk_overlap,
                false,
                self.strip_whitespace,
                self.add_start_index,
            )?,
        })
    }
}

impl TextSplitter for TokenTextSplitter {
    fn split_text(&self, text: &str) -> Result<Vec<String>> {
        let spans = token_spans(text);
        if spans.is_empty() {
            return Ok(Vec::new());
        }

        let mut chunks = Vec::new();
        let mut start = 0_usize;

        while start < spans.len() {
            let end = start
                .saturating_add(self.config.chunk_size)
                .min(spans.len());
            let first = spans[start];
            let last = spans[end - 1];
            let chunk = &text[first.start..last.end];
            let chunk = if self.config.strip_whitespace {
                chunk.trim().to_string()
            } else {
                chunk.to_string()
            };
            if !chunk.is_empty() {
                chunks.push(chunk);
            }

            if end == spans.len() {
                break;
            }

            let next = end.saturating_sub(self.config.chunk_overlap);
            start = if next <= start { end } else { next };
        }

        Ok(chunks)
    }
}

fn token_spans(text: &str) -> Vec<TokenSpan> {
    let mut spans = Vec::new();
    let mut token_start = None;

    for (index, character) in text.char_indices() {
        if character.is_whitespace() {
            if let Some(start) = token_start.take() {
                spans.push(TokenSpan { start, end: index });
            }
        } else if token_start.is_none() {
            token_start = Some(index);
        }
    }

    if let Some(start) = token_start {
        spans.push(TokenSpan {
            start,
            end: text.len(),
        });
    }

    spans
}
