use langchain_core::{Result, documents::Document};

use crate::{
    SplitterConfig, TextSplitter, merge_splits, split_documents_with_config, split_with_separator,
};

/// Character-based splitter.
#[derive(Clone, Debug)]
pub struct CharacterTextSplitter {
    separator: String,
    config: SplitterConfig,
}

/// Builder for `CharacterTextSplitter`.
#[derive(Clone, Debug)]
pub struct CharacterTextSplitterBuilder {
    separator: String,
    chunk_size: usize,
    chunk_overlap: usize,
    keep_separator: bool,
    strip_whitespace: bool,
    add_start_index: bool,
}

impl Default for CharacterTextSplitterBuilder {
    fn default() -> Self {
        Self {
            separator: "\n\n".to_string(),
            chunk_size: 4000,
            chunk_overlap: 200,
            keep_separator: false,
            strip_whitespace: true,
            add_start_index: false,
        }
    }
}

impl CharacterTextSplitter {
    /// Create a builder.
    pub fn builder() -> CharacterTextSplitterBuilder {
        CharacterTextSplitterBuilder::default()
    }

    /// Split documents using this splitter's document metadata options.
    pub fn split_documents(&self, docs: &[Document]) -> Result<Vec<Document>> {
        split_documents_with_config(self, docs, &self.config)
    }

    /// Return the configured maximum chunk size.
    #[must_use]
    pub fn chunk_size(&self) -> usize {
        self.config.chunk_size
    }

    /// Return the configured chunk overlap.
    #[must_use]
    pub fn chunk_overlap(&self) -> usize {
        self.config.chunk_overlap
    }
}

impl CharacterTextSplitterBuilder {
    /// Set the separator.
    pub fn separator(mut self, separator: impl Into<String>) -> Self {
        self.separator = separator.into();
        self
    }

    /// Set maximum chunk size.
    pub fn chunk_size(mut self, chunk_size: usize) -> Self {
        self.chunk_size = chunk_size;
        self
    }

    /// Set chunk overlap.
    pub fn chunk_overlap(mut self, chunk_overlap: usize) -> Self {
        self.chunk_overlap = chunk_overlap;
        self
    }

    /// Keep separators in emitted chunks.
    pub fn keep_separator(mut self, keep_separator: bool) -> Self {
        self.keep_separator = keep_separator;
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
    pub fn build(self) -> Result<CharacterTextSplitter> {
        Ok(CharacterTextSplitter {
            separator: self.separator,
            config: SplitterConfig::new(
                self.chunk_size,
                self.chunk_overlap,
                self.keep_separator,
                self.strip_whitespace,
                self.add_start_index,
            )?,
        })
    }
}

impl TextSplitter for CharacterTextSplitter {
    fn split_text(&self, text: &str) -> Result<Vec<String>> {
        let splits = split_with_separator(text, &self.separator, self.config.keep_separator);
        let merge_separator = if self.config.keep_separator {
            ""
        } else {
            &self.separator
        };
        Ok(merge_splits(splits, merge_separator, &self.config))
    }
}
