use langchain_core::{Result, documents::Document};

use crate::{
    SplitterConfig, TextSplitter, merge_splits, split_documents_with_config, split_with_separator,
};

/// Recursive character-based splitter.
#[derive(Clone, Debug)]
pub struct RecursiveCharacterTextSplitter {
    separators: Vec<String>,
    config: SplitterConfig,
}

/// Builder for `RecursiveCharacterTextSplitter`.
#[derive(Clone, Debug)]
pub struct RecursiveCharacterTextSplitterBuilder {
    separators: Vec<String>,
    chunk_size: usize,
    chunk_overlap: usize,
    keep_separator: bool,
    strip_whitespace: bool,
    add_start_index: bool,
}

impl Default for RecursiveCharacterTextSplitterBuilder {
    fn default() -> Self {
        Self {
            separators: vec![
                "\n\n".to_string(),
                "\n".to_string(),
                " ".to_string(),
                String::new(),
            ],
            chunk_size: 4000,
            chunk_overlap: 200,
            keep_separator: true,
            strip_whitespace: true,
            add_start_index: false,
        }
    }
}

impl RecursiveCharacterTextSplitter {
    /// Create a builder.
    pub fn builder() -> RecursiveCharacterTextSplitterBuilder {
        RecursiveCharacterTextSplitterBuilder::default()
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

    fn split_recursive(&self, text: &str, separators: &[String]) -> Vec<String> {
        let (separator, next_separators) = choose_separator(text, separators);
        let splits = split_with_separator(text, separator, self.config.keep_separator);
        let merge_separator = if self.config.keep_separator {
            ""
        } else {
            separator
        };
        let mut final_chunks = Vec::new();
        let mut good_splits = Vec::new();

        for split in splits {
            if split.chars().count() < self.config.chunk_size {
                good_splits.push(split);
            } else {
                if !good_splits.is_empty() {
                    final_chunks.extend(merge_splits(
                        std::mem::take(&mut good_splits),
                        merge_separator,
                        &self.config,
                    ));
                }

                if next_separators.is_empty() {
                    final_chunks.push(split);
                } else {
                    final_chunks.extend(self.split_recursive(&split, next_separators));
                }
            }
        }

        if !good_splits.is_empty() {
            final_chunks.extend(merge_splits(good_splits, merge_separator, &self.config));
        }

        final_chunks
    }
}

impl RecursiveCharacterTextSplitterBuilder {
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

    /// Set separators in priority order.
    pub fn separators<I, S>(mut self, separators: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.separators = separators.into_iter().map(Into::into).collect();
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
    pub fn build(self) -> Result<RecursiveCharacterTextSplitter> {
        Ok(RecursiveCharacterTextSplitter {
            separators: self.separators,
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

impl TextSplitter for RecursiveCharacterTextSplitter {
    fn split_text(&self, text: &str) -> Result<Vec<String>> {
        Ok(self.split_recursive(text, &self.separators))
    }
}

fn choose_separator<'a>(text: &str, separators: &'a [String]) -> (&'a str, &'a [String]) {
    for (index, separator) in separators.iter().enumerate() {
        if separator.is_empty() || text.contains(separator) {
            return (separator.as_str(), &separators[index + 1..]);
        }
    }

    match separators.split_last() {
        Some((separator, rest)) => (separator.as_str(), rest),
        None => ("", &[]),
    }
}
