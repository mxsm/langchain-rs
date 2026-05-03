mod character;
mod document;
mod recursive_character;
mod token;

pub mod prelude;

use langchain_core::{Result, documents::Document};

pub use character::{CharacterTextSplitter, CharacterTextSplitterBuilder};
pub use recursive_character::{
    RecursiveCharacterTextSplitter, RecursiveCharacterTextSplitterBuilder,
};
pub use token::{TokenTextSplitter, TokenTextSplitterBuilder};

/// Interface for synchronous text splitters.
pub trait TextSplitter: Send + Sync {
    /// Split text into chunks.
    fn split_text(&self, text: &str) -> Result<Vec<String>>;

    /// Split documents, preserving metadata and marking generated chunks.
    fn split_documents(&self, docs: &[Document]) -> Result<Vec<Document>> {
        let mut output = Vec::new();

        for doc in docs {
            for chunk in self.split_text(&doc.page_content)? {
                let mut metadata = doc.metadata.clone();
                metadata.insert("source_chunk".to_string(), serde_json::Value::Bool(true));

                output.push(Document {
                    page_content: chunk,
                    metadata,
                });
            }
        }

        Ok(output)
    }
}

#[derive(Clone, Debug)]
struct SplitterConfig {
    chunk_size: usize,
    chunk_overlap: usize,
    keep_separator: bool,
    strip_whitespace: bool,
    add_start_index: bool,
}

impl SplitterConfig {
    fn new(
        chunk_size: usize,
        chunk_overlap: usize,
        keep_separator: bool,
        strip_whitespace: bool,
        add_start_index: bool,
    ) -> Result<Self> {
        validate_chunk_config(chunk_size, chunk_overlap)?;
        Ok(Self {
            chunk_size,
            chunk_overlap,
            keep_separator,
            strip_whitespace,
            add_start_index,
        })
    }
}

fn validate_chunk_config(chunk_size: usize, chunk_overlap: usize) -> Result<()> {
    if chunk_size == 0 {
        return Err(langchain_core::LangChainError::Config(
            "chunk_size must be greater than zero".to_string(),
        ));
    }
    if chunk_overlap > chunk_size {
        return Err(langchain_core::LangChainError::Config(format!(
            "chunk_overlap ({chunk_overlap}) must be less than or equal to chunk_size ({chunk_size})"
        )));
    }
    Ok(())
}

fn split_with_separator(text: &str, separator: &str, keep_separator: bool) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }

    if separator.is_empty() {
        return text.chars().map(|ch| ch.to_string()).collect();
    }

    if keep_separator {
        let mut remaining = text;
        let mut splits = Vec::new();
        while let Some(index) = remaining.find(separator) {
            let split_at = index + separator.len();
            let chunk = &remaining[..split_at];
            if !chunk.is_empty() {
                splits.push(chunk.to_string());
            }
            remaining = &remaining[split_at..];
        }
        if !remaining.is_empty() {
            splits.push(remaining.to_string());
        }
        return splits;
    }

    text.split(separator)
        .filter(|split| !split.is_empty())
        .map(ToString::to_string)
        .collect()
}

fn merge_splits(splits: Vec<String>, separator: &str, config: &SplitterConfig) -> Vec<String> {
    let separator_len = separator.chars().count();
    let mut documents = Vec::new();
    let mut current = Vec::<String>::new();
    let mut total = 0_usize;

    for split in splits {
        let split_len = split.chars().count();
        let projected = total + split_len + usize::from(!current.is_empty()) * separator_len;

        if projected > config.chunk_size && !current.is_empty() {
            if let Some(document) = join_docs(&current, separator, config.strip_whitespace) {
                documents.push(document);
            }

            while total > config.chunk_overlap && !current.is_empty() {
                let removed = current.remove(0);
                total = total.saturating_sub(removed.chars().count());
                if !current.is_empty() {
                    total = total.saturating_sub(separator_len);
                }
            }
        }

        if !current.is_empty() {
            total += separator_len;
        }
        total += split_len;
        current.push(split);
    }

    if let Some(document) = join_docs(&current, separator, config.strip_whitespace) {
        documents.push(document);
    }

    documents
}

fn join_docs(docs: &[String], separator: &str, strip_whitespace: bool) -> Option<String> {
    if docs.is_empty() {
        return None;
    }

    let text = docs.join(separator);
    let text = if strip_whitespace {
        text.trim().to_string()
    } else {
        text
    };

    if text.is_empty() { None } else { Some(text) }
}

pub(crate) fn split_documents_with_config<S>(
    splitter: &S,
    docs: &[Document],
    config: &SplitterConfig,
) -> Result<Vec<Document>>
where
    S: TextSplitter + ?Sized,
{
    let mut output = Vec::new();

    for doc in docs {
        let chunks = splitter.split_text(&doc.page_content)?;
        let mut search_start = 0_usize;

        for chunk in chunks {
            let mut metadata = doc.metadata.clone();
            metadata.insert("source_chunk".to_string(), serde_json::Value::Bool(true));

            if config.add_start_index
                && let Some(start_index) = find_chunk_start(&doc.page_content, &chunk, search_start)
            {
                metadata.insert("start_index".to_string(), serde_json::json!(start_index));
                search_start = start_index.saturating_add(1);
                search_start = clamp_to_char_boundary(&doc.page_content, search_start);
            }

            output.push(Document {
                page_content: chunk,
                metadata,
            });
        }
    }

    Ok(output)
}

fn find_chunk_start(text: &str, chunk: &str, start_from: usize) -> Option<usize> {
    let start_from = clamp_to_char_boundary(text, start_from.min(text.len()));
    text.get(start_from..)
        .and_then(|remaining| remaining.find(chunk))
        .map(|relative| start_from + relative)
}

fn clamp_to_char_boundary(text: &str, mut index: usize) -> usize {
    index = index.min(text.len());
    while index > 0 && !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}
