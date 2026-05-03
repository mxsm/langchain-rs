use std::{cmp::Ordering, sync::Arc};

use tokio::sync::RwLock;
use uuid::Uuid;

use crate::{
    LangChainError, Result,
    callbacks::CallbackManager,
    documents::Document,
    models::embeddings::Embeddings,
    retrievers::{Retriever, RetrieverOptions},
};

pub use crate::models::mock::MockEmbeddings;

/// Interface for vector stores.
#[allow(async_fn_in_trait)]
pub trait VectorStore: Send + Sync {
    /// Add documents and return generated or provider-assigned ids.
    async fn add_documents(&self, documents: Vec<Document>) -> Result<Vec<String>>;

    /// Return documents most similar to the query.
    async fn similarity_search(&self, query: String, limit: usize) -> Result<Vec<Document>>;

    /// Return documents and similarity scores for the query.
    async fn similarity_search_with_score(
        &self,
        query: String,
        limit: usize,
    ) -> Result<Vec<SimilaritySearchResult>>
    where
        Self: Sized,
    {
        let documents = self.similarity_search(query, limit).await?;
        Ok(documents
            .into_iter()
            .map(|document| SimilaritySearchResult {
                id: None,
                document,
                score: None,
            })
            .collect())
    }
}

#[derive(Clone, Debug)]
struct VectorEntry {
    id: String,
    document: Document,
    embedding: Vec<f32>,
}

/// Result item from a scored similarity search.
#[derive(Clone, Debug, PartialEq)]
pub struct SimilaritySearchResult {
    /// Provider or store-assigned document id when available.
    pub id: Option<String>,
    /// Matched document.
    pub document: Document,
    /// Similarity score when the store can expose one.
    pub score: Option<f32>,
}

/// In-memory vector store suitable for tests and small local examples.
#[derive(Debug)]
pub struct InMemoryVectorStore<E> {
    embeddings: Arc<E>,
    entries: Arc<RwLock<Vec<VectorEntry>>>,
}

impl<E> Clone for InMemoryVectorStore<E> {
    fn clone(&self) -> Self {
        Self {
            embeddings: Arc::clone(&self.embeddings),
            entries: Arc::clone(&self.entries),
        }
    }
}

/// Retriever backed by a vector store.
#[derive(Clone, Debug)]
pub struct SimpleRetriever<V> {
    vector_store: V,
    limit: usize,
}

impl<E> InMemoryVectorStore<E>
where
    E: Embeddings,
{
    /// Create an empty in-memory vector store.
    pub fn new(embeddings: E) -> Self {
        Self {
            embeddings: Arc::new(embeddings),
            entries: Arc::new(RwLock::new(Vec::new())),
        }
    }

    /// Return the number of stored vectors.
    pub async fn len(&self) -> usize {
        self.entries.read().await.len()
    }

    /// Return true if the store has no vectors.
    pub async fn is_empty(&self) -> bool {
        self.len().await == 0
    }

    /// Create a retriever backed by this store.
    pub fn as_retriever(&self) -> SimpleRetriever<Self> {
        SimpleRetriever::new(self.clone())
    }

    /// Add documents while emitting callback events.
    pub async fn add_documents_with_callbacks(
        &self,
        documents: Vec<Document>,
        callbacks: CallbackManager,
    ) -> Result<Vec<String>> {
        let mut metadata = serde_json::Map::new();
        metadata.insert(
            "document_count".to_string(),
            serde_json::json!(documents.len()),
        );
        let run = callbacks.start_run(
            Some("vector_store.add_documents".to_string()),
            Vec::new(),
            metadata,
            None,
        )?;
        let result = self.add_documents(documents).await;
        match result {
            Ok(ids) => {
                run.end(serde_json::json!({ "document_count": ids.len() }))?;
                Ok(ids)
            }
            Err(error) => {
                run.error(error.to_string())?;
                Err(error)
            }
        }
    }

    /// Search documents while emitting callback events.
    pub async fn similarity_search_with_callbacks(
        &self,
        query: String,
        limit: usize,
        callbacks: CallbackManager,
    ) -> Result<Vec<Document>> {
        let run = start_vector_search_run(&callbacks, "vector_store.similarity_search", limit)?;
        let result = self.similarity_search(query, limit).await;
        match result {
            Ok(documents) => {
                run.end(serde_json::json!({ "document_count": documents.len() }))?;
                Ok(documents)
            }
            Err(error) => {
                run.error(error.to_string())?;
                Err(error)
            }
        }
    }

    /// Search documents with scores while emitting callback events.
    pub async fn similarity_search_with_score_and_callbacks(
        &self,
        query: String,
        limit: usize,
        callbacks: CallbackManager,
    ) -> Result<Vec<SimilaritySearchResult>> {
        let run = start_vector_search_run(
            &callbacks,
            "vector_store.similarity_search_with_score",
            limit,
        )?;
        let result = self.similarity_search_with_score(query, limit).await;
        match result {
            Ok(results) => {
                run.end(serde_json::json!({ "document_count": results.len() }))?;
                Ok(results)
            }
            Err(error) => {
                run.error(error.to_string())?;
                Err(error)
            }
        }
    }
}

impl<E> VectorStore for InMemoryVectorStore<E>
where
    E: Embeddings,
{
    async fn add_documents(&self, documents: Vec<Document>) -> Result<Vec<String>> {
        let texts = documents
            .iter()
            .map(|document| document.page_content.clone())
            .collect::<Vec<_>>();
        let embeddings = self.embeddings.embed_documents(texts).await?;

        if embeddings.len() != documents.len() {
            return Err(LangChainError::VectorStore(
                "embedding count did not match document count".to_string(),
            ));
        }

        let mut ids = Vec::with_capacity(documents.len());
        let mut entries = self.entries.write().await;
        for (document, embedding) in documents.into_iter().zip(embeddings) {
            let id = Uuid::new_v4().to_string();
            ids.push(id.clone());
            entries.push(VectorEntry {
                id,
                document,
                embedding,
            });
        }
        Ok(ids)
    }

    async fn similarity_search(&self, query: String, limit: usize) -> Result<Vec<Document>> {
        let query_embedding = self.embeddings.embed_query(query).await?;
        let entries = self.entries.read().await;
        let mut scored = entries
            .iter()
            .map(|entry| {
                let score = cosine_similarity(&query_embedding, &entry.embedding)?;
                Ok((score, entry.id.as_str(), entry.document.clone()))
            })
            .collect::<Result<Vec<_>>>()?;

        scored.sort_by(|left, right| {
            match right.0.partial_cmp(&left.0).unwrap_or(Ordering::Equal) {
                Ordering::Equal => left.1.cmp(right.1),
                ordering => ordering,
            }
        });

        Ok(scored
            .into_iter()
            .take(limit)
            .map(|(_, _, document)| document)
            .collect())
    }

    async fn similarity_search_with_score(
        &self,
        query: String,
        limit: usize,
    ) -> Result<Vec<SimilaritySearchResult>> {
        let query_embedding = self.embeddings.embed_query(query).await?;
        let entries = self.entries.read().await;
        let mut scored = entries
            .iter()
            .map(|entry| {
                let score = cosine_similarity(&query_embedding, &entry.embedding)?;
                Ok(SimilaritySearchResult {
                    id: Some(entry.id.clone()),
                    document: entry.document.clone(),
                    score: Some(score),
                })
            })
            .collect::<Result<Vec<_>>>()?;

        scored.sort_by(|left, right| {
            let left_score = left.score.unwrap_or(0.0);
            let right_score = right.score.unwrap_or(0.0);
            match right_score
                .partial_cmp(&left_score)
                .unwrap_or(Ordering::Equal)
            {
                Ordering::Equal => left.id.cmp(&right.id),
                ordering => ordering,
            }
        });

        Ok(scored.into_iter().take(limit).collect())
    }
}

impl<V> SimpleRetriever<V> {
    /// Create a retriever backed by a vector store.
    pub fn new(vector_store: V) -> Self {
        Self {
            vector_store,
            limit: 4,
        }
    }

    /// Set the default limit.
    pub fn with_limit(mut self, limit: usize) -> Self {
        self.limit = limit;
        self
    }
}

impl<V> Retriever for SimpleRetriever<V>
where
    V: VectorStore,
{
    async fn retrieve(&self, query: String, options: RetrieverOptions) -> Result<Vec<Document>> {
        let callbacks = options.callbacks.clone();
        let limit = options.limit.unwrap_or(self.limit);
        let mut metadata = serde_json::Map::new();
        metadata.insert("limit".to_string(), serde_json::json!(limit));
        let run = callbacks.start_run(
            Some("retriever.retrieve".to_string()),
            Vec::new(),
            metadata,
            None,
        )?;
        let result: Result<Vec<Document>> = if let Some(filter) = options.metadata_filter {
            let documents = self
                .vector_store
                .similarity_search(query, usize::MAX)
                .await?;
            Ok(documents
                .into_iter()
                .filter(|document| metadata_matches(document, &filter))
                .take(limit)
                .collect())
        } else {
            let documents = self.vector_store.similarity_search(query, limit).await?;
            Ok(documents)
        };
        match result {
            Ok(documents) => {
                run.end(serde_json::json!({ "document_count": documents.len() }))?;
                Ok(documents)
            }
            Err(error) => {
                run.error(error.to_string())?;
                Err(error)
            }
        }
    }
}

fn start_vector_search_run(
    callbacks: &CallbackManager,
    run_name: &str,
    limit: usize,
) -> Result<crate::callbacks::CallbackRun> {
    let mut metadata = serde_json::Map::new();
    metadata.insert("limit".to_string(), serde_json::json!(limit));
    callbacks.start_run(Some(run_name.to_string()), Vec::new(), metadata, None)
}

fn cosine_similarity(left: &[f32], right: &[f32]) -> Result<f32> {
    if left.len() != right.len() {
        return Err(LangChainError::VectorStore(format!(
            "embedding dimension mismatch: {} != {}",
            left.len(),
            right.len()
        )));
    }

    let mut dot = 0.0_f32;
    let mut left_norm = 0.0_f32;
    let mut right_norm = 0.0_f32;
    for (left_value, right_value) in left.iter().zip(right.iter()) {
        dot += left_value * right_value;
        left_norm += left_value * left_value;
        right_norm += right_value * right_value;
    }

    if left_norm == 0.0 || right_norm == 0.0 {
        return Ok(0.0);
    }

    Ok(dot / (left_norm.sqrt() * right_norm.sqrt()))
}

fn metadata_matches(document: &Document, filter: &serde_json::Value) -> bool {
    let serde_json::Value::Object(filter_map) = filter else {
        return true;
    };

    filter_map
        .iter()
        .all(|(key, expected)| document.metadata.get(key) == Some(expected))
}
