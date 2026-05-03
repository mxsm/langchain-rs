use crate::Result;

/// Interface for embedding models.
#[allow(async_fn_in_trait)]
pub trait Embeddings: Send + Sync {
    /// Embed a query string.
    async fn embed_query(&self, text: String) -> Result<Vec<f32>>;

    /// Embed a batch of documents.
    async fn embed_documents(&self, documents: Vec<String>) -> Result<Vec<Vec<f32>>>;
}
