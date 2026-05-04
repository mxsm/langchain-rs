use futures_util::StreamExt;
use langchain_core::{
    Result,
    documents::Document,
    messages::Message,
    models::{
        chat::{ChatInput, ChatModel, ChatModelOptions, ChatOutput, ChatStream},
        embeddings::Embeddings,
    },
    retrievers::{Retriever, RetrieverOptions},
    vectorstores::VectorStore,
};

/// Assert that a message contains non-empty text.
pub fn assert_non_empty_message(message: &Message) {
    assert!(!message.content_text().is_empty());
}

/// Provider-independent chat model contract configuration.
#[derive(Clone, Debug)]
pub struct ChatModelContract {
    /// Human text sent to the model.
    pub input: String,
    /// Optional substring that must appear in the model output.
    pub expected_substring: Option<String>,
    /// Require a non-empty `model_name` in the response.
    pub require_model_name: bool,
}

impl Default for ChatModelContract {
    fn default() -> Self {
        Self {
            input: "hello from langchain-standard-tests".to_string(),
            expected_substring: None,
            require_model_name: false,
        }
    }
}

impl ChatModelContract {
    /// Create a default chat model contract.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the human text sent to the model.
    pub fn with_input(mut self, input: impl Into<String>) -> Self {
        self.input = input.into();
        self
    }

    /// Require a substring in the output message text.
    pub fn with_expected_substring(mut self, expected_substring: impl Into<String>) -> Self {
        self.expected_substring = Some(expected_substring.into());
        self
    }

    /// Require a non-empty model name.
    pub fn requiring_model_name(mut self) -> Self {
        self.require_model_name = true;
        self
    }
}

/// Assert that a chat model can invoke text and return a non-empty AI response.
pub async fn assert_chat_model_contract<M>(
    model: &M,
    contract: ChatModelContract,
) -> Result<ChatOutput>
where
    M: ChatModel,
{
    let output = model
        .invoke(
            ChatInput {
                messages: vec![Message::human(contract.input)],
            },
            ChatModelOptions::default(),
        )
        .await?;

    assert_non_empty_message(&output.message);
    if let Some(expected) = contract.expected_substring {
        assert!(
            output.message.content_text().contains(&expected),
            "chat output did not contain expected substring"
        );
    }
    if contract.require_model_name {
        assert!(
            output
                .model_name
                .as_deref()
                .is_some_and(|model_name| !model_name.is_empty()),
            "chat output did not include a non-empty model name"
        );
    }

    Ok(output)
}

/// Assert that a chat model stream yields text and a terminal finish reason.
pub async fn assert_chat_model_stream_contract<M>(
    model: &M,
    input: impl Into<String>,
) -> Result<String>
where
    M: ChatModel,
{
    let stream = model
        .stream(
            ChatInput {
                messages: vec![Message::human(input.into())],
            },
            ChatModelOptions::default(),
        )
        .await?;

    collect_chat_stream_text(stream).await
}

/// Collect a chat stream and assert that it contains text and a finish reason.
pub async fn collect_chat_stream_text(mut stream: ChatStream<'_>) -> Result<String> {
    let mut text = String::new();
    let mut saw_finish_reason = false;

    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        if let Some(delta) = chunk.delta {
            text.push_str(&delta.as_text());
        }
        if chunk.finish_reason.is_some() {
            saw_finish_reason = true;
        }
    }

    assert!(!text.is_empty(), "chat stream did not yield text");
    assert!(
        saw_finish_reason,
        "chat stream did not yield a finish reason"
    );

    Ok(text)
}

/// Provider-independent embeddings contract configuration.
#[derive(Clone, Debug)]
pub struct EmbeddingsContract {
    /// Query text used for `embed_query`.
    pub query: String,
    /// Documents used for `embed_documents`.
    pub documents: Vec<String>,
    /// Optional required embedding dimension.
    pub expected_dimension: Option<usize>,
}

impl Default for EmbeddingsContract {
    fn default() -> Self {
        Self {
            query: "rust async".to_string(),
            documents: vec!["rust traits".to_string(), "tokio runtime".to_string()],
            expected_dimension: None,
        }
    }
}

impl EmbeddingsContract {
    /// Create a default embeddings contract.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the query text.
    pub fn with_query(mut self, query: impl Into<String>) -> Self {
        self.query = query.into();
        self
    }

    /// Set document texts.
    pub fn with_documents<I, S>(mut self, documents: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.documents = documents.into_iter().map(Into::into).collect();
        self
    }

    /// Require a specific embedding dimension.
    pub fn with_expected_dimension(mut self, expected_dimension: usize) -> Self {
        self.expected_dimension = Some(expected_dimension);
        self
    }
}

/// Assert that an embeddings implementation handles query and batch documents.
pub async fn assert_embeddings_contract<E>(
    embeddings: &E,
    contract: EmbeddingsContract,
) -> Result<()>
where
    E: Embeddings,
{
    assert!(
        !contract.documents.is_empty(),
        "embeddings contract requires at least one document"
    );

    let query_vector = embeddings.embed_query(contract.query).await?;
    assert_embedding_vector(&query_vector, contract.expected_dimension);

    let document_count = contract.documents.len();
    let document_vectors = embeddings.embed_documents(contract.documents).await?;
    assert_eq!(
        document_vectors.len(),
        document_count,
        "embedding batch output length did not match input length"
    );
    for vector in &document_vectors {
        assert_embedding_vector(
            vector,
            contract.expected_dimension.or(Some(query_vector.len())),
        );
    }

    Ok(())
}

fn assert_embedding_vector(vector: &[f32], expected_dimension: Option<usize>) {
    assert!(!vector.is_empty(), "embedding vector was empty");
    if let Some(expected_dimension) = expected_dimension {
        assert_eq!(
            vector.len(),
            expected_dimension,
            "embedding dimension mismatch"
        );
    }
    assert!(
        vector.iter().all(|value| value.is_finite()),
        "embedding vector contained a non-finite value"
    );
}

/// Provider-independent vector store contract configuration.
#[derive(Clone, Debug)]
pub struct VectorStoreContract {
    /// Documents to add before searching.
    pub documents: Vec<Document>,
    /// Query used for similarity search.
    pub query: String,
    /// Maximum number of search results.
    pub limit: usize,
}

impl Default for VectorStoreContract {
    fn default() -> Self {
        Self {
            documents: vec![
                Document::new("Rust async traits with Tokio"),
                Document::new("Python package migration notes"),
            ],
            query: "Rust async".to_string(),
            limit: 2,
        }
    }
}

impl VectorStoreContract {
    /// Create a default vector store contract.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set documents to add before searching.
    pub fn with_documents(mut self, documents: Vec<Document>) -> Self {
        self.documents = documents;
        self
    }

    /// Set the search query.
    pub fn with_query(mut self, query: impl Into<String>) -> Self {
        self.query = query.into();
        self
    }

    /// Set the search limit.
    pub fn with_limit(mut self, limit: usize) -> Self {
        self.limit = limit;
        self
    }
}

/// Assert that a vector store can add documents and search them.
pub async fn assert_vector_store_contract<V>(
    vector_store: &V,
    contract: VectorStoreContract,
) -> Result<Vec<Document>>
where
    V: VectorStore,
{
    assert!(
        !contract.documents.is_empty(),
        "vector store contract requires at least one document"
    );
    assert!(contract.limit > 0, "vector store limit must be positive");

    let ids = vector_store
        .add_documents(contract.documents.clone())
        .await?;
    assert_eq!(
        ids.len(),
        contract.documents.len(),
        "vector store id count did not match document count"
    );
    assert!(
        ids.iter().all(|id| !id.is_empty()),
        "vector store returned an empty id"
    );

    let documents = vector_store
        .similarity_search(contract.query, contract.limit)
        .await?;
    assert_non_empty_documents(&documents);
    assert!(
        documents.len() <= contract.limit,
        "vector store returned more documents than the requested limit"
    );

    Ok(documents)
}

/// Provider-independent retriever contract configuration.
#[derive(Clone, Debug)]
pub struct RetrieverContract {
    /// Query used for retrieval.
    pub query: String,
    /// Retriever options.
    pub options: RetrieverOptions,
}

impl Default for RetrieverContract {
    fn default() -> Self {
        Self {
            query: "Rust async".to_string(),
            options: RetrieverOptions::default().with_limit(2),
        }
    }
}

impl RetrieverContract {
    /// Create a default retriever contract.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the retrieval query.
    pub fn with_query(mut self, query: impl Into<String>) -> Self {
        self.query = query.into();
        self
    }

    /// Set retriever options.
    pub fn with_options(mut self, options: RetrieverOptions) -> Self {
        self.options = options;
        self
    }
}

/// Assert that a retriever returns non-empty documents within its limit.
pub async fn assert_retriever_contract<R>(
    retriever: &R,
    contract: RetrieverContract,
) -> Result<Vec<Document>>
where
    R: Retriever,
{
    let limit = contract.options.limit;
    let documents = retriever.retrieve(contract.query, contract.options).await?;
    assert_non_empty_documents(&documents);
    if let Some(limit) = limit {
        assert!(
            documents.len() <= limit,
            "retriever returned more documents than the requested limit"
        );
    }
    Ok(documents)
}

/// Assert that every document has non-empty page content.
pub fn assert_non_empty_documents(documents: &[Document]) {
    assert!(!documents.is_empty(), "document list was empty");
    assert!(
        documents
            .iter()
            .all(|document| !document.page_content.is_empty()),
        "document list contained empty page content"
    );
}
