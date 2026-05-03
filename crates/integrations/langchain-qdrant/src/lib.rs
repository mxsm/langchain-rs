use std::{future::Future, pin::Pin, sync::Arc, time::Duration};

use langchain_core::{
    LangChainError, Result,
    callbacks::{CallbackManager, CallbackRun},
    documents::Document,
    models::embeddings::Embeddings,
    vectorstores::{SimilaritySearchResult, VectorStore},
};
use serde::{Deserialize, Serialize, Serializer};
use uuid::Uuid;

type BoxEmbeddingFuture<'a, T> = Pin<Box<dyn Future<Output = Result<T>> + 'a>>;

trait DynQdrantEmbeddings: Send + Sync {
    fn embed_query_boxed<'a>(&'a self, text: String) -> BoxEmbeddingFuture<'a, Vec<f32>>;

    fn embed_documents_boxed<'a>(
        &'a self,
        documents: Vec<String>,
    ) -> BoxEmbeddingFuture<'a, Vec<Vec<f32>>>;
}

impl<E> DynQdrantEmbeddings for E
where
    E: Embeddings,
{
    fn embed_query_boxed<'a>(&'a self, text: String) -> BoxEmbeddingFuture<'a, Vec<f32>> {
        Box::pin(self.embed_query(text))
    }

    fn embed_documents_boxed<'a>(
        &'a self,
        documents: Vec<String>,
    ) -> BoxEmbeddingFuture<'a, Vec<Vec<f32>>> {
        Box::pin(self.embed_documents(documents))
    }
}

/// Qdrant vector store client configuration.
#[derive(Clone)]
pub struct QdrantVectorStore {
    client: reqwest::Client,
    config: QdrantConfig,
    embeddings: Option<Arc<dyn DynQdrantEmbeddings>>,
}

#[derive(Clone)]
struct QdrantConfig {
    base_url: String,
    collection_name: String,
    api_key: Option<String>,
    timeout_ms: Option<u64>,
    callbacks: CallbackManager,
}

/// Builder for `QdrantVectorStore`.
#[derive(Default)]
pub struct QdrantVectorStoreBuilder {
    base_url: Option<String>,
    collection_name: Option<String>,
    api_key: Option<String>,
    timeout_ms: Option<u64>,
    client: Option<reqwest::Client>,
    embeddings: Option<Arc<dyn DynQdrantEmbeddings>>,
    callbacks: CallbackManager,
}

/// Distance function used when creating a Qdrant collection.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize, Serialize)]
pub enum QdrantDistance {
    /// Cosine distance.
    Cosine,
    /// Dot-product distance.
    Dot,
    /// Euclidean distance.
    Euclid,
    /// Manhattan distance.
    Manhattan,
}

/// Payload index schema used when creating a Qdrant payload index.
#[derive(Clone, Debug, PartialEq)]
pub struct QdrantPayloadFieldSchema {
    value: serde_json::Value,
}

impl QdrantPayloadFieldSchema {
    /// Keyword payload index schema.
    pub fn keyword() -> Self {
        Self::simple("keyword")
    }

    /// Integer payload index schema.
    pub fn integer() -> Self {
        Self::simple("integer")
    }

    /// Float payload index schema.
    pub fn float() -> Self {
        Self::simple("float")
    }

    /// Boolean payload index schema.
    pub fn bool() -> Self {
        Self::simple("bool")
    }

    /// Datetime payload index schema.
    pub fn datetime() -> Self {
        Self::simple("datetime")
    }

    /// UUID payload index schema.
    pub fn uuid() -> Self {
        Self::simple("uuid")
    }

    /// Geo payload index schema.
    pub fn geo() -> Self {
        Self::simple("geo")
    }

    /// Text payload index schema using Qdrant's default text index parameters.
    pub fn text() -> Self {
        Self::raw(serde_json::json!({ "type": "text" }))
    }

    /// Use a raw Qdrant payload index schema.
    pub fn raw(value: serde_json::Value) -> Self {
        Self { value }
    }

    fn simple(value: &'static str) -> Self {
        Self {
            value: serde_json::Value::String(value.to_string()),
        }
    }
}

impl Serialize for QdrantPayloadFieldSchema {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.value.serialize(serializer)
    }
}

/// Payload selector used by Qdrant query requests.
#[derive(Clone, Debug, PartialEq)]
pub struct QdrantPayloadSelector {
    value: serde_json::Value,
}

impl QdrantPayloadSelector {
    /// Enable or disable payload return.
    pub fn enabled(enabled: bool) -> Self {
        Self {
            value: serde_json::Value::Bool(enabled),
        }
    }

    /// Return only the listed payload fields.
    pub fn fields<I, S>(fields: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            value: serde_json::json!(strings_to_vec(fields)),
        }
    }

    /// Return only included payload fields.
    pub fn include<I, S>(fields: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            value: serde_json::json!({ "include": strings_to_vec(fields) }),
        }
    }

    /// Exclude payload fields from the response.
    pub fn exclude<I, S>(fields: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            value: serde_json::json!({ "exclude": strings_to_vec(fields) }),
        }
    }

    /// Use a raw Qdrant payload selector.
    pub fn raw(value: serde_json::Value) -> Self {
        Self { value }
    }
}

impl Serialize for QdrantPayloadSelector {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.value.serialize(serializer)
    }
}

/// Vector selector used by Qdrant query requests.
#[derive(Clone, Debug, PartialEq)]
pub struct QdrantVectorSelector {
    value: serde_json::Value,
}

impl QdrantVectorSelector {
    /// Enable or disable vector return.
    pub fn enabled(enabled: bool) -> Self {
        Self {
            value: serde_json::Value::Bool(enabled),
        }
    }

    /// Return only the listed named vectors.
    pub fn names<I, S>(names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            value: serde_json::json!(strings_to_vec(names)),
        }
    }

    /// Use a raw Qdrant vector selector.
    pub fn raw(value: serde_json::Value) -> Self {
        Self { value }
    }
}

impl Serialize for QdrantVectorSelector {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.value.serialize(serializer)
    }
}

/// Fusion strategy used by Qdrant hybrid query compositions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QdrantFusion {
    /// Reciprocal rank fusion.
    Rrf,
    /// Distribution-based score fusion.
    Dbsf,
}

impl Serialize for QdrantFusion {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(match self {
            Self::Rrf => "rrf",
            Self::Dbsf => "dbsf",
        })
    }
}

/// Sampling strategy for Qdrant's Query API.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QdrantSample {
    /// Return random points from the collection.
    Random,
}

impl Serialize for QdrantSample {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(match self {
            Self::Random => "random",
        })
    }
}

/// Quantization-specific search parameters.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct QdrantQuantizationSearchParams {
    #[serde(skip_serializing_if = "Option::is_none")]
    ignore: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rescore: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    oversampling: Option<f32>,
}

impl QdrantQuantizationSearchParams {
    /// Create empty quantization search parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Ignore quantized vectors for the search.
    pub fn ignore(mut self, ignore: bool) -> Self {
        self.ignore = Some(ignore);
        self
    }

    /// Enable or disable rescoring after quantized search.
    pub fn rescore(mut self, rescore: bool) -> Self {
        self.rescore = Some(rescore);
        self
    }

    /// Set quantization oversampling.
    pub fn oversampling(mut self, oversampling: f32) -> Result<Self> {
        if !oversampling.is_finite() {
            return Err(LangChainError::VectorStore(
                "Qdrant quantization oversampling must be finite".to_string(),
            ));
        }

        self.oversampling = Some(oversampling);
        Ok(self)
    }
}

/// Search parameters used by Qdrant query requests.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct QdrantSearchParams {
    value: serde_json::Map<String, serde_json::Value>,
}

impl QdrantSearchParams {
    /// Create empty search parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Use a raw Qdrant search parameters object.
    pub fn raw(value: serde_json::Value) -> Result<Self> {
        let serde_json::Value::Object(value) = value else {
            return Err(LangChainError::VectorStore(
                "Qdrant search params must be a JSON object".to_string(),
            ));
        };

        Ok(Self { value })
    }

    /// Set HNSW ef search parameter.
    pub fn hnsw_ef(mut self, hnsw_ef: usize) -> Self {
        self.value
            .insert("hnsw_ef".to_string(), serde_json::json!(hnsw_ef));
        self
    }

    /// Force exact search.
    pub fn exact(mut self, exact: bool) -> Self {
        self.value
            .insert("exact".to_string(), serde_json::json!(exact));
        self
    }

    /// Restrict search to indexed vectors only.
    pub fn indexed_only(mut self, indexed_only: bool) -> Self {
        self.value
            .insert("indexed_only".to_string(), serde_json::json!(indexed_only));
        self
    }

    /// Set quantization search parameters.
    pub fn quantization(mut self, quantization: QdrantQuantizationSearchParams) -> Result<Self> {
        self.value.insert(
            "quantization".to_string(),
            serde_json::to_value(quantization)?,
        );
        Ok(self)
    }
}

impl Serialize for QdrantSearchParams {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.value.serialize(serializer)
    }
}

/// Collection and vector lookup location for cross-collection point-id queries.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct QdrantLookupFrom {
    collection: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    vector: Option<String>,
}

impl QdrantLookupFrom {
    /// Create a lookup location from a collection name.
    pub fn new(collection: impl Into<String>) -> Self {
        Self {
            collection: collection.into(),
            vector: None,
        }
    }

    /// Select a named vector in the lookup collection.
    pub fn vector(mut self, vector: impl Into<String>) -> Self {
        self.vector = Some(vector.into());
        self
    }
}

/// Point identifier accepted by Qdrant query expressions.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
#[serde(untagged)]
pub enum QdrantPointId {
    /// String or UUID point identifier.
    String(String),
    /// Numeric point identifier.
    Number(u64),
}

impl From<&str> for QdrantPointId {
    fn from(value: &str) -> Self {
        Self::String(value.to_string())
    }
}

impl From<String> for QdrantPointId {
    fn from(value: String) -> Self {
        Self::String(value)
    }
}

impl From<u64> for QdrantPointId {
    fn from(value: u64) -> Self {
        Self::Number(value)
    }
}

/// Vector or point-id example used by Qdrant recommendation queries.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum QdrantRecommendExample {
    /// Dense vector example.
    Vector(Vec<f32>),
    /// Point-id example.
    PointId(QdrantPointId),
}

impl QdrantRecommendExample {
    /// Create a dense vector recommendation example.
    pub fn vector(vector: Vec<f32>) -> Self {
        Self::Vector(vector)
    }

    /// Create a point-id recommendation example.
    pub fn point_id(id: impl Into<QdrantPointId>) -> Self {
        Self::PointId(id.into())
    }
}

impl From<Vec<f32>> for QdrantRecommendExample {
    fn from(value: Vec<f32>) -> Self {
        Self::Vector(value)
    }
}

impl From<&str> for QdrantRecommendExample {
    fn from(value: &str) -> Self {
        Self::point_id(value)
    }
}

impl From<String> for QdrantRecommendExample {
    fn from(value: String) -> Self {
        Self::point_id(value)
    }
}

impl From<u64> for QdrantRecommendExample {
    fn from(value: u64) -> Self {
        Self::point_id(value)
    }
}

/// Formula expression used by Qdrant formula queries.
#[derive(Clone, Debug, PartialEq)]
pub struct QdrantFormula {
    value: serde_json::Value,
}

impl QdrantFormula {
    /// Use a raw Qdrant formula expression.
    pub fn raw(value: serde_json::Value) -> Self {
        Self { value }
    }

    /// Reference Qdrant's current score.
    pub fn score() -> Self {
        Self {
            value: serde_json::Value::String("$score".to_string()),
        }
    }

    /// Numeric constant expression.
    pub fn number(value: f64) -> Result<Self> {
        let Some(number) = serde_json::Number::from_f64(value) else {
            return Err(LangChainError::VectorStore(
                "Qdrant formula number must be finite".to_string(),
            ));
        };

        Ok(Self {
            value: serde_json::Value::Number(number),
        })
    }

    /// Sum expression.
    pub fn sum(terms: Vec<QdrantFormula>) -> Self {
        Self {
            value: serde_json::json!({ "sum": formula_values(terms) }),
        }
    }

    /// Multiplication expression.
    pub fn mult(terms: Vec<QdrantFormula>) -> Self {
        Self {
            value: serde_json::json!({ "mult": formula_values(terms) }),
        }
    }

    /// Payload condition expression.
    pub fn condition(condition: serde_json::Value) -> Self {
        Self { value: condition }
    }

    /// Payload match-value condition expression.
    pub fn match_value(key: impl Into<String>, value: serde_json::Value) -> Self {
        Self::condition(serde_json::json!({
            "key": key.into(),
            "match": { "value": value },
        }))
    }

    /// Payload match-any condition expression.
    pub fn match_any(key: impl Into<String>, values: Vec<serde_json::Value>) -> Self {
        Self::condition(serde_json::json!({
            "key": key.into(),
            "match": { "any": values },
        }))
    }

    /// Geo-distance expression.
    pub fn geo_distance(origin: QdrantGeoPoint, to: impl Into<String>) -> Self {
        Self {
            value: serde_json::json!({
                "geo_distance": {
                    "origin": origin,
                    "to": to.into(),
                }
            }),
        }
    }

    /// Gaussian decay expression.
    pub fn gauss_decay(x: QdrantFormula, scale: f64) -> Result<Self> {
        let Some(scale) = serde_json::Number::from_f64(scale) else {
            return Err(LangChainError::VectorStore(
                "Qdrant formula decay scale must be finite".to_string(),
            ));
        };

        Ok(Self {
            value: serde_json::json!({
                "gauss_decay": {
                    "x": x,
                    "scale": serde_json::Value::Number(scale),
                }
            }),
        })
    }
}

impl Serialize for QdrantFormula {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.value.serialize(serializer)
    }
}

/// Geo point used by Qdrant formula expressions.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct QdrantGeoPoint {
    lat: f64,
    lon: f64,
}

impl QdrantGeoPoint {
    /// Create a geo point.
    pub fn new(lat: f64, lon: f64) -> Result<Self> {
        if !lat.is_finite() || !lon.is_finite() {
            return Err(LangChainError::VectorStore(
                "Qdrant geo point coordinates must be finite".to_string(),
            ));
        }

        Ok(Self { lat, lon })
    }
}

/// Query expression for Qdrant's `/points/query` endpoint.
#[derive(Clone, Debug, PartialEq)]
pub struct QdrantQuery {
    value: serde_json::Value,
}

impl QdrantQuery {
    /// Create a dense vector query.
    pub fn vector(vector: Vec<f32>) -> Self {
        Self {
            value: serde_json::json!(vector),
        }
    }

    /// Create a sparse vector query.
    pub fn sparse_vector(indices: Vec<u32>, values: Vec<f32>) -> Result<Self> {
        if indices.len() != values.len() {
            return Err(LangChainError::VectorStore(
                "Qdrant sparse vector indices and values must have the same length".to_string(),
            ));
        }

        Ok(Self {
            value: serde_json::json!({
                "indices": indices,
                "values": values,
            }),
        })
    }

    /// Create a multi-vector query.
    pub fn multi_vector(vectors: Vec<Vec<f32>>) -> Self {
        Self {
            value: serde_json::json!(vectors),
        }
    }

    /// Create a query by point id.
    pub fn point_id(id: impl Into<QdrantPointId>) -> Self {
        Self {
            value: serde_json::json!(id.into()),
        }
    }

    /// Create a fusion query.
    pub fn fusion(fusion: QdrantFusion) -> Self {
        Self {
            value: serde_json::json!({ "fusion": fusion }),
        }
    }

    /// Create a reciprocal-rank fusion query with explicit parameters.
    pub fn rrf(k: usize) -> Self {
        Self {
            value: serde_json::json!({ "rrf": { "k": k } }),
        }
    }

    /// Create a recommendation query from positive and negative examples.
    pub fn recommend(
        positive: Vec<QdrantRecommendExample>,
        negative: Vec<QdrantRecommendExample>,
    ) -> Self {
        let mut recommend = serde_json::Map::new();
        recommend.insert("positive".to_string(), serde_json::json!(positive));
        if !negative.is_empty() {
            recommend.insert("negative".to_string(), serde_json::json!(negative));
        }

        Self {
            value: serde_json::json!({ "recommend": recommend }),
        }
    }

    /// Create a sampling query.
    pub fn sample(sample: QdrantSample) -> Self {
        Self {
            value: serde_json::json!({ "sample": sample }),
        }
    }

    /// Create a formula query.
    pub fn formula(formula: serde_json::Value) -> Self {
        Self {
            value: serde_json::json!({ "formula": formula }),
        }
    }

    /// Create a formula query from a typed formula expression.
    pub fn formula_expr(formula: QdrantFormula) -> Self {
        Self {
            value: serde_json::json!({ "formula": formula }),
        }
    }

    /// Create a formula query with default payload values.
    pub fn formula_with_defaults(formula: serde_json::Value, defaults: serde_json::Value) -> Self {
        Self {
            value: serde_json::json!({
                "formula": formula,
                "defaults": defaults,
            }),
        }
    }

    /// Create a typed formula query with default payload values.
    pub fn formula_expr_with_defaults(formula: QdrantFormula, defaults: serde_json::Value) -> Self {
        Self {
            value: serde_json::json!({
                "formula": formula,
                "defaults": defaults,
            }),
        }
    }

    /// Create a max-marginal-relevance query from a nearest vector.
    pub fn nearest_mmr(vector: Vec<f32>, diversity: f32, candidates_limit: usize) -> Self {
        Self {
            value: serde_json::json!({
                "nearest": vector,
                "mmr": {
                    "diversity": diversity,
                    "candidates_limit": candidates_limit,
                },
            }),
        }
    }

    /// Use a raw Qdrant query expression.
    pub fn raw(value: serde_json::Value) -> Self {
        Self { value }
    }
}

impl Serialize for QdrantQuery {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        self.value.serialize(serializer)
    }
}

/// Prefetch branch for a Qdrant advanced query composition.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct QdrantPrefetch {
    query: QdrantQuery,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    prefetch: Vec<QdrantPrefetch>,
    #[serde(skip_serializing_if = "Option::is_none")]
    limit: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    filter: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    using: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    params: Option<QdrantSearchParams>,
    #[serde(skip_serializing_if = "Option::is_none")]
    score_threshold: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    lookup_from: Option<QdrantLookupFrom>,
}

impl QdrantPrefetch {
    /// Create a prefetch branch from a query expression.
    pub fn new(query: QdrantQuery) -> Self {
        Self {
            query,
            prefetch: Vec::new(),
            limit: None,
            filter: None,
            using: None,
            params: None,
            score_threshold: None,
            lookup_from: None,
        }
    }

    /// Create a dense vector prefetch branch.
    pub fn vector(vector: Vec<f32>) -> Self {
        Self::new(QdrantQuery::vector(vector))
    }

    /// Set the branch limit.
    pub fn with_limit(mut self, limit: usize) -> Self {
        self.limit = Some(limit);
        self
    }

    /// Add one nested prefetch branch.
    pub fn with_prefetch(mut self, prefetch: QdrantPrefetch) -> Self {
        self.prefetch.push(prefetch);
        self
    }

    /// Replace nested prefetch branches.
    pub fn with_prefetches(mut self, prefetches: Vec<QdrantPrefetch>) -> Self {
        self.prefetch = prefetches;
        self
    }

    /// Set search parameters for this prefetch stage.
    pub fn with_params(mut self, params: QdrantSearchParams) -> Self {
        self.params = Some(params);
        self
    }

    /// Set a score threshold for this prefetch stage.
    pub fn with_score_threshold(mut self, score_threshold: f32) -> Self {
        self.score_threshold = Some(score_threshold);
        self
    }

    /// Set a metadata equality filter or raw Qdrant filter JSON.
    pub fn with_filter(mut self, filter: serde_json::Value) -> Result<Self> {
        self.filter = metadata_filter_to_qdrant_filter(filter)?;
        Ok(self)
    }

    /// Set a raw Qdrant filter JSON without metadata mapping.
    pub fn with_raw_filter(mut self, filter: serde_json::Value) -> Self {
        self.filter = Some(filter);
        self
    }

    /// Select a named vector.
    pub fn using(mut self, vector_name: impl Into<String>) -> Self {
        self.using = Some(vector_name.into());
        self
    }

    /// Set cross-collection lookup information for point-id queries.
    pub fn with_lookup_from(mut self, lookup_from: QdrantLookupFrom) -> Self {
        self.lookup_from = Some(lookup_from);
        self
    }
}

/// Advanced query request for Qdrant's `/points/query` endpoint.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct QdrantAdvancedQuery {
    query: QdrantQuery,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    prefetch: Vec<QdrantPrefetch>,
    #[serde(skip_serializing_if = "Option::is_none")]
    limit: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    filter: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    using: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    score_threshold: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    offset: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    params: Option<QdrantSearchParams>,
    #[serde(skip_serializing_if = "Option::is_none")]
    with_vector: Option<QdrantVectorSelector>,
    #[serde(skip_serializing_if = "Option::is_none")]
    lookup_from: Option<QdrantLookupFrom>,
    with_payload: QdrantPayloadSelector,
}

impl QdrantAdvancedQuery {
    /// Create an advanced query request from a query expression.
    pub fn new(query: QdrantQuery) -> Self {
        Self {
            query,
            prefetch: Vec::new(),
            limit: None,
            filter: None,
            using: None,
            score_threshold: None,
            offset: None,
            params: None,
            with_vector: None,
            lookup_from: None,
            with_payload: QdrantPayloadSelector::enabled(true),
        }
    }

    /// Create a fusion query request.
    pub fn fusion(fusion: QdrantFusion) -> Self {
        Self::new(QdrantQuery::fusion(fusion))
    }

    /// Create a raw query request while retaining typed request controls.
    pub fn raw(query: serde_json::Value) -> Self {
        Self::new(QdrantQuery::raw(query))
    }

    /// Add one prefetch branch.
    pub fn with_prefetch(mut self, prefetch: QdrantPrefetch) -> Self {
        self.prefetch.push(prefetch);
        self
    }

    /// Replace the prefetch branches.
    pub fn with_prefetches(mut self, prefetches: Vec<QdrantPrefetch>) -> Self {
        self.prefetch = prefetches;
        self
    }

    /// Set the final result limit.
    pub fn with_limit(mut self, limit: usize) -> Self {
        self.limit = Some(limit);
        self
    }

    /// Set a metadata equality filter or raw Qdrant filter JSON.
    pub fn with_filter(mut self, filter: serde_json::Value) -> Result<Self> {
        self.filter = metadata_filter_to_qdrant_filter(filter)?;
        Ok(self)
    }

    /// Select a named vector for the final query stage.
    pub fn using(mut self, vector_name: impl Into<String>) -> Self {
        self.using = Some(vector_name.into());
        self
    }

    /// Set the minimum score threshold.
    pub fn with_score_threshold(mut self, score_threshold: f32) -> Self {
        self.score_threshold = Some(score_threshold);
        self
    }

    /// Set the result offset.
    pub fn with_offset(mut self, offset: usize) -> Self {
        self.offset = Some(offset);
        self
    }

    /// Set final-stage search parameters.
    pub fn with_params(mut self, params: QdrantSearchParams) -> Self {
        self.params = Some(params);
        self
    }

    /// Set a raw Qdrant filter JSON without metadata mapping.
    pub fn with_raw_filter(mut self, filter: serde_json::Value) -> Self {
        self.filter = Some(filter);
        self
    }

    /// Configure whether Qdrant should return payloads.
    pub fn with_payload(mut self, with_payload: bool) -> Self {
        self.with_payload = QdrantPayloadSelector::enabled(with_payload);
        self
    }

    /// Configure Qdrant's payload selector.
    pub fn with_payload_selector(mut self, with_payload: QdrantPayloadSelector) -> Self {
        self.with_payload = with_payload;
        self
    }

    /// Configure whether Qdrant should return vectors.
    pub fn with_vector(mut self, with_vector: bool) -> Self {
        self.with_vector = Some(QdrantVectorSelector::enabled(with_vector));
        self
    }

    /// Configure Qdrant's vector selector.
    pub fn with_vector_selector(mut self, with_vector: QdrantVectorSelector) -> Self {
        self.with_vector = Some(with_vector);
        self
    }

    /// Set cross-collection lookup information for point-id queries.
    pub fn with_lookup_from(mut self, lookup_from: QdrantLookupFrom) -> Self {
        self.lookup_from = Some(lookup_from);
        self
    }
}

impl QdrantVectorStore {
    /// Create a builder.
    pub fn builder() -> QdrantVectorStoreBuilder {
        QdrantVectorStoreBuilder::default()
    }

    /// Return the configured base URL.
    pub fn base_url(&self) -> &str {
        &self.config.base_url
    }

    /// Return the configured collection name.
    pub fn collection_name(&self) -> &str {
        &self.config.collection_name
    }

    /// Return true when an API key was configured.
    pub fn has_api_key(&self) -> bool {
        self.config.api_key.is_some()
    }

    /// Return true when an embedding model was configured.
    pub fn has_embeddings(&self) -> bool {
        self.embeddings.is_some()
    }

    /// Return configured timeout.
    pub fn timeout(&self) -> Option<Duration> {
        self.config.timeout_ms.map(Duration::from_millis)
    }

    /// Borrow the reusable HTTP client.
    pub fn http_client(&self) -> &reqwest::Client {
        &self.client
    }

    /// Create the configured collection with a single unnamed dense vector.
    pub async fn create_collection(
        &self,
        vector_size: usize,
        distance: QdrantDistance,
    ) -> Result<()> {
        self.create_collection_inner(vector_size, distance, None)
            .await
    }

    async fn create_collection_inner(
        &self,
        vector_size: usize,
        distance: QdrantDistance,
        parent: Option<&CallbackRun>,
    ) -> Result<()> {
        let run = self.qdrant_callback_run_with_parent(
            parent,
            "create_collection",
            serde_json::json!({
                "vector_size": vector_size,
                "distance": distance,
            }),
        )?;
        let result: Result<()> = async {
            if vector_size == 0 {
                return Err(LangChainError::Config(
                    "Qdrant vector size must be greater than zero".to_string(),
                ));
            }

            let request = QdrantCreateCollectionRequest {
                vectors: QdrantVectorParams {
                    size: vector_size,
                    distance,
                },
            };
            let url = self.endpoint(&format!("collections/{}", self.config.collection_name));
            let response = self
                .request(self.client.put(url))
                .json(&request)
                .send()
                .await?;
            if !response.status().is_success() {
                return Err(qdrant_error(response).await);
            }

            Ok(())
        }
        .await;
        finish_qdrant_callback_run(&run, &result, |_| serde_json::json!({ "ok": true }))?;
        result
    }

    /// Return true if the configured collection exists.
    pub async fn collection_exists(&self) -> Result<bool> {
        self.collection_exists_inner(None).await
    }

    async fn collection_exists_inner(&self, parent: Option<&CallbackRun>) -> Result<bool> {
        let run = self.qdrant_callback_run_with_parent(
            parent,
            "collection_exists",
            serde_json::json!({}),
        )?;
        let result: Result<bool> = async {
            let url = self.endpoint(&format!("collections/{}", self.config.collection_name));
            let response = self.request(self.client.get(url)).send().await?;
            if response.status().is_success() {
                return Ok(true);
            }
            if response.status() == reqwest::StatusCode::NOT_FOUND {
                return Ok(false);
            }

            Err(qdrant_error(response).await)
        }
        .await;
        finish_qdrant_callback_run(
            &run,
            &result,
            |exists| serde_json::json!({ "exists": exists }),
        )?;
        result
    }

    /// Create the configured collection when it does not already exist.
    pub async fn ensure_collection(
        &self,
        vector_size: usize,
        distance: QdrantDistance,
    ) -> Result<()> {
        let run = self.qdrant_callback_run(
            "ensure_collection",
            serde_json::json!({
                "vector_size": vector_size,
                "distance": distance,
            }),
        )?;
        let result: Result<bool> = async {
            if self.collection_exists_inner(Some(&run)).await? {
                return Ok(false);
            }

            self.create_collection_inner(vector_size, distance, Some(&run))
                .await?;
            Ok(true)
        }
        .await;
        finish_qdrant_callback_run(
            &run,
            &result,
            |created| serde_json::json!({ "created": created }),
        )?;

        result.map(|_created| ())
    }

    /// Delete the configured collection.
    pub async fn delete_collection(&self) -> Result<()> {
        let run = self.qdrant_callback_run("delete_collection", serde_json::json!({}))?;
        let result: Result<()> = async {
            let url = self.endpoint(&format!("collections/{}", self.config.collection_name));
            let response = self.request(self.client.delete(url)).send().await?;
            if !response.status().is_success() {
                return Err(qdrant_error(response).await);
            }

            Ok(())
        }
        .await;
        finish_qdrant_callback_run(&run, &result, |_| serde_json::json!({ "ok": true }))?;
        result
    }

    /// Create a payload index for a field.
    pub async fn create_payload_index(
        &self,
        field_name: impl Into<String>,
        field_schema: QdrantPayloadFieldSchema,
    ) -> Result<()> {
        let field_name = field_name.into();
        let run = self.qdrant_callback_run(
            "create_payload_index",
            serde_json::json!({ "field_name": field_name }),
        )?;
        let result: Result<()> = async {
            let field_name = required(Some(field_name), "Qdrant payload field name")?;
            let request = QdrantCreatePayloadIndexRequest {
                field_name,
                field_schema,
            };
            let url = self.endpoint(&format!(
                "collections/{}/index",
                self.config.collection_name
            ));
            let response = self
                .request(self.client.put(url))
                .json(&request)
                .send()
                .await?;
            if !response.status().is_success() {
                return Err(qdrant_error(response).await);
            }

            Ok(())
        }
        .await;
        finish_qdrant_callback_run(&run, &result, |_| serde_json::json!({ "ok": true }))?;
        result
    }

    /// Delete a payload index for a field.
    pub async fn delete_payload_index(&self, field_name: impl AsRef<str>) -> Result<()> {
        let field_name = field_name.as_ref().to_string();
        let run = self.qdrant_callback_run(
            "delete_payload_index",
            serde_json::json!({ "field_name": field_name }),
        )?;
        let result: Result<()> = async {
            let field_name = required(Some(field_name), "Qdrant payload field name")?;
            let field_name = encode_path_segment(&field_name);
            let url = self.endpoint(&format!(
                "collections/{}/index/{field_name}",
                self.config.collection_name
            ));
            let response = self.request(self.client.delete(url)).send().await?;
            if !response.status().is_success() {
                return Err(qdrant_error(response).await);
            }

            Ok(())
        }
        .await;
        finish_qdrant_callback_run(&run, &result, |_| serde_json::json!({ "ok": true }))?;
        result
    }

    /// Search with a metadata equality filter or raw Qdrant filter JSON.
    pub async fn similarity_search_with_filter(
        &self,
        query: String,
        limit: usize,
        metadata_filter: serde_json::Value,
    ) -> Result<Vec<Document>> {
        Ok(self
            .similarity_search_with_score_and_filter(query, limit, metadata_filter)
            .await?
            .into_iter()
            .map(|result| result.document)
            .collect())
    }

    /// Search with scores and a metadata equality filter or raw Qdrant filter JSON.
    pub async fn similarity_search_with_score_and_filter(
        &self,
        query: String,
        limit: usize,
        metadata_filter: serde_json::Value,
    ) -> Result<Vec<SimilaritySearchResult>> {
        let filter = metadata_filter_to_qdrant_filter(metadata_filter)?;
        self.similarity_search_with_score_inner(query, limit, filter)
            .await
    }

    /// Run a typed advanced query composition against Qdrant's `/points/query` endpoint.
    pub async fn query_points(
        &self,
        query: QdrantAdvancedQuery,
    ) -> Result<Vec<SimilaritySearchResult>> {
        self.query_points_request("query_points", &query).await
    }

    /// Run a raw Qdrant `/points/query` request.
    pub async fn query_points_raw(
        &self,
        request: serde_json::Value,
    ) -> Result<Vec<SimilaritySearchResult>> {
        if !request.is_object() {
            return Err(LangChainError::VectorStore(
                "Qdrant raw query request must be a JSON object".to_string(),
            ));
        }

        self.query_points_request("query_points_raw", &request)
            .await
    }

    /// Run multiple typed advanced query compositions with Qdrant's batch Query API.
    pub async fn query_points_batch(
        &self,
        searches: Vec<QdrantAdvancedQuery>,
    ) -> Result<Vec<Vec<SimilaritySearchResult>>> {
        if searches.is_empty() {
            return Ok(Vec::new());
        }

        self.query_points_batch_request("query_points_batch", &QdrantBatchQueryRequest { searches })
            .await
    }

    /// Run a raw Qdrant `/points/query/batch` request.
    pub async fn query_points_batch_raw(
        &self,
        request: serde_json::Value,
    ) -> Result<Vec<Vec<SimilaritySearchResult>>> {
        if !request.is_object() {
            return Err(LangChainError::VectorStore(
                "Qdrant raw batch query request must be a JSON object".to_string(),
            ));
        }

        self.query_points_batch_request("query_points_batch_raw", &request)
            .await
    }
}

impl QdrantVectorStoreBuilder {
    /// Set the Qdrant base URL.
    pub fn base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }

    /// Load the base URL from an environment variable.
    pub fn base_url_from_env(mut self, name: impl AsRef<str>) -> Self {
        if let Ok(value) = std::env::var(name.as_ref()) {
            self.base_url = Some(value);
        }
        self
    }

    /// Set the collection name.
    pub fn collection_name(mut self, collection_name: impl Into<String>) -> Self {
        self.collection_name = Some(collection_name.into());
        self
    }

    /// Load the collection name from an environment variable.
    pub fn collection_name_from_env(mut self, name: impl AsRef<str>) -> Self {
        if let Ok(value) = std::env::var(name.as_ref()) {
            self.collection_name = Some(value);
        }
        self
    }

    /// Set an optional Qdrant API key.
    pub fn api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    /// Load the API key from an environment variable when present.
    pub fn api_key_from_env(mut self, name: impl AsRef<str>) -> Self {
        if let Ok(value) = std::env::var(name.as_ref()) {
            self.api_key = Some(value);
        }
        self
    }

    /// Set timeout in milliseconds.
    pub fn timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = Some(timeout_ms);
        self
    }

    /// Use an existing reqwest client.
    pub fn client(mut self, client: reqwest::Client) -> Self {
        self.client = Some(client);
        self
    }

    /// Configure callbacks emitted by Qdrant provider operations.
    pub fn callback_manager(mut self, callbacks: CallbackManager) -> Self {
        self.callbacks = callbacks;
        self
    }

    /// Configure the embedding model used for ingestion and query vectors.
    pub fn embeddings<E>(mut self, embeddings: E) -> Self
    where
        E: Embeddings + 'static,
    {
        self.embeddings = Some(Arc::new(embeddings));
        self
    }

    /// Build the vector store client.
    pub fn build(self) -> Result<QdrantVectorStore> {
        Ok(QdrantVectorStore {
            client: self.client.unwrap_or_default(),
            config: QdrantConfig {
                base_url: required(self.base_url, "Qdrant base URL")?,
                collection_name: required(self.collection_name, "Qdrant collection name")?,
                api_key: self.api_key.filter(|value| !value.trim().is_empty()),
                timeout_ms: self.timeout_ms,
                callbacks: self.callbacks,
            },
            embeddings: self.embeddings,
        })
    }
}

impl VectorStore for QdrantVectorStore {
    async fn add_documents(&self, documents: Vec<Document>) -> Result<Vec<String>> {
        self.add_documents_inner(documents).await
    }

    async fn similarity_search(&self, query: String, limit: usize) -> Result<Vec<Document>> {
        Ok(self
            .similarity_search_with_score_inner(query, limit, None)
            .await?
            .into_iter()
            .map(|result| result.document)
            .collect())
    }

    async fn similarity_search_with_score(
        &self,
        query: String,
        limit: usize,
    ) -> Result<Vec<SimilaritySearchResult>> {
        self.similarity_search_with_score_inner(query, limit, None)
            .await
    }
}

impl QdrantVectorStore {
    async fn add_documents_inner(&self, documents: Vec<Document>) -> Result<Vec<String>> {
        let input_count = documents.len();
        let run = self.qdrant_callback_run(
            "add_documents",
            serde_json::json!({ "input_count": input_count }),
        )?;
        let result: Result<Vec<String>> = async {
            let embeddings = self.embeddings()?;
            let texts = documents
                .iter()
                .map(|document| document.page_content.clone())
                .collect::<Vec<_>>();
            let vectors = embeddings.embed_documents_boxed(texts).await?;

            if vectors.len() != documents.len() {
                return Err(LangChainError::VectorStore(
                    "embedding count did not match document count".to_string(),
                ));
            }

            let mut ids = Vec::with_capacity(documents.len());
            let points = documents
                .into_iter()
                .zip(vectors)
                .map(|(document, vector)| {
                    let id = Uuid::new_v4().to_string();
                    ids.push(id.clone());
                    QdrantPoint {
                        id,
                        vector,
                        payload: QdrantPayload::from(document),
                    }
                })
                .collect::<Vec<_>>();
            let request = QdrantUpsertRequest { points };
            let url = self.endpoint(&format!(
                "collections/{}/points?wait=true",
                self.config.collection_name
            ));
            let response = self
                .request(self.client.put(url))
                .json(&request)
                .send()
                .await?;
            if !response.status().is_success() {
                return Err(qdrant_error(response).await);
            }

            Ok(ids)
        }
        .await;
        finish_qdrant_callback_run(
            &run,
            &result,
            |ids| serde_json::json!({ "ids_count": ids.len() }),
        )?;
        result
    }

    async fn similarity_search_with_score_inner(
        &self,
        query: String,
        limit: usize,
        filter: Option<serde_json::Value>,
    ) -> Result<Vec<SimilaritySearchResult>> {
        let run = self.qdrant_callback_run(
            "similarity_search",
            serde_json::json!({
                "limit": limit,
                "has_filter": filter.is_some(),
            }),
        )?;
        let result: Result<Vec<SimilaritySearchResult>> = async {
            if limit == 0 {
                return Ok(Vec::new());
            }

            let embeddings = self.embeddings()?;
            let vector = embeddings.embed_query_boxed(query).await?;
            let request = QdrantSearchRequest {
                query: vector,
                limit,
                with_payload: true,
                filter,
            };
            self.query_points_request_without_callbacks(&request).await
        }
        .await;
        finish_qdrant_callback_run(
            &run,
            &result,
            |results| serde_json::json!({ "result_count": results.len() }),
        )?;
        result
    }

    async fn query_points_request<T>(
        &self,
        operation: &'static str,
        request: &T,
    ) -> Result<Vec<SimilaritySearchResult>>
    where
        T: Serialize + ?Sized,
    {
        let run = self.qdrant_callback_run(operation, serde_json::json!({}))?;
        let result = self.query_points_request_without_callbacks(request).await;
        finish_qdrant_callback_run(
            &run,
            &result,
            |results| serde_json::json!({ "result_count": results.len() }),
        )?;
        result
    }

    async fn query_points_request_without_callbacks<T>(
        &self,
        request: &T,
    ) -> Result<Vec<SimilaritySearchResult>>
    where
        T: Serialize + ?Sized,
    {
        let url = self.endpoint(&format!(
            "collections/{}/points/query",
            self.config.collection_name
        ));
        let response = self
            .request(self.client.post(url))
            .json(&request)
            .send()
            .await?;
        if !response.status().is_success() {
            return Err(qdrant_error(response).await);
        }

        let response = response.json::<QdrantQueryResponse>().await?;
        qdrant_query_result_to_similarity_results(response.result)
    }

    async fn query_points_batch_request<T>(
        &self,
        operation: &'static str,
        request: &T,
    ) -> Result<Vec<Vec<SimilaritySearchResult>>>
    where
        T: Serialize + ?Sized,
    {
        let run = self.qdrant_callback_run(operation, serde_json::json!({}))?;
        let result = self
            .query_points_batch_request_without_callbacks(request)
            .await;
        finish_qdrant_callback_run(&run, &result, |groups| {
            serde_json::json!({
                "group_count": groups.len(),
                "result_count": groups.iter().map(Vec::len).sum::<usize>(),
            })
        })?;
        result
    }

    async fn query_points_batch_request_without_callbacks<T>(
        &self,
        request: &T,
    ) -> Result<Vec<Vec<SimilaritySearchResult>>>
    where
        T: Serialize + ?Sized,
    {
        let url = self.endpoint(&format!(
            "collections/{}/points/query/batch",
            self.config.collection_name
        ));
        let response = self
            .request(self.client.post(url))
            .json(&request)
            .send()
            .await?;
        if !response.status().is_success() {
            return Err(qdrant_error(response).await);
        }

        let response = response.json::<QdrantBatchQueryResponse>().await?;
        response
            .result
            .into_iter()
            .map(qdrant_query_result_to_similarity_results)
            .collect()
    }

    fn embeddings(&self) -> Result<&dyn DynQdrantEmbeddings> {
        self.embeddings.as_deref().ok_or_else(|| {
            LangChainError::VectorStore("Qdrant embeddings are required".to_string())
        })
    }

    fn endpoint(&self, path: &str) -> String {
        format!("{}/{}", self.config.base_url.trim_end_matches('/'), path)
    }

    fn request(&self, builder: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        let mut builder = builder;
        if let Some(api_key) = &self.config.api_key {
            builder = builder.header("api-key", api_key);
        }
        if let Some(timeout_ms) = self.config.timeout_ms {
            builder = builder.timeout(Duration::from_millis(timeout_ms));
        }
        builder
    }

    fn qdrant_callback_run(
        &self,
        operation: &'static str,
        payload: serde_json::Value,
    ) -> Result<CallbackRun> {
        self.qdrant_callback_run_with_parent(None, operation, payload)
    }

    fn qdrant_callback_run_with_parent(
        &self,
        parent: Option<&CallbackRun>,
        operation: &'static str,
        payload: serde_json::Value,
    ) -> Result<CallbackRun> {
        let mut metadata = serde_json::Map::new();
        metadata.insert("provider".to_string(), serde_json::json!("qdrant"));
        metadata.insert(
            "collection".to_string(),
            serde_json::json!(self.config.collection_name),
        );
        metadata.insert("operation".to_string(), serde_json::json!(operation));
        let run_name = Some(format!("qdrant.{operation}"));
        match parent {
            Some(parent) => parent.start_child_run(run_name, Vec::new(), metadata, Some(payload)),
            None => self
                .config
                .callbacks
                .start_run(run_name, Vec::new(), metadata, Some(payload)),
        }
    }
}

fn finish_qdrant_callback_run<T>(
    run: &CallbackRun,
    result: &Result<T>,
    payload: impl FnOnce(&T) -> serde_json::Value,
) -> Result<()> {
    match result {
        Ok(output) => run.end(payload(output)),
        Err(error) => run.error(error.to_string()),
    }
}

#[derive(Serialize)]
struct QdrantCreateCollectionRequest {
    vectors: QdrantVectorParams,
}

#[derive(Serialize)]
struct QdrantVectorParams {
    size: usize,
    distance: QdrantDistance,
}

#[derive(Serialize)]
struct QdrantCreatePayloadIndexRequest {
    field_name: String,
    field_schema: QdrantPayloadFieldSchema,
}

#[derive(Serialize)]
struct QdrantUpsertRequest {
    points: Vec<QdrantPoint>,
}

#[derive(Serialize)]
struct QdrantPoint {
    id: String,
    vector: Vec<f32>,
    payload: QdrantPayload,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct QdrantPayload {
    page_content: String,
    metadata: serde_json::Map<String, serde_json::Value>,
}

impl From<Document> for QdrantPayload {
    fn from(value: Document) -> Self {
        Self {
            page_content: value.page_content,
            metadata: value.metadata,
        }
    }
}

impl From<QdrantPayload> for Document {
    fn from(value: QdrantPayload) -> Self {
        Self {
            page_content: value.page_content,
            metadata: value.metadata,
        }
    }
}

#[derive(Serialize)]
struct QdrantSearchRequest {
    query: Vec<f32>,
    limit: usize,
    with_payload: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    filter: Option<serde_json::Value>,
}

#[derive(Serialize)]
struct QdrantBatchQueryRequest {
    searches: Vec<QdrantAdvancedQuery>,
}

#[derive(Deserialize)]
struct QdrantQueryResponse {
    result: QdrantQueryResult,
}

#[derive(Deserialize)]
struct QdrantBatchQueryResponse {
    result: Vec<QdrantQueryResult>,
}

#[derive(Deserialize)]
struct QdrantQueryResult {
    points: Vec<QdrantSearchPoint>,
}

#[derive(Deserialize)]
struct QdrantSearchPoint {
    id: serde_json::Value,
    score: Option<f32>,
    payload: Option<QdrantPayload>,
}

impl TryFrom<QdrantSearchPoint> for SimilaritySearchResult {
    type Error = LangChainError;

    fn try_from(value: QdrantSearchPoint) -> Result<Self> {
        let Some(payload) = value.payload else {
            return Err(LangChainError::VectorStore(
                "Qdrant search result did not include payload".to_string(),
            ));
        };

        Ok(Self {
            id: qdrant_id_to_string(value.id),
            document: Document::from(payload),
            score: value.score,
        })
    }
}

fn qdrant_query_result_to_similarity_results(
    result: QdrantQueryResult,
) -> Result<Vec<SimilaritySearchResult>> {
    result
        .points
        .into_iter()
        .map(SimilaritySearchResult::try_from)
        .collect()
}

fn strings_to_vec<I, S>(values: I) -> Vec<String>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    values.into_iter().map(Into::into).collect()
}

fn formula_values(formulas: Vec<QdrantFormula>) -> Vec<serde_json::Value> {
    formulas.into_iter().map(|formula| formula.value).collect()
}

async fn qdrant_error(response: reqwest::Response) -> LangChainError {
    let status = response.status();
    match response.text().await {
        Ok(body) => LangChainError::VectorStore(format!("Qdrant API error {status}: {body}")),
        Err(error) => LangChainError::Http(error),
    }
}

fn qdrant_id_to_string(value: serde_json::Value) -> Option<String> {
    match value {
        serde_json::Value::String(value) => Some(value),
        serde_json::Value::Number(value) => Some(value.to_string()),
        _ => None,
    }
}

fn metadata_filter_to_qdrant_filter(
    filter: serde_json::Value,
) -> Result<Option<serde_json::Value>> {
    let serde_json::Value::Object(map) = filter else {
        return Ok(None);
    };
    if map.is_empty() {
        return Ok(None);
    }
    if map.contains_key("must") || map.contains_key("should") || map.contains_key("must_not") {
        return Ok(Some(serde_json::Value::Object(map)));
    }

    let mut conditions = Vec::new();
    flatten_metadata_filter("metadata", &serde_json::Value::Object(map), &mut conditions)?;
    if conditions.is_empty() {
        return Ok(None);
    }

    Ok(Some(serde_json::json!({ "must": conditions })))
}

fn flatten_metadata_filter(
    prefix: &str,
    value: &serde_json::Value,
    conditions: &mut Vec<serde_json::Value>,
) -> Result<()> {
    let serde_json::Value::Object(map) = value else {
        return Err(LangChainError::VectorStore(
            "Qdrant metadata filter must be a JSON object".to_string(),
        ));
    };

    for (key, value) in map {
        let field = format!("{prefix}.{key}");
        match value {
            serde_json::Value::Object(_) => flatten_metadata_filter(&field, value, conditions)?,
            serde_json::Value::Array(values) => {
                if values.iter().all(is_supported_filter_scalar) {
                    conditions.push(serde_json::json!({
                        "key": field,
                        "match": { "any": values }
                    }));
                } else {
                    return Err(LangChainError::VectorStore(format!(
                        "Qdrant metadata filter array for {field} must contain scalar values"
                    )));
                }
            }
            serde_json::Value::Null => {
                return Err(LangChainError::VectorStore(format!(
                    "Qdrant metadata filter value for {field} must not be null"
                )));
            }
            _ => conditions.push(serde_json::json!({
                "key": field,
                "match": { "value": value }
            })),
        }
    }

    Ok(())
}

fn is_supported_filter_scalar(value: &serde_json::Value) -> bool {
    matches!(
        value,
        serde_json::Value::String(_) | serde_json::Value::Number(_) | serde_json::Value::Bool(_)
    )
}

fn encode_path_segment(value: &str) -> String {
    url::form_urlencoded::byte_serialize(value.as_bytes()).collect()
}

fn required(value: Option<String>, label: &str) -> Result<String> {
    let Some(value) = value else {
        return Err(LangChainError::Config(format!("{label} is required")));
    };
    let value = value.trim();
    if value.is_empty() {
        return Err(LangChainError::Config(format!("{label} is required")));
    }
    Ok(value.to_string())
}

#[cfg(test)]
mod tests {
    use super::QdrantVectorStore;

    #[test]
    fn builder_validates_required_config() {
        assert!(QdrantVectorStore::builder().build().is_err());
    }

    #[test]
    fn builder_accepts_explicit_config() -> langchain_core::Result<()> {
        let store = QdrantVectorStore::builder()
            .base_url("http://localhost:6333")
            .collection_name("documents")
            .api_key("test-key")
            .timeout_ms(500)
            .build()?;

        assert_eq!(store.base_url(), "http://localhost:6333");
        assert_eq!(store.collection_name(), "documents");
        assert!(store.has_api_key());
        assert!(!store.has_embeddings());
        assert!(store.timeout().is_some());
        Ok(())
    }
}
