# langchain-qdrant

Qdrant vector store integration for langchain-rs.

This crate provides typed configuration, builder validation, reusable HTTP
client ownership, embedding injection, and `VectorStore` trait integration for
Qdrant HTTP point upsert and similarity search.

Environment variables can be loaded by the builder for base URL, collection
name, and optional API key.

## APIs

- `QdrantVectorStore`
- `QdrantPayloadFieldSchema`
- builder-based configuration
- optional `api-key` header configuration
- embedding model injection through any `langchain_core::models::embeddings::Embeddings`
- collection lifecycle helpers: `create_collection`, `collection_exists`,
  `ensure_collection`, and `delete_collection`
- payload index helpers: `create_payload_index` and `delete_payload_index`
- `VectorStore::add_documents`
- `VectorStore::similarity_search`
- `VectorStore::similarity_search_with_score`
- metadata equality filters mapped to Qdrant `filter.must` clauses
- similarity search uses Qdrant's `/points/query` endpoint
- typed advanced query compositions with `QdrantAdvancedQuery`,
  `QdrantPrefetch`, `QdrantQuery`, `QdrantFusion`, `QdrantSample`, and
  `QdrantRecommendExample`
- typed helpers for dense vectors, sparse vectors, multi-vectors, point-id
  queries, nested prefetches, fusion, parameterized RRF, recommendation,
  sampling, formula, and MMR query expressions
- typed specialized query options for search params, quantization params,
  payload selectors, vector selectors, lookup-from, and common formula
  expressions
- raw `/points/query` escape hatch through `query_points_raw`
- typed and raw `/points/query/batch` helpers through `query_points_batch` and
  `query_points_batch_raw`
- callback emission for collection, payload index, ingestion, similarity search,
  and Query API operations

## Example

```rust
use langchain_core::{documents::Document, models::mock::MockEmbeddings, vectorstores::VectorStore};
use langchain_qdrant::{QdrantDistance, QdrantPayloadFieldSchema, QdrantVectorStore};

# async fn run() -> langchain_core::Result<()> {
let store = QdrantVectorStore::builder()
    .base_url("http://localhost:6333")
    .collection_name("documents")
    .embeddings(MockEmbeddings::new(8)?)
    .build()?;

store.ensure_collection(8, QdrantDistance::Cosine).await?;
store
    .create_payload_index("metadata.source", QdrantPayloadFieldSchema::keyword())
    .await?;
let ids = store
    .add_documents(vec![Document::new("Rust async with Tokio")
        .with_metadata_value("source", serde_json::json!("docs"))])
    .await?;
let documents = store
    .similarity_search_with_filter(
        "Rust".to_string(),
        1,
        serde_json::json!({"source": "docs"}),
    )
    .await?;
# Ok(())
# }
```

## Callbacks

Configure a `CallbackManager` on `QdrantVectorStore::builder()` with
`callback_manager`. Provider operations emit start/end/error events with
metadata for provider, collection, and operation. Payloads summarize counts and
operation status without recording API keys or raw vectors.
`ensure_collection` emits a parent run, with `collection_exists` and
`create_collection` emitted as child runs when creation is needed.

Hybrid query compositions can be built without an embedding model when vectors
are supplied directly:

```rust
use langchain_qdrant::{QdrantAdvancedQuery, QdrantFusion, QdrantPrefetch, QdrantVectorStore};

# async fn run() -> langchain_core::Result<()> {
let store = QdrantVectorStore::builder()
    .base_url("http://localhost:6333")
    .collection_name("documents")
    .build()?;
let query = QdrantAdvancedQuery::fusion(QdrantFusion::Rrf)
    .with_prefetch(
        QdrantPrefetch::vector(vec![0.1, 0.2, 0.3, 0.4])
            .using("dense")
            .with_limit(20),
    )
    .with_limit(5);

let results = store.query_points(query).await?;
# Ok(())
# }
```

Batch query requests use the same typed query object and return one result list
per search:

```rust
use langchain_qdrant::{QdrantAdvancedQuery, QdrantQuery, QdrantSample, QdrantVectorStore};

# async fn run() -> langchain_core::Result<()> {
let store = QdrantVectorStore::builder()
    .base_url("http://localhost:6333")
    .collection_name("documents")
    .build()?;
let results = store
    .query_points_batch(vec![
        QdrantAdvancedQuery::new(QdrantQuery::vector(vec![0.5, 0.25])).with_limit(3),
        QdrantAdvancedQuery::new(QdrantQuery::sample(QdrantSample::Random)).with_limit(1),
    ])
    .await?;
# let _ = results;
# Ok(())
# }
```

Additional Query API variants are available as typed query expressions:

```rust
use langchain_qdrant::{
    QdrantAdvancedQuery, QdrantPrefetch, QdrantQuery, QdrantRecommendExample,
    QdrantSample, QdrantVectorStore,
};

# async fn run() -> langchain_core::Result<()> {
let store = QdrantVectorStore::builder()
    .base_url("http://localhost:6333")
    .collection_name("documents")
    .build()?;
let sparse = QdrantQuery::sparse_vector(vec![1, 5], vec![0.25, 0.5])?;
let query = QdrantAdvancedQuery::new(QdrantQuery::formula(
    serde_json::json!({"sum": ["$score", 0.5]}),
))
.with_prefetch(
    QdrantPrefetch::new(QdrantQuery::rrf(32))
        .with_prefetch(QdrantPrefetch::new(sparse).using("sparse")),
)
.with_limit(5);

let results = store.query_points(query).await?;

let recommend = QdrantQuery::recommend(
    vec![
        QdrantRecommendExample::point_id("seed-point"),
        QdrantRecommendExample::vector(vec![0.5, 0.25]),
    ],
    Vec::<QdrantRecommendExample>::new(),
);
let sample = QdrantQuery::sample(QdrantSample::Random);
# let _ = (recommend, sample, results);
# Ok(())
# }
```

Specialized query options can be composed without falling back to raw JSON:

```rust
use langchain_qdrant::{
    QdrantAdvancedQuery, QdrantFormula, QdrantGeoPoint, QdrantLookupFrom,
    QdrantPayloadSelector, QdrantQuantizationSearchParams, QdrantQuery,
    QdrantSearchParams, QdrantVectorSelector, QdrantVectorStore,
};

# async fn run() -> langchain_core::Result<()> {
let store = QdrantVectorStore::builder()
    .base_url("http://localhost:6333")
    .collection_name("documents")
    .build()?;
let formula = QdrantFormula::sum(vec![
    QdrantFormula::score(),
    QdrantFormula::gauss_decay(
        QdrantFormula::geo_distance(QdrantGeoPoint::new(52.5, 13.4)?, "metadata.geo"),
        5_000.0,
    )?,
]);
let params = QdrantSearchParams::new()
    .hnsw_ef(128)
    .quantization(QdrantQuantizationSearchParams::new().rescore(true))?;
let results = store
    .query_points(
        QdrantAdvancedQuery::new(QdrantQuery::formula_expr(formula))
            .with_params(params)
            .with_payload_selector(QdrantPayloadSelector::include(["page_content"]))
            .with_vector_selector(QdrantVectorSelector::names(["dense"]))
            .with_lookup_from(QdrantLookupFrom::new("archive").vector("dense"))
            .with_limit(5),
    )
    .await?;
# let _ = results;
# Ok(())
# }
```

The package example is gated by environment variables so it does not call a
network service by default:

```bash
QDRANT_URL=http://localhost:6333 QDRANT_COLLECTION=documents \
  cargo run -p langchain-qdrant --example qdrant_vector_store
```

## Tests

Mock HTTP tests run by default:

```bash
cargo test -p langchain-qdrant
```
