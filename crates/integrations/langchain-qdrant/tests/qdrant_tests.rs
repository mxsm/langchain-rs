use langchain_core::{
    callbacks::{CallbackEventKind, CallbackManager, InMemoryCallbackHandler},
    documents::Document,
    models::mock::MockEmbeddings,
    vectorstores::{SimilaritySearchResult, VectorStore},
};
use langchain_qdrant::{
    QdrantAdvancedQuery, QdrantDistance, QdrantFormula, QdrantFusion, QdrantGeoPoint,
    QdrantLookupFrom, QdrantPayloadFieldSchema, QdrantPayloadSelector, QdrantPrefetch,
    QdrantQuantizationSearchParams, QdrantQuery, QdrantRecommendExample, QdrantSample,
    QdrantSearchParams, QdrantVectorSelector, QdrantVectorStore,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
    sync::oneshot,
};

#[tokio::test]
async fn qdrant_add_documents_sends_upsert_points() -> langchain_core::Result<()> {
    let (base_url, request_receiver) = spawn_capture_server(
        "200 OK",
        r#"{"result":{"status":"completed"},"status":"ok"}"#,
    )
    .await?;
    let store = QdrantVectorStore::builder()
        .base_url(base_url)
        .collection_name("documents")
        .api_key("test-key")
        .embeddings(MockEmbeddings::new(4)?)
        .build()?;
    let mut metadata = serde_json::Map::new();
    metadata.insert("source".to_string(), serde_json::json!("unit-test"));

    let ids = store
        .add_documents(vec![
            Document::with_metadata("rust tokio", metadata.clone()),
            Document::with_metadata("langchain qdrant", metadata),
        ])
        .await?;
    let request = receive_request(request_receiver).await?;
    let body: serde_json::Value = serde_json::from_str(&request.body)?;

    assert_eq!(ids.len(), 2);
    assert!(
        request
            .request_line
            .starts_with("PUT /collections/documents/points?wait=true ")
    );
    assert_eq!(
        request.headers.get("api-key").map(String::as_str),
        Some("test-key")
    );
    assert_eq!(
        body.pointer("/points")
            .and_then(serde_json::Value::as_array)
            .map(Vec::len),
        Some(2)
    );
    assert_eq!(
        body.pointer("/points/0/id"),
        Some(&serde_json::json!(ids[0]))
    );
    assert_eq!(
        body.pointer("/points/0/vector")
            .and_then(serde_json::Value::as_array)
            .map(Vec::len),
        Some(4)
    );
    assert_eq!(
        body.pointer("/points/0/payload/page_content"),
        Some(&serde_json::json!("rust tokio"))
    );
    assert_eq!(
        body.pointer("/points/0/payload/metadata/source"),
        Some(&serde_json::json!("unit-test"))
    );
    Ok(())
}

#[tokio::test]
async fn qdrant_add_documents_emits_callbacks() -> langchain_core::Result<()> {
    let handler = InMemoryCallbackHandler::new();
    let (base_url, _request_receiver) = spawn_capture_server(
        "200 OK",
        r#"{"result":{"status":"completed"},"status":"ok"}"#,
    )
    .await?;
    let store = QdrantVectorStore::builder()
        .base_url(base_url)
        .collection_name("documents")
        .embeddings(MockEmbeddings::new(4)?)
        .callback_manager(CallbackManager::new().with_handler(handler.clone()))
        .build()?;

    let ids = store
        .add_documents(vec![Document::new("rust tokio")])
        .await?;
    let events = handler.events()?;

    assert_eq!(ids.len(), 1);
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].kind, CallbackEventKind::Start);
    assert_eq!(events[1].kind, CallbackEventKind::End);
    assert_eq!(events[0].run_name.as_deref(), Some("qdrant.add_documents"));
    assert_eq!(
        events[0].metadata.get("provider"),
        Some(&serde_json::json!("qdrant"))
    );
    assert_eq!(
        events[0].metadata.get("operation"),
        Some(&serde_json::json!("add_documents"))
    );
    assert_eq!(
        events[1].payload,
        Some(serde_json::json!({ "ids_count": 1 }))
    );
    Ok(())
}

#[tokio::test]
async fn qdrant_similarity_search_parses_results() -> langchain_core::Result<()> {
    let (base_url, request_receiver) = spawn_capture_server(
        "200 OK",
        r#"{"result":{"points":[{"id":"point-1","score":0.91,"payload":{"page_content":"rust tokio","metadata":{"source":"qdrant"}}}]},"status":"ok"}"#,
    )
    .await?;
    let store = QdrantVectorStore::builder()
        .base_url(base_url)
        .collection_name("documents")
        .embeddings(MockEmbeddings::new(4)?)
        .build()?;

    let results = store
        .similarity_search_with_score("rust".to_string(), 3)
        .await?;
    let request = receive_request(request_receiver).await?;
    let body: serde_json::Value = serde_json::from_str(&request.body)?;

    assert!(
        request
            .request_line
            .starts_with("POST /collections/documents/points/query ")
    );
    assert_eq!(body.pointer("/limit"), Some(&serde_json::json!(3)));
    assert_eq!(
        body.pointer("/with_payload"),
        Some(&serde_json::json!(true))
    );
    assert_eq!(
        body.pointer("/query")
            .and_then(serde_json::Value::as_array)
            .map(Vec::len),
        Some(4)
    );
    assert_eq!(
        results,
        vec![SimilaritySearchResult {
            id: Some("point-1".to_string()),
            document: Document::new("rust tokio")
                .with_metadata_value("source", serde_json::json!("qdrant")),
            score: Some(0.91),
        }]
    );
    Ok(())
}

#[tokio::test]
async fn qdrant_advanced_query_sends_prefetch_fusion() -> langchain_core::Result<()> {
    let (base_url, request_receiver) = spawn_capture_server(
        "200 OK",
        r#"{"result":{"points":[{"id":"point-1","score":0.84,"payload":{"page_content":"hybrid rust","metadata":{"source":"docs"}}}]},"status":"ok"}"#,
    )
    .await?;
    let store = QdrantVectorStore::builder()
        .base_url(base_url)
        .collection_name("documents")
        .build()?;
    let prefetch = QdrantPrefetch::vector(vec![0.1, 0.2, 0.3, 0.4])
        .using("dense")
        .with_limit(20)
        .with_filter(serde_json::json!({"source": "docs"}))?;
    let query = QdrantAdvancedQuery::fusion(QdrantFusion::Rrf)
        .with_prefetch(prefetch)
        .with_limit(3);

    let results = store.query_points(query).await?;
    let request = receive_request(request_receiver).await?;
    let body: serde_json::Value = serde_json::from_str(&request.body)?;

    assert!(
        request
            .request_line
            .starts_with("POST /collections/documents/points/query ")
    );
    assert_eq!(
        body.pointer("/query/fusion"),
        Some(&serde_json::json!("rrf"))
    );
    assert_eq!(body.pointer("/limit"), Some(&serde_json::json!(3)));
    assert_eq!(
        body.pointer("/with_payload"),
        Some(&serde_json::json!(true))
    );
    assert_eq!(
        body.pointer("/prefetch/0/query")
            .and_then(serde_json::Value::as_array)
            .map(Vec::len),
        Some(4)
    );
    assert_eq!(
        body.pointer("/prefetch/0/using"),
        Some(&serde_json::json!("dense"))
    );
    assert_eq!(
        body.pointer("/prefetch/0/filter/must/0/key"),
        Some(&serde_json::json!("metadata.source"))
    );
    assert_eq!(
        body.pointer("/prefetch/0/filter/must/0/match/value"),
        Some(&serde_json::json!("docs"))
    );
    assert_eq!(results.len(), 1);
    let Some(first_result) = results.first() else {
        return Err(langchain_core::LangChainError::Other(
            "advanced query should return one result".to_string(),
        ));
    };
    assert_eq!(first_result.score, Some(0.84));
    Ok(())
}

#[tokio::test]
async fn qdrant_advanced_query_raw_passes_request_body() -> langchain_core::Result<()> {
    let (base_url, request_receiver) = spawn_capture_server(
        "200 OK",
        r#"{"result":{"points":[{"id":42,"score":0.77,"payload":{"page_content":"dbsf hybrid","metadata":{}}}]},"status":"ok"}"#,
    )
    .await?;
    let store = QdrantVectorStore::builder()
        .base_url(base_url)
        .collection_name("documents")
        .build()?;
    let request_body = serde_json::json!({
        "prefetch": [
            {"query": [0.3, 0.2], "using": "dense", "limit": 10}
        ],
        "query": {"fusion": "dbsf"},
        "limit": 2,
        "with_payload": true
    });

    let results = store.query_points_raw(request_body.clone()).await?;
    let request = receive_request(request_receiver).await?;
    let body: serde_json::Value = serde_json::from_str(&request.body)?;

    assert_eq!(body, request_body);
    let Some(first_result) = results.first() else {
        return Err(langchain_core::LangChainError::Other(
            "raw advanced query should return one result".to_string(),
        ));
    };
    assert_eq!(first_result.id.as_deref(), Some("42"));
    assert_eq!(first_result.document.page_content, "dbsf hybrid");
    Ok(())
}

#[tokio::test]
async fn qdrant_batch_query_sends_searches_and_parses_results() -> langchain_core::Result<()> {
    let (base_url, request_receiver) = spawn_capture_server(
        "200 OK",
        r#"{"result":[{"points":[{"id":"dense-1","score":0.8,"payload":{"page_content":"dense match","metadata":{"kind":"dense"}}}]},{"points":[{"id":"sample-1","score":null,"payload":{"page_content":"sample match","metadata":{"kind":"sample"}}}]}],"status":"ok"}"#,
    )
    .await?;
    let store = QdrantVectorStore::builder()
        .base_url(base_url)
        .collection_name("documents")
        .build()?;
    let searches = vec![
        QdrantAdvancedQuery::new(QdrantQuery::vector(vec![0.5, 0.25]))
            .using("dense")
            .with_limit(2),
        QdrantAdvancedQuery::new(QdrantQuery::sample(QdrantSample::Random)).with_limit(1),
    ];

    let results = store.query_points_batch(searches).await?;
    let request = receive_request(request_receiver).await?;
    let body: serde_json::Value = serde_json::from_str(&request.body)?;

    assert!(
        request
            .request_line
            .starts_with("POST /collections/documents/points/query/batch ")
    );
    assert_eq!(
        body.pointer("/searches")
            .and_then(serde_json::Value::as_array)
            .map(Vec::len),
        Some(2)
    );
    assert_eq!(
        body.pointer("/searches/0/query/1"),
        Some(&serde_json::json!(0.25))
    );
    assert_eq!(
        body.pointer("/searches/0/using"),
        Some(&serde_json::json!("dense"))
    );
    assert_eq!(
        body.pointer("/searches/1/query/sample"),
        Some(&serde_json::json!("random"))
    );
    assert_eq!(results.len(), 2);
    let Some(first_group) = results.first() else {
        return Err(langchain_core::LangChainError::Other(
            "batch query should return the first result group".to_string(),
        ));
    };
    let Some(first_result) = first_group.first() else {
        return Err(langchain_core::LangChainError::Other(
            "batch query first group should contain one result".to_string(),
        ));
    };
    assert_eq!(first_result.document.page_content, "dense match");
    let Some(second_group) = results.get(1) else {
        return Err(langchain_core::LangChainError::Other(
            "batch query should return the second result group".to_string(),
        ));
    };
    let Some(second_result) = second_group.first() else {
        return Err(langchain_core::LangChainError::Other(
            "batch query second group should contain one result".to_string(),
        ));
    };
    assert_eq!(second_result.id.as_deref(), Some("sample-1"));
    assert_eq!(second_result.score, None);
    Ok(())
}

#[tokio::test]
async fn qdrant_batch_query_raw_passes_request_body() -> langchain_core::Result<()> {
    let (base_url, request_receiver) = spawn_capture_server(
        "200 OK",
        r#"{"result":[{"points":[{"id":"raw-1","score":0.66,"payload":{"page_content":"raw batch","metadata":{}}}]}],"status":"ok"}"#,
    )
    .await?;
    let store = QdrantVectorStore::builder()
        .base_url(base_url)
        .collection_name("documents")
        .build()?;
    let request_body = serde_json::json!({
        "searches": [
            {"query": {"sample": "random"}, "limit": 1, "with_payload": true}
        ]
    });

    let results = store.query_points_batch_raw(request_body.clone()).await?;
    let request = receive_request(request_receiver).await?;
    let body: serde_json::Value = serde_json::from_str(&request.body)?;

    assert_eq!(body, request_body);
    let Some(first_group) = results.first() else {
        return Err(langchain_core::LangChainError::Other(
            "raw batch query should return one result group".to_string(),
        ));
    };
    let Some(first_result) = first_group.first() else {
        return Err(langchain_core::LangChainError::Other(
            "raw batch query group should contain one result".to_string(),
        ));
    };
    assert_eq!(first_result.document.page_content, "raw batch");
    Ok(())
}

#[tokio::test]
async fn qdrant_batch_query_validates_empty_and_raw_shape() -> langchain_core::Result<()> {
    let store = QdrantVectorStore::builder()
        .base_url("http://localhost:6333")
        .collection_name("documents")
        .build()?;

    let empty = store.query_points_batch(Vec::new()).await?;
    let error = store
        .query_points_batch_raw(serde_json::json!([]))
        .await
        .err();

    assert!(empty.is_empty());
    assert!(matches!(
        error,
        Some(langchain_core::LangChainError::VectorStore(message))
            if message.contains("raw batch query request")
    ));
    Ok(())
}

#[tokio::test]
async fn qdrant_advanced_query_rejects_raw_non_object() -> langchain_core::Result<()> {
    let store = QdrantVectorStore::builder()
        .base_url("http://localhost:6333")
        .collection_name("documents")
        .build()?;

    let error = store.query_points_raw(serde_json::json!([])).await.err();

    assert!(matches!(
        error,
        Some(langchain_core::LangChainError::VectorStore(message))
            if message.contains("raw query request")
    ));
    Ok(())
}

#[test]
fn qdrant_query_serializes_vector_and_fusion() -> langchain_core::Result<()> {
    let query = QdrantAdvancedQuery::fusion(QdrantFusion::Dbsf)
        .with_prefetch(QdrantPrefetch::new(QdrantQuery::vector(vec![0.5, 0.25])).using("dense"))
        .with_payload(false);
    let value = serde_json::to_value(query)?;

    assert_eq!(
        value.pointer("/query/fusion"),
        Some(&serde_json::json!("dbsf"))
    );
    assert_eq!(
        value.pointer("/prefetch/0/query/1"),
        Some(&serde_json::json!(0.25))
    );
    assert_eq!(
        value.pointer("/with_payload"),
        Some(&serde_json::json!(false))
    );
    Ok(())
}

#[test]
fn qdrant_query_serializes_nested_prefetch_and_query_variants() -> langchain_core::Result<()> {
    let sparse = QdrantQuery::sparse_vector(vec![1, 5], vec![0.25, 0.5])?;
    let nested_prefetch = QdrantPrefetch::new(QdrantQuery::rrf(32))
        .with_prefetch(QdrantPrefetch::new(sparse).using("sparse").with_limit(12))
        .with_limit(6);
    let query = QdrantAdvancedQuery::new(QdrantQuery::formula_with_defaults(
        serde_json::json!({
            "sum": [
                "$score",
                {"mult": [0.5, {"key": "metadata.source", "match": {"value": "docs"}}]}
            ]
        }),
        serde_json::json!({"metadata.source": "unknown"}),
    ))
    .with_prefetch(nested_prefetch)
    .using("dense")
    .with_score_threshold(0.25)
    .with_offset(2)
    .with_limit(4);
    let value = serde_json::to_value(query)?;

    assert_eq!(
        value.pointer("/query/defaults/metadata.source"),
        Some(&serde_json::json!("unknown"))
    );
    assert_eq!(
        value.pointer("/prefetch/0/query/rrf/k"),
        Some(&serde_json::json!(32))
    );
    assert_eq!(
        value.pointer("/prefetch/0/prefetch/0/query/indices/1"),
        Some(&serde_json::json!(5))
    );
    assert_eq!(
        value.pointer("/prefetch/0/prefetch/0/query/values/0"),
        Some(&serde_json::json!(0.25))
    );
    assert_eq!(value.pointer("/using"), Some(&serde_json::json!("dense")));
    assert_eq!(
        value.pointer("/score_threshold"),
        Some(&serde_json::json!(0.25))
    );
    assert_eq!(value.pointer("/offset"), Some(&serde_json::json!(2)));
    Ok(())
}

#[test]
fn qdrant_query_serializes_recommend_sample_and_mmr() -> langchain_core::Result<()> {
    let recommend = serde_json::to_value(QdrantQuery::recommend(
        vec![
            QdrantRecommendExample::point_id("seed-point"),
            QdrantRecommendExample::vector(vec![0.5, 0.25]),
        ],
        vec![QdrantRecommendExample::point_id(7_u64)],
    ))?;
    let sample = serde_json::to_value(QdrantAdvancedQuery::new(QdrantQuery::sample(
        QdrantSample::Random,
    )))?;
    let mmr = serde_json::to_value(QdrantQuery::nearest_mmr(vec![0.5, 0.25], 0.5, 100))?;

    assert_eq!(
        recommend.pointer("/recommend/positive/0"),
        Some(&serde_json::json!("seed-point"))
    );
    assert_eq!(
        recommend.pointer("/recommend/positive/1/1"),
        Some(&serde_json::json!(0.25))
    );
    assert_eq!(
        recommend.pointer("/recommend/negative/0"),
        Some(&serde_json::json!(7))
    );
    assert_eq!(
        sample.pointer("/query/sample"),
        Some(&serde_json::json!("random"))
    );
    assert_eq!(
        mmr.pointer("/mmr/candidates_limit"),
        Some(&serde_json::json!(100))
    );
    assert_eq!(mmr.pointer("/nearest/0"), Some(&serde_json::json!(0.5)));
    Ok(())
}

#[test]
fn qdrant_sparse_vector_validates_shape() {
    let error = QdrantQuery::sparse_vector(vec![1, 2], vec![0.5]).err();

    assert!(matches!(
        error,
        Some(langchain_core::LangChainError::VectorStore(message))
            if message.contains("same length")
    ));
}

#[test]
fn qdrant_query_serializes_specialized_options() -> langchain_core::Result<()> {
    let formula = QdrantFormula::sum(vec![
        QdrantFormula::score(),
        QdrantFormula::mult(vec![
            QdrantFormula::number(0.5)?,
            QdrantFormula::match_any(
                "metadata.tag",
                vec![serde_json::json!("h1"), serde_json::json!("h2")],
            ),
        ]),
        QdrantFormula::gauss_decay(
            QdrantFormula::geo_distance(QdrantGeoPoint::new(52.5, 13.4)?, "metadata.geo"),
            5_000.0,
        )?,
    ]);
    let params = QdrantSearchParams::new()
        .hnsw_ef(128)
        .exact(false)
        .indexed_only(true)
        .quantization(
            QdrantQuantizationSearchParams::new()
                .ignore(false)
                .rescore(true)
                .oversampling(1.5)?,
        )?;
    let query = QdrantAdvancedQuery::new(QdrantQuery::formula_expr(formula))
        .with_params(params)
        .with_payload_selector(QdrantPayloadSelector::include([
            "page_content",
            "metadata.source",
        ]))
        .with_vector_selector(QdrantVectorSelector::names(["dense", "sparse"]))
        .with_lookup_from(QdrantLookupFrom::new("archive").vector("dense"))
        .with_limit(3);
    let value = serde_json::to_value(query)?;

    assert_eq!(
        value.pointer("/params/hnsw_ef"),
        Some(&serde_json::json!(128))
    );
    assert_eq!(
        value.pointer("/params/quantization/oversampling"),
        Some(&serde_json::json!(1.5))
    );
    assert_eq!(
        value.pointer("/with_payload/include/1"),
        Some(&serde_json::json!("metadata.source"))
    );
    assert_eq!(
        value.pointer("/with_vector/0"),
        Some(&serde_json::json!("dense"))
    );
    assert_eq!(
        value.pointer("/lookup_from/collection"),
        Some(&serde_json::json!("archive"))
    );
    assert_eq!(
        value.pointer("/query/formula/sum/1/mult/1/match/any/0"),
        Some(&serde_json::json!("h1"))
    );
    assert_eq!(
        value.pointer("/query/formula/sum/2/gauss_decay/x/geo_distance/origin/lat"),
        Some(&serde_json::json!(52.5))
    );
    Ok(())
}

#[test]
fn qdrant_prefetch_serializes_specialized_options() -> langchain_core::Result<()> {
    let prefetch = QdrantPrefetch::new(QdrantQuery::point_id("seed-point"))
        .with_params(QdrantSearchParams::new().hnsw_ef(64))
        .with_score_threshold(0.75)
        .with_lookup_from(QdrantLookupFrom::new("seed_collection"));
    let value = serde_json::to_value(prefetch)?;

    assert_eq!(
        value.pointer("/query"),
        Some(&serde_json::json!("seed-point"))
    );
    assert_eq!(
        value.pointer("/params/hnsw_ef"),
        Some(&serde_json::json!(64))
    );
    assert_eq!(
        value.pointer("/score_threshold"),
        Some(&serde_json::json!(0.75))
    );
    assert_eq!(
        value.pointer("/lookup_from/collection"),
        Some(&serde_json::json!("seed_collection"))
    );
    Ok(())
}

#[test]
fn qdrant_specialized_options_validate_raw_and_finite_values() {
    let params_error = QdrantSearchParams::raw(serde_json::json!([])).err();
    let formula_error = QdrantFormula::number(f64::NAN).err();
    let geo_error = QdrantGeoPoint::new(f64::INFINITY, 13.4).err();
    let quantization_error = QdrantQuantizationSearchParams::new()
        .oversampling(f32::NAN)
        .err();

    assert!(matches!(
        params_error,
        Some(langchain_core::LangChainError::VectorStore(message))
            if message.contains("search params")
    ));
    assert!(matches!(
        formula_error,
        Some(langchain_core::LangChainError::VectorStore(message))
            if message.contains("formula number")
    ));
    assert!(matches!(
        geo_error,
        Some(langchain_core::LangChainError::VectorStore(message))
            if message.contains("coordinates")
    ));
    assert!(matches!(
        quantization_error,
        Some(langchain_core::LangChainError::VectorStore(message))
            if message.contains("oversampling")
    ));
}

#[tokio::test]
async fn qdrant_create_collection_sends_vector_config() -> langchain_core::Result<()> {
    let (base_url, request_receiver) =
        spawn_capture_server("200 OK", r#"{"result":true,"status":"ok"}"#).await?;
    let store = QdrantVectorStore::builder()
        .base_url(base_url)
        .collection_name("documents")
        .build()?;

    store.create_collection(4, QdrantDistance::Cosine).await?;
    let request = receive_request(request_receiver).await?;
    let body: serde_json::Value = serde_json::from_str(&request.body)?;

    assert!(
        request
            .request_line
            .starts_with("PUT /collections/documents ")
    );
    assert_eq!(body.pointer("/vectors/size"), Some(&serde_json::json!(4)));
    assert_eq!(
        body.pointer("/vectors/distance"),
        Some(&serde_json::json!("Cosine"))
    );
    Ok(())
}

#[tokio::test]
async fn qdrant_collection_exists_returns_false_for_404() -> langchain_core::Result<()> {
    let (base_url, request_receiver) =
        spawn_capture_server("404 Not Found", r#"{"status":"not found"}"#).await?;
    let store = QdrantVectorStore::builder()
        .base_url(base_url)
        .collection_name("documents")
        .build()?;

    let exists = store.collection_exists().await?;
    let request = receive_request(request_receiver).await?;

    assert!(!exists);
    assert!(
        request
            .request_line
            .starts_with("GET /collections/documents ")
    );
    Ok(())
}

#[tokio::test]
async fn qdrant_ensure_collection_emits_parent_child_callbacks() -> langchain_core::Result<()> {
    let handler = InMemoryCallbackHandler::new();
    let (base_url, request_receiver) = spawn_capture_sequence_server(vec![
        ("404 Not Found", r#"{"status":"not found"}"#),
        ("200 OK", r#"{"result":true,"status":"ok"}"#),
    ])
    .await?;
    let store = QdrantVectorStore::builder()
        .base_url(base_url)
        .collection_name("documents")
        .callback_manager(CallbackManager::new().with_handler(handler.clone()))
        .build()?;

    store.ensure_collection(4, QdrantDistance::Cosine).await?;
    let requests = request_receiver.await.map_err(|error| {
        langchain_core::LangChainError::Other(format!(
            "mock sequence server did not send requests: {error}"
        ))
    })?;
    let events = handler.events()?;

    assert_eq!(requests.len(), 2);
    assert!(
        requests[0]
            .request_line
            .starts_with("GET /collections/documents ")
    );
    assert!(
        requests[1]
            .request_line
            .starts_with("PUT /collections/documents ")
    );
    assert_eq!(events.len(), 6);
    assert_eq!(events[0].kind, CallbackEventKind::Start);
    assert_eq!(
        events[0].run_name.as_deref(),
        Some("qdrant.ensure_collection")
    );
    let parent_id = events[0].run_id;
    assert_eq!(events[1].parent_run_id, Some(parent_id));
    assert_eq!(
        events[1].run_name.as_deref(),
        Some("qdrant.collection_exists")
    );
    assert_eq!(events[2].run_id, events[1].run_id);
    assert_eq!(events[2].parent_run_id, Some(parent_id));
    assert_eq!(events[3].parent_run_id, Some(parent_id));
    assert_eq!(
        events[3].run_name.as_deref(),
        Some("qdrant.create_collection")
    );
    assert_eq!(events[4].run_id, events[3].run_id);
    assert_eq!(events[5].run_id, parent_id);
    assert_eq!(
        events[5].payload,
        Some(serde_json::json!({ "created": true }))
    );
    Ok(())
}

#[tokio::test]
async fn qdrant_delete_collection_sends_delete() -> langchain_core::Result<()> {
    let (base_url, request_receiver) =
        spawn_capture_server("200 OK", r#"{"result":true,"status":"ok"}"#).await?;
    let store = QdrantVectorStore::builder()
        .base_url(base_url)
        .collection_name("documents")
        .build()?;

    store.delete_collection().await?;
    let request = receive_request(request_receiver).await?;

    assert!(
        request
            .request_line
            .starts_with("DELETE /collections/documents ")
    );
    Ok(())
}

#[tokio::test]
async fn qdrant_create_payload_index_sends_schema() -> langchain_core::Result<()> {
    let (base_url, request_receiver) =
        spawn_capture_server("200 OK", r#"{"result":true,"status":"ok"}"#).await?;
    let store = QdrantVectorStore::builder()
        .base_url(base_url)
        .collection_name("documents")
        .build()?;

    store
        .create_payload_index("metadata.source", QdrantPayloadFieldSchema::keyword())
        .await?;
    let request = receive_request(request_receiver).await?;
    let body: serde_json::Value = serde_json::from_str(&request.body)?;

    assert!(
        request
            .request_line
            .starts_with("PUT /collections/documents/index ")
    );
    assert_eq!(
        body.pointer("/field_name"),
        Some(&serde_json::json!("metadata.source"))
    );
    assert_eq!(
        body.pointer("/field_schema"),
        Some(&serde_json::json!("keyword"))
    );
    Ok(())
}

#[tokio::test]
async fn qdrant_delete_payload_index_encodes_field_name() -> langchain_core::Result<()> {
    let (base_url, request_receiver) =
        spawn_capture_server("200 OK", r#"{"result":true,"status":"ok"}"#).await?;
    let store = QdrantVectorStore::builder()
        .base_url(base_url)
        .collection_name("documents")
        .build()?;

    store.delete_payload_index("metadata/source").await?;
    let request = receive_request(request_receiver).await?;

    assert!(
        request
            .request_line
            .starts_with("DELETE /collections/documents/index/metadata%2Fsource ")
    );
    Ok(())
}

#[tokio::test]
async fn qdrant_similarity_search_maps_metadata_filter() -> langchain_core::Result<()> {
    let (base_url, request_receiver) = spawn_capture_server(
        "200 OK",
        r#"{"result":{"points":[{"id":"point-1","score":0.91,"payload":{"page_content":"rust tokio","metadata":{"source":"qdrant"}}}]},"status":"ok"}"#,
    )
    .await?;
    let store = QdrantVectorStore::builder()
        .base_url(base_url)
        .collection_name("documents")
        .embeddings(MockEmbeddings::new(4)?)
        .build()?;

    let results = store
        .similarity_search_with_score_and_filter(
            "rust".to_string(),
            3,
            serde_json::json!({"source": "qdrant"}),
        )
        .await?;
    let request = receive_request(request_receiver).await?;
    let body: serde_json::Value = serde_json::from_str(&request.body)?;

    assert_eq!(results.len(), 1);
    assert_eq!(
        body.pointer("/filter/must/0/key"),
        Some(&serde_json::json!("metadata.source"))
    );
    assert_eq!(
        body.pointer("/filter/must/0/match/value"),
        Some(&serde_json::json!("qdrant"))
    );
    Ok(())
}

#[tokio::test]
async fn qdrant_operations_require_embeddings() -> langchain_core::Result<()> {
    let store = QdrantVectorStore::builder()
        .base_url("http://localhost:6333")
        .collection_name("documents")
        .build()?;

    let error = store.add_documents(Vec::new()).await.err();

    assert!(matches!(
        error,
        Some(langchain_core::LangChainError::VectorStore(message))
            if message.contains("embeddings are required")
    ));
    Ok(())
}

#[tokio::test]
async fn qdrant_reports_error_response() -> langchain_core::Result<()> {
    let (base_url, _request_receiver) =
        spawn_capture_server("500 Internal Server Error", r#"{"status":"boom"}"#).await?;
    let store = QdrantVectorStore::builder()
        .base_url(base_url)
        .collection_name("documents")
        .embeddings(MockEmbeddings::new(4)?)
        .build()?;

    let error = store.similarity_search("rust".to_string(), 1).await.err();

    assert!(matches!(
        error,
        Some(langchain_core::LangChainError::VectorStore(message))
            if message.contains("Qdrant API error") && message.contains("boom")
    ));
    Ok(())
}

#[tokio::test]
async fn qdrant_reports_error_callbacks() -> langchain_core::Result<()> {
    let handler = InMemoryCallbackHandler::new();
    let (base_url, _request_receiver) =
        spawn_capture_server("500 Internal Server Error", r#"{"status":"boom"}"#).await?;
    let store = QdrantVectorStore::builder()
        .base_url(base_url)
        .collection_name("documents")
        .embeddings(MockEmbeddings::new(4)?)
        .callback_manager(CallbackManager::new().with_handler(handler.clone()))
        .build()?;

    let error = store.similarity_search("rust".to_string(), 1).await.err();
    let events = handler.events()?;

    assert!(matches!(
        error,
        Some(langchain_core::LangChainError::VectorStore(message))
            if message.contains("Qdrant API error")
    ));
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].kind, CallbackEventKind::Start);
    assert_eq!(events[1].kind, CallbackEventKind::Error);
    assert_eq!(
        events[0].metadata.get("operation"),
        Some(&serde_json::json!("similarity_search"))
    );
    Ok(())
}

#[derive(Debug)]
struct CapturedRequest {
    request_line: String,
    headers: std::collections::BTreeMap<String, String>,
    body: String,
}

async fn spawn_capture_server(
    status: &'static str,
    body: &'static str,
) -> langchain_core::Result<(String, oneshot::Receiver<CapturedRequest>)> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let address = listener.local_addr()?;
    let (sender, receiver) = oneshot::channel();
    tokio::spawn(async move {
        if let Ok((mut socket, _peer)) = listener.accept().await {
            if let Ok(request) = read_http_request(&mut socket).await {
                let _send_result = sender.send(request);
            }
            let response = format!(
                "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            let _write_result = socket.write_all(response.as_bytes()).await;
        }
    });

    Ok((format!("http://{address}"), receiver))
}

async fn spawn_capture_sequence_server(
    responses: Vec<(&'static str, &'static str)>,
) -> langchain_core::Result<(String, oneshot::Receiver<Vec<CapturedRequest>>)> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let address = listener.local_addr()?;
    let (sender, receiver) = oneshot::channel();
    tokio::spawn(async move {
        let mut requests = Vec::new();
        for (status, body) in responses {
            let Ok((mut socket, _peer)) = listener.accept().await else {
                break;
            };
            if let Ok(request) = read_http_request(&mut socket).await {
                requests.push(request);
            }
            let response = format!(
                "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            let _write_result = socket.write_all(response.as_bytes()).await;
        }
        let _send_result = sender.send(requests);
    });

    Ok((format!("http://{address}"), receiver))
}

async fn receive_request(
    receiver: oneshot::Receiver<CapturedRequest>,
) -> langchain_core::Result<CapturedRequest> {
    receiver.await.map_err(|error| {
        langchain_core::LangChainError::Other(format!("mock server did not send request: {error}"))
    })
}

async fn read_http_request(
    socket: &mut tokio::net::TcpStream,
) -> langchain_core::Result<CapturedRequest> {
    let mut buffer = Vec::new();
    let mut chunk = [0_u8; 1024];

    for _ in 0..32 {
        let read = socket.read(&mut chunk).await?;
        if read == 0 {
            break;
        }
        buffer.extend_from_slice(&chunk[..read]);
        if let Some(request) = try_parse_http_request(&buffer) {
            return Ok(request);
        }
    }

    Err(langchain_core::LangChainError::Other(
        "mock server could not parse HTTP request".to_string(),
    ))
}

fn try_parse_http_request(buffer: &[u8]) -> Option<CapturedRequest> {
    let header_end = buffer
        .windows(4)
        .position(|window| window == b"\r\n\r\n")?
        .saturating_add(4);
    let headers_text = String::from_utf8_lossy(&buffer[..header_end]);
    let mut lines = headers_text.lines();
    let request_line = lines.next()?.to_string();
    let mut headers = std::collections::BTreeMap::new();
    for line in lines {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_string());
    }

    let content_length = headers
        .get("content-length")
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(0);
    let body_end = header_end.saturating_add(content_length);
    if buffer.len() < body_end {
        return None;
    }

    Some(CapturedRequest {
        request_line,
        headers,
        body: String::from_utf8_lossy(&buffer[header_end..body_end]).to_string(),
    })
}
