use langchain_core::{
    Result,
    callbacks::{CallbackEventKind, InMemoryCallbackHandler},
    runnable::{
        DynRunnable, ParallelOutput, Runnable, RunnableConfig, RunnableLambda, RunnableMap,
        RunnableParallel, RunnableSequence,
    },
};

struct EchoRunnable;

#[derive(Clone, Debug)]
struct AddStep(i32);

impl Runnable<String, String> for EchoRunnable {
    async fn invoke(&self, input: String, config: RunnableConfig) -> Result<String> {
        Ok(format!("{input}:{}", config.tags.len()))
    }
}

impl Runnable<i32, i32> for AddStep {
    async fn invoke(&self, input: i32, _config: RunnableConfig) -> Result<i32> {
        Ok(input + self.0)
    }
}

#[tokio::test]
async fn runnable_invokes_and_batches() -> Result<()> {
    let runnable = EchoRunnable;
    let config = RunnableConfig::new().with_tag("unit");

    let single = runnable.invoke("hello".to_string(), config.clone()).await?;
    let batch = runnable
        .batch(vec!["a".to_string(), "b".to_string()], config)
        .await?;

    assert_eq!(single, "hello:1");
    assert_eq!(batch, vec!["a:1".to_string(), "b:1".to_string()]);
    Ok(())
}

#[tokio::test]
async fn runnable_lambda_invokes_async_closure() -> Result<()> {
    let runnable =
        RunnableLambda::<i32, i32, _>::new(|input, _config| async move { Ok(input + 1) });

    let output = runnable.invoke(41, RunnableConfig::default()).await?;

    assert_eq!(output, 42);
    Ok(())
}

#[tokio::test]
async fn runnable_lambda_emits_callbacks() -> Result<()> {
    let handler = InMemoryCallbackHandler::new();
    let runnable =
        RunnableLambda::<i32, i32, _>::new(|input, _config| async move { Ok(input + 1) });
    let config = RunnableConfig::new()
        .with_run_name("lambda")
        .with_callback_handler(handler.clone());

    let output = runnable.invoke(1, config).await?;
    let events = handler.events()?;

    assert_eq!(output, 2);
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].kind, CallbackEventKind::Start);
    assert_eq!(events[1].kind, CallbackEventKind::End);
    assert_eq!(events[0].run_name.as_deref(), Some("lambda"));
    Ok(())
}

#[tokio::test]
async fn runnable_sequence_chains_outputs() -> Result<()> {
    let add_one = RunnableLambda::<i32, i32, _>::new(|input, _config| async move { Ok(input + 1) });
    let double = RunnableLambda::<i32, i32, _>::new(|input, _config| async move { Ok(input * 2) });
    let sequence = RunnableSequence::<i32, i32, i32, _, _>::new(add_one, double);

    let output = sequence.invoke(10, RunnableConfig::default()).await?;

    assert_eq!(output, 22);
    Ok(())
}

#[tokio::test]
async fn runnable_parallel_runs_two_branches() -> Result<()> {
    let add_one = RunnableLambda::<i32, i32, _>::new(|input, _config| async move { Ok(input + 1) });
    let label = RunnableLambda::<i32, String, _>::new(|input, _config| async move {
        Ok(format!("value={input}"))
    });
    let parallel = RunnableParallel::<i32, i32, String, _, _>::new(add_one, label);

    let output = parallel.invoke(10, RunnableConfig::default()).await?;

    assert_eq!(
        output,
        ParallelOutput {
            left: 11,
            right: "value=10".to_string()
        }
    );
    Ok(())
}

#[tokio::test]
async fn runnable_map_runs_named_homogeneous_steps() -> Result<()> {
    let map =
        RunnableMap::<i32, i32, _>::from_steps([("add_one", AddStep(1)), ("add_two", AddStep(2))]);

    let output = map.invoke(10, RunnableConfig::default()).await?;

    assert_eq!(output.get("add_one"), Some(&11));
    assert_eq!(output.get("add_two"), Some(&12));
    Ok(())
}

#[tokio::test]
async fn dyn_runnable_boxes_future_for_object_safe_adapter() -> Result<()> {
    let runnable = AddStep(5);
    let dyn_runnable: &dyn DynRunnable<i32, i32> = &runnable;

    let output = dyn_runnable
        .invoke_boxed(10, RunnableConfig::default())
        .await?;

    assert_eq!(output, 15);
    Ok(())
}
