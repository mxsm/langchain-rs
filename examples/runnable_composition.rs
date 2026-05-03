use langchain_core::{
    Result,
    runnable::{
        Runnable, RunnableConfig, RunnableLambda, RunnableMap, RunnableParallel, RunnableSequence,
    },
};

#[derive(Clone, Debug)]
struct AddStep(i32);

impl Runnable<i32, i32> for AddStep {
    async fn invoke(&self, input: i32, _config: RunnableConfig) -> Result<i32> {
        Ok(input + self.0)
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let add_one = RunnableLambda::<i32, i32, _>::new(|input, _config| async move { Ok(input + 1) });
    let double = RunnableLambda::<i32, i32, _>::new(|input, _config| async move { Ok(input * 2) });
    let sequence = RunnableSequence::<i32, i32, i32, _, _>::new(add_one, double);
    println!(
        "sequence: {}",
        sequence.invoke(10, RunnableConfig::default()).await?
    );

    let left = AddStep(1);
    let right = RunnableLambda::<i32, String, _>::new(|input, _config| async move {
        Ok(format!("input={input}"))
    });
    let parallel = RunnableParallel::<i32, i32, String, _, _>::new(left, right);
    let parallel_output = parallel.invoke(10, RunnableConfig::default()).await?;
    println!(
        "parallel: {}, {}",
        parallel_output.left, parallel_output.right
    );

    let map = RunnableMap::<i32, i32, _>::from_steps([
        ("add_two", AddStep(2)),
        ("add_three", AddStep(3)),
    ]);
    let map_output = map.invoke(10, RunnableConfig::default()).await?;
    println!("map: {map_output:?}");

    Ok(())
}
