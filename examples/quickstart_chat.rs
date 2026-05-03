use langchain_core::{
    Result,
    messages::Message,
    models::chat::{ChatInput, ChatModel, ChatModelOptions, ChatOutput},
};

struct EchoChatModel;

impl ChatModel for EchoChatModel {
    async fn invoke(&self, input: ChatInput, _options: ChatModelOptions) -> Result<ChatOutput> {
        let text = input
            .messages
            .last()
            .map(Message::content_text)
            .unwrap_or_default();

        Ok(ChatOutput {
            message: Message::ai(format!("echo: {text}")),
            usage: None,
            model_name: Some("echo-chat".to_string()),
            finish_reason: Some("stop".to_string()),
        })
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let model = EchoChatModel;
    let output = model.invoke_text("Hello".to_string()).await?;

    println!("{}", output.message.content_text());
    Ok(())
}
