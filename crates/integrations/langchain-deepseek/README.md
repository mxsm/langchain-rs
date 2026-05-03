# langchain-deepseek

DeepSeek chat integration for langchain-rs.

This crate wraps the OpenAI-compatible DeepSeek API through the tested
`langchain-openai` client.

Environment variables: `DEEPSEEK_API_KEY`, `DEEPSEEK_MODEL`, optional
`DEEPSEEK_BASE_URL`.

Callbacks passed through `ChatModelOptions::with_callback_manager` are emitted
with provider metadata set to `deepseek`.
