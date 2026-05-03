# langchain-xai

xAI chat integration for langchain-rs.

This crate wraps the OpenAI-compatible xAI API through the tested
`langchain-openai` client.

Environment variables: `XAI_API_KEY`, `XAI_MODEL`, optional `XAI_BASE_URL`.

Callbacks passed through `ChatModelOptions::with_callback_manager` are emitted
with provider metadata set to `xai`.
