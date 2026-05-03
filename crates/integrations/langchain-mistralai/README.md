# langchain-mistralai

Mistral AI chat integration for langchain-rs.

This crate wraps Mistral's OpenAI-compatible chat API through the tested
`langchain-openai` client.

Environment variables: `MISTRAL_API_KEY`, `MISTRAL_MODEL`, optional
`MISTRAL_BASE_URL`.

Callbacks passed through `ChatModelOptions::with_callback_manager` are emitted
with provider metadata set to `mistralai`.
