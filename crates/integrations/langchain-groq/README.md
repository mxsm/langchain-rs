# langchain-groq

Groq chat integration for langchain-rs.

This crate wraps the OpenAI-compatible Groq API through the tested
`langchain-openai` client.

Environment variables: `GROQ_API_KEY`, `GROQ_MODEL`, optional `GROQ_BASE_URL`.

Callbacks passed through `ChatModelOptions::with_callback_manager` are emitted
with provider metadata set to `groq`.
