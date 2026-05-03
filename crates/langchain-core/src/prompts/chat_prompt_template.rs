use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::{LangChainError, Result, messages::Message};

use super::PromptTemplate;

/// Supported chat prompt message roles.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MessageRole {
    /// System message role.
    System,
    /// Human/user message role.
    Human,
    /// AI/assistant message role.
    Ai,
}

/// A single message template in a chat prompt.
#[derive(Clone, Debug, PartialEq)]
pub struct MessagePromptTemplate {
    role: MessageRole,
    prompt: PromptTemplate,
}

/// A chat prompt composed of role-specific message templates.
#[derive(Clone, Debug, PartialEq)]
pub struct ChatPromptTemplate {
    messages: Vec<MessagePromptTemplate>,
    input_variables: Vec<String>,
    partial_variables: BTreeMap<String, String>,
}

impl MessageRole {
    /// Parse a LangChain-style role string.
    pub fn parse(role: &str) -> Result<Self> {
        match role {
            "system" => Ok(Self::System),
            "human" | "user" => Ok(Self::Human),
            "ai" | "assistant" => Ok(Self::Ai),
            _ => Err(LangChainError::Prompt(format!(
                "unsupported chat prompt role: {role}"
            ))),
        }
    }
}

impl MessagePromptTemplate {
    /// Create a message prompt template for a role.
    pub fn new(role: MessageRole, template: impl Into<String>) -> Result<Self> {
        Ok(Self {
            role,
            prompt: PromptTemplate::new(template)?,
        })
    }

    /// Create a message prompt template from a role string.
    pub fn from_role_template(role: &str, template: impl Into<String>) -> Result<Self> {
        Self::new(MessageRole::parse(role)?, template)
    }

    /// Return the role.
    pub fn role(&self) -> &MessageRole {
        &self.role
    }

    /// Return the nested prompt template.
    pub fn prompt(&self) -> &PromptTemplate {
        &self.prompt
    }

    fn format_with_map(&self, values: &HashMap<String, String>) -> Result<Message> {
        let rendered = self.prompt.format_with_map(values)?;
        let message = match self.role {
            MessageRole::System => Message::system(rendered),
            MessageRole::Human => Message::human(rendered),
            MessageRole::Ai => Message::ai(rendered),
        };
        Ok(message)
    }
}

impl ChatPromptTemplate {
    /// Create a chat prompt template from explicit message prompt templates.
    pub fn new(messages: Vec<MessagePromptTemplate>) -> Self {
        let input_variables = messages
            .iter()
            .flat_map(|message| message.prompt.input_variables().iter().cloned())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();

        Self {
            messages,
            input_variables,
            partial_variables: BTreeMap::new(),
        }
    }

    fn with_partial_variables(
        messages: Vec<MessagePromptTemplate>,
        partial_variables: BTreeMap<String, String>,
    ) -> Self {
        let partial_keys = partial_variables
            .keys()
            .map(String::as_str)
            .collect::<BTreeSet<_>>();
        let input_variables = messages
            .iter()
            .flat_map(|message| message.prompt.input_variables().iter().cloned())
            .filter(|name| !partial_keys.contains(name.as_str()))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();

        Self {
            messages,
            input_variables,
            partial_variables,
        }
    }

    /// Create a chat prompt template from `(role, template)` pairs.
    pub fn from_messages<I, R, T>(messages: I) -> Result<Self>
    where
        I: IntoIterator<Item = (R, T)>,
        R: AsRef<str>,
        T: Into<String>,
    {
        let messages = messages
            .into_iter()
            .map(|(role, template)| {
                MessagePromptTemplate::from_role_template(role.as_ref(), template)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self::new(messages))
    }

    /// Create a chat prompt template from a single human message template.
    pub fn from_template(template: impl Into<String>) -> Result<Self> {
        Ok(Self::new(vec![MessagePromptTemplate::new(
            MessageRole::Human,
            template,
        )?]))
    }

    /// Return message templates.
    pub fn messages(&self) -> &[MessagePromptTemplate] {
        &self.messages
    }

    /// Return the sorted input variable names inferred from all messages.
    pub fn input_variables(&self) -> &[String] {
        &self.input_variables
    }

    /// Return partial variables already bound to this chat prompt.
    pub fn partial_variables(&self) -> &BTreeMap<String, String> {
        &self.partial_variables
    }

    /// Return a new chat prompt with variables bound ahead of formatting.
    pub fn partial<I, K, V>(&self, variables: I) -> Result<Self>
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        let new_partials = variables
            .into_iter()
            .map(|(key, value)| (key.into(), value.into()))
            .collect::<BTreeMap<_, _>>();

        self.validate_partial_variables(&new_partials)?;

        let mut partial_variables = self.partial_variables.clone();
        partial_variables.extend(new_partials);

        Ok(Self::with_partial_variables(
            self.messages.clone(),
            partial_variables,
        ))
    }

    /// Format the chat prompt into finalized messages.
    pub fn format<I, K, V>(&self, variables: I) -> Result<Vec<Message>>
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        let values = variables
            .into_iter()
            .map(|(key, value)| (key.into(), value.into()))
            .collect::<HashMap<_, _>>();
        self.validate_variables(&values)?;
        let values = self.merged_values(&values);
        self.messages
            .iter()
            .map(|message| message.format_with_map(&values))
            .collect()
    }

    fn validate_partial_variables(&self, variables: &BTreeMap<String, String>) -> Result<()> {
        let available = self
            .input_variables
            .iter()
            .map(String::as_str)
            .collect::<BTreeSet<_>>();

        let unknown = variables
            .keys()
            .filter(|name| !available.contains(name.as_str()))
            .cloned()
            .collect::<Vec<_>>();

        if !unknown.is_empty() {
            return Err(LangChainError::Prompt(format!(
                "cannot partial unknown or already-bound chat prompt variables: {}",
                unknown.join(", ")
            )));
        }

        Ok(())
    }

    fn merged_values(&self, user_values: &HashMap<String, String>) -> HashMap<String, String> {
        let mut values = self
            .partial_variables
            .iter()
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect::<HashMap<_, _>>();
        values.extend(
            user_values
                .iter()
                .map(|(key, value)| (key.clone(), value.clone())),
        );
        values
    }

    fn validate_variables(&self, values: &HashMap<String, String>) -> Result<()> {
        let expected = self
            .input_variables
            .iter()
            .map(String::as_str)
            .collect::<BTreeSet<_>>();

        let missing = expected
            .iter()
            .filter(|name| !values.contains_key(**name))
            .map(|name| (*name).to_string())
            .collect::<Vec<_>>();

        if !missing.is_empty() {
            return Err(LangChainError::Prompt(format!(
                "missing chat prompt variables: {}",
                missing.join(", ")
            )));
        }

        let extra = values
            .keys()
            .filter(|name| !expected.contains(name.as_str()))
            .cloned()
            .collect::<Vec<_>>();

        if !extra.is_empty() {
            return Err(LangChainError::Prompt(format!(
                "unexpected chat prompt variables: {}",
                extra.join(", ")
            )));
        }

        Ok(())
    }
}
