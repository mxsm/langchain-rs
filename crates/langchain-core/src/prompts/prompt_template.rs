use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::{LangChainError, Result};

#[derive(Clone, Debug, PartialEq)]
enum TemplatePart {
    Literal(String),
    Variable(String),
}

/// String prompt template with `{variable}` substitution and `{{` / `}}` escaping.
#[derive(Clone, Debug, PartialEq)]
pub struct PromptTemplate {
    template: String,
    input_variables: Vec<String>,
    partial_variables: BTreeMap<String, String>,
    parts: Vec<TemplatePart>,
}

impl PromptTemplate {
    /// Create a prompt template and infer its input variables.
    pub fn new(template: impl Into<String>) -> Result<Self> {
        let template = template.into();
        let parts = parse_template(&template)?;
        let input_variables = extract_variables(&parts);
        Ok(Self {
            template,
            input_variables,
            partial_variables: BTreeMap::new(),
            parts,
        })
    }

    /// Return the original template string.
    pub fn template(&self) -> &str {
        &self.template
    }

    /// Return the sorted input variable names inferred from the template.
    pub fn input_variables(&self) -> &[String] {
        &self.input_variables
    }

    /// Return partial variables already bound to this template.
    pub fn partial_variables(&self) -> &BTreeMap<String, String> {
        &self.partial_variables
    }

    /// Return a new template with variables bound ahead of formatting.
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

        let partial_keys = partial_variables
            .keys()
            .map(String::as_str)
            .collect::<BTreeSet<_>>();
        let input_variables = extract_variables(&self.parts)
            .into_iter()
            .filter(|name| !partial_keys.contains(name.as_str()))
            .collect();

        Ok(Self {
            template: self.template.clone(),
            input_variables,
            partial_variables,
            parts: self.parts.clone(),
        })
    }

    /// Format this template with exact variables.
    pub fn format<I, K, V>(&self, variables: I) -> Result<String>
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        let values = variables
            .into_iter()
            .map(|(key, value)| (key.into(), value.into()))
            .collect::<HashMap<_, _>>();
        self.validate_variables(&values, true)?;
        self.render(&self.merged_values(&values))
    }

    /// Format this template from a string map.
    pub fn format_map(&self, values: &HashMap<String, String>) -> Result<String> {
        self.validate_variables(values, true)?;
        self.render(&self.merged_values(values))
    }

    pub(crate) fn format_with_map(&self, values: &HashMap<String, String>) -> Result<String> {
        self.validate_variables(values, false)?;
        self.render(&self.merged_values(values))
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
                "cannot partial unknown or already-bound variables: {}",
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

    fn validate_variables(
        &self,
        values: &HashMap<String, String>,
        reject_extra: bool,
    ) -> Result<()> {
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
                "missing template variables: {}",
                missing.join(", ")
            )));
        }

        if reject_extra {
            let extra = values
                .keys()
                .filter(|name| !expected.contains(name.as_str()))
                .cloned()
                .collect::<Vec<_>>();

            if !extra.is_empty() {
                return Err(LangChainError::Prompt(format!(
                    "unexpected template variables: {}",
                    extra.join(", ")
                )));
            }
        }

        Ok(())
    }

    fn render(&self, values: &HashMap<String, String>) -> Result<String> {
        let mut rendered = String::new();
        for part in &self.parts {
            match part {
                TemplatePart::Literal(text) => rendered.push_str(text),
                TemplatePart::Variable(name) => {
                    let value = values.get(name).ok_or_else(|| {
                        LangChainError::Prompt(format!("missing template variable: {name}"))
                    })?;
                    rendered.push_str(value);
                }
            }
        }
        Ok(rendered)
    }
}

fn extract_variables(parts: &[TemplatePart]) -> Vec<String> {
    parts
        .iter()
        .filter_map(|part| match part {
            TemplatePart::Literal(_) => None,
            TemplatePart::Variable(name) => Some(name.clone()),
        })
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

fn parse_template(template: &str) -> Result<Vec<TemplatePart>> {
    let mut chars = template.chars().peekable();
    let mut parts = Vec::new();
    let mut literal = String::new();

    while let Some(ch) = chars.next() {
        match ch {
            '{' => {
                if chars.peek() == Some(&'{') {
                    chars.next();
                    literal.push('{');
                    continue;
                }

                if !literal.is_empty() {
                    parts.push(TemplatePart::Literal(std::mem::take(&mut literal)));
                }

                let mut name = String::new();
                let mut closed = false;
                for inner in chars.by_ref() {
                    match inner {
                        '}' => {
                            closed = true;
                            break;
                        }
                        '{' => {
                            return Err(LangChainError::Prompt(
                                "nested template variables are not supported".to_string(),
                            ));
                        }
                        _ => name.push(inner),
                    }
                }

                if !closed {
                    return Err(LangChainError::Prompt(
                        "unclosed template variable".to_string(),
                    ));
                }

                let name = name.trim().to_string();
                if name.is_empty() {
                    return Err(LangChainError::Prompt(
                        "empty template variable".to_string(),
                    ));
                }
                if name.chars().any(char::is_whitespace) {
                    return Err(LangChainError::Prompt(format!(
                        "invalid template variable name: {name}"
                    )));
                }
                parts.push(TemplatePart::Variable(name));
            }
            '}' => {
                if chars.peek() == Some(&'}') {
                    chars.next();
                    literal.push('}');
                } else {
                    return Err(LangChainError::Prompt(
                        "unmatched closing brace in template".to_string(),
                    ));
                }
            }
            _ => literal.push(ch),
        }
    }

    if !literal.is_empty() {
        parts.push(TemplatePart::Literal(literal));
    }

    Ok(parts)
}
