//! Workflow control primitives for `.secs` and headless execution.

use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorPolicy {
    Stop,
    Continue,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointPolicy {
    Never,
    OnError,
    Every(usize),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkflowConfig {
    pub error_policy: ErrorPolicy,
    pub checkpoint_policy: CheckpointPolicy,
    pub checkpoint_path: Option<String>,
    pub max_commands: usize,
    pub commands_seen: usize,
}

impl Default for WorkflowConfig {
    fn default() -> Self {
        Self {
            error_policy: ErrorPolicy::Stop,
            checkpoint_policy: CheckpointPolicy::Never,
            checkpoint_path: None,
            max_commands: 100_000,
            commands_seen: 0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Condition {
    True,
    False,
    Exists(String),
    Equals(String, String),
    NotEquals(String, String),
}

impl Condition {
    pub fn evaluate(&self, vars: &BTreeMap<String, String>) -> bool {
        match self {
            Self::True => true,
            Self::False => false,
            Self::Exists(name) => vars.contains_key(name),
            Self::Equals(name, value) => vars.get(name).map_or(name == value, |v| v == value),
            Self::NotEquals(name, value) => vars.get(name).map_or(name != value, |v| v != value),
        }
    }
}

pub fn parse_condition(text: &str) -> Result<Condition, String> {
    let text = text.trim();
    if text.eq_ignore_ascii_case("true") || text == "1" {
        return Ok(Condition::True);
    }
    if text.eq_ignore_ascii_case("false") || text == "0" {
        return Ok(Condition::False);
    }
    if let Some((a, b)) = text.split_once("!=") {
        return Ok(Condition::NotEquals(
            a.trim().to_string(),
            b.trim().to_string(),
        ));
    }
    if let Some((a, b)) = text.split_once("==").or_else(|| text.split_once('=')) {
        return Ok(Condition::Equals(
            a.trim().to_string(),
            b.trim().to_string(),
        ));
    }
    if !text.is_empty() {
        return Ok(Condition::Exists(text.to_string()));
    }
    Err("empty workflow condition".into())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkflowReport {
    pub commands_seen: usize,
    pub commands_succeeded: usize,
    pub commands_failed: usize,
    pub stopped: bool,
}

impl WorkflowReport {
    pub fn new() -> Self {
        Self {
            commands_seen: 0,
            commands_succeeded: 0,
            commands_failed: 0,
            stopped: false,
        }
    }
}
