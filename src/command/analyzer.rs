//! Analyzer registry and structured results for SPICE Engine.

use std::sync::Arc;

use super::selection::{Selection, resolve_selection};
use crate::engine::SpiceEngine;

#[derive(Debug, Clone, PartialEq)]
pub enum AnalyzerValue {
    Number(f64),
    Integer(i64),
    Boolean(bool),
    Text(String),
    Numbers(Vec<f64>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct AnalyzerResult {
    pub analyzer: String,
    pub values: Vec<(String, AnalyzerValue)>,
}

impl AnalyzerResult {
    pub fn new(analyzer: impl Into<String>) -> Self {
        Self {
            analyzer: analyzer.into(),
            values: Vec::new(),
        }
    }
    pub fn push(&mut self, name: impl Into<String>, value: AnalyzerValue) {
        self.values.push((name.into(), value));
    }

    pub fn to_json(&self) -> serde_json::Value {
        use serde_json::{Map, json};
        let mut values = Map::new();
        for (name, value) in &self.values {
            let value = match value {
                AnalyzerValue::Number(v) => json!(v),
                AnalyzerValue::Integer(v) => json!(v),
                AnalyzerValue::Boolean(v) => json!(v),
                AnalyzerValue::Text(v) => json!(v),
                AnalyzerValue::Numbers(v) => json!(v),
            };
            values.insert(name.clone(), value);
        }
        json!({ "analyzer": self.analyzer, "values": values })
    }
}

#[derive(Clone)]
pub struct AnalyzerContext<'a> {
    pub engine: &'a SpiceEngine,
    pub selection: Option<Selection>,
}

pub trait Analyzer: Send + Sync {
    fn name(&self) -> &str;
    fn description(&self) -> &str;
    fn analyze(
        &self,
        context: &AnalyzerContext<'_>,
        arguments: &[(&str, &str)],
    ) -> Result<AnalyzerResult, String>;
}

#[derive(Clone, Default)]
pub struct AnalyzerRegistry {
    analyzers: Vec<Arc<dyn Analyzer>>,
}

impl std::fmt::Debug for AnalyzerRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AnalyzerRegistry")
            .field(
                "analyzers",
                &self.analyzers.iter().map(|a| a.name()).collect::<Vec<_>>(),
            )
            .finish()
    }
}

impl AnalyzerRegistry {
    pub fn register(&mut self, analyzer: Arc<dyn Analyzer>) -> Result<(), String> {
        if self
            .analyzers
            .iter()
            .any(|a| a.name().eq_ignore_ascii_case(analyzer.name()))
        {
            return Err(format!(
                "analyzer '{}' is already registered",
                analyzer.name()
            ));
        }
        self.analyzers.push(analyzer);
        self.analyzers
            .sort_by_key(|a| a.name().to_ascii_lowercase());
        Ok(())
    }

    pub fn names(&self) -> Vec<String> {
        self.analyzers
            .iter()
            .map(|a| a.name().to_string())
            .collect()
    }

    pub fn find(&self, name: &str) -> Option<&Arc<dyn Analyzer>> {
        self.analyzers
            .iter()
            .find(|a| a.name().eq_ignore_ascii_case(name))
    }

    pub fn run(
        &self,
        engine: &SpiceEngine,
        name: &str,
        selection: Option<&str>,
        arguments: &[(&str, &str)],
    ) -> Result<AnalyzerResult, String> {
        let analyzer = self.find(name).ok_or_else(|| {
            format!(
                "unknown analyzer '{name}' (available: {})",
                self.names().join(", ")
            )
        })?;
        let resolved = selection
            .map(|expr| resolve_selection(engine, expr))
            .transpose()?;
        analyzer.analyze(
            &AnalyzerContext {
                engine,
                selection: resolved,
            },
            arguments,
        )
    }
}

struct EnergyAnalyzer;
impl Analyzer for EnergyAnalyzer {
    fn name(&self) -> &str {
        "energy"
    }
    fn description(&self) -> &str {
        "Read current potential, kinetic, and total energy"
    }
    fn analyze(
        &self,
        context: &AnalyzerContext<'_>,
        _: &[(&str, &str)],
    ) -> Result<AnalyzerResult, String> {
        let mut out = AnalyzerResult::new(self.name());
        out.push(
            "potential_kcal",
            AnalyzerValue::Number(context.engine.state.potential_energy),
        );
        out.push(
            "kinetic_kcal",
            AnalyzerValue::Number(context.engine.state.kinetic_energy),
        );
        out.push(
            "total_kcal",
            AnalyzerValue::Number(
                context.engine.state.potential_energy + context.engine.state.kinetic_energy,
            ),
        );
        Ok(out)
    }
}

struct SelectionAnalyzer;
impl Analyzer for SelectionAnalyzer {
    fn name(&self) -> &str {
        "selection"
    }
    fn description(&self) -> &str {
        "Count atoms in the selected set"
    }
    fn analyze(
        &self,
        context: &AnalyzerContext<'_>,
        _: &[(&str, &str)],
    ) -> Result<AnalyzerResult, String> {
        let selection = context
            .selection
            .as_ref()
            .ok_or("selection analyzer requires selection=...")?;
        let mut out = AnalyzerResult::new(self.name());
        out.push(
            "atom_count",
            AnalyzerValue::Integer(selection.atom_indices.len() as i64),
        );
        Ok(out)
    }
}

pub fn builtin_analyzer_registry() -> AnalyzerRegistry {
    let mut registry = AnalyzerRegistry::default();
    let _ = registry.register(Arc::new(EnergyAnalyzer));
    let _ = registry.register(Arc::new(SelectionAnalyzer));
    registry
}
