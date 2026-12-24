//! Runtime callback lifecycle for SPICE Engine commands and integration steps.

use std::sync::Arc;

use crate::engine::SpiceEngine;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RuntimeEvent {
    BeforeCommand { command: String },
    AfterCommand { command: String, success: bool },
    BeforeStep { step: usize },
    AfterStep { step: usize, crashed: bool },
    Checkpoint { path: String },
    Error { message: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CallbackAction {
    Continue,
    Stop(String),
    Error(String),
}

pub trait RuntimeCallback: Send + Sync {
    fn name(&self) -> &str;
    fn on_event(&self, event: &RuntimeEvent, engine: &SpiceEngine) -> CallbackAction;
}

#[derive(Clone, Default)]
pub struct CallbackRegistry {
    callbacks: Vec<Arc<dyn RuntimeCallback>>,
}

impl std::fmt::Debug for CallbackRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CallbackRegistry")
            .field(
                "callbacks",
                &self.callbacks.iter().map(|c| c.name()).collect::<Vec<_>>(),
            )
            .finish()
    }
}

impl CallbackRegistry {
    pub fn register(&mut self, callback: Arc<dyn RuntimeCallback>) -> Result<(), String> {
        if self.callbacks.iter().any(|c| c.name() == callback.name()) {
            return Err(format!(
                "runtime callback '{}' is already registered",
                callback.name()
            ));
        }
        self.callbacks.push(callback);
        Ok(())
    }

    pub fn unregister(&mut self, name: &str) -> bool {
        let old = self.callbacks.len();
        self.callbacks.retain(|c| c.name() != name);
        old != self.callbacks.len()
    }

    pub fn names(&self) -> Vec<String> {
        self.callbacks
            .iter()
            .map(|c| c.name().to_string())
            .collect()
    }

    pub fn dispatch(&self, event: &RuntimeEvent, engine: &SpiceEngine) -> CallbackAction {
        for callback in &self.callbacks {
            match callback.on_event(event, engine) {
                CallbackAction::Continue => {}
                action => return action,
            }
        }
        CallbackAction::Continue
    }
}
