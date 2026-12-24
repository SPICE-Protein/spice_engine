//! Sandboxed native host for SPICE WebAssembly Component Model plugins.
#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::path::Path;
use wasmtime::component::{Component, Linker, ResourceTable};
use wasmtime::{Config, Engine, Store, StoreLimits, StoreLimitsBuilder};

pub mod bindings {
    wasmtime::component::bindgen!({
        path: "../spice-wasm-contract/wit",
        world: "plugin",
    });
}

use bindings::Plugin;
use bindings::spice::plugin::types::{Action, Event, Metric, PluginInfo, PluginOption};

const MAX_MEMORY: usize = 64 << 20;
const FUEL_PER_CALL: u64 = 1 << 24;

/// Host-side state available to a plugin through the WIT imports.
#[derive(Clone, Debug, Default)]
pub struct FrameContext {
    pub frame_info: Option<bindings::spice::plugin::types::FrameInfo>,
    pub selections: HashMap<String, bindings::spice::plugin::types::Selection>,
    pub positions: HashMap<String, Vec<f32>>,
}

pub struct HostState {
    pub table: ResourceTable,
    pub limits: StoreLimits,
    pub logs: Vec<String>,
    pub options: Vec<PluginOption>,
    pub frame: FrameContext,
}

impl Default for HostState {
    fn default() -> Self {
        Self {
            table: ResourceTable::new(),
            limits: StoreLimitsBuilder::new().memory_size(MAX_MEMORY).build(),
            logs: Vec::new(),
            options: Vec::new(),
            frame: FrameContext::default(),
        }
    }
}

impl wasmtime::component::HasData for HostState {
    type Data<'a> = &'a mut HostState;
}

impl bindings::spice::plugin::host::Host for HostState {
    fn log(&mut self, message: String) {
        if self.logs.len() < 1024 {
            self.logs.push(message);
        }
    }

    fn get_option(&mut self, name: String) -> Option<bindings::spice::plugin::types::Value> {
        self.options
            .iter()
            .find(|v| v.name == name)
            .map(|v| v.value.clone())
    }

    fn current_frame(&mut self) -> bindings::spice::plugin::types::FrameInfo {
        self.frame
            .frame_info
            .clone()
            .unwrap_or(bindings::spice::plugin::types::FrameInfo {
                frame_id: 0,
                step: 0,
                time_ps: 0.0,
                atom_count: 0,
                residue_count: 0,
            })
    }

    fn positions(
        &mut self,
        selection: bindings::spice::plugin::types::Selection,
    ) -> Result<Vec<f32>, String> {
        self.frame
            .positions
            .get(&selection.name)
            .cloned()
            .ok_or_else(|| {
                format!(
                    "positions are not attached for selection '{}'",
                    selection.name
                )
            })
    }

    fn select(
        &mut self,
        expression: String,
    ) -> Result<bindings::spice::plugin::types::Selection, String> {
        self.frame
            .selections
            .get(&expression)
            .cloned()
            .ok_or_else(|| format!("selection provider has no expression '{expression}'"))
    }
}

/// A configured plugin instance. The component is loaded without WASI.
pub struct PluginInstance {
    store: Store<HostState>,
    plugin: Plugin,
}

impl PluginInstance {
    /// Load a component from bytes with default resource limits.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut config = Config::new();
        config.wasm_component_model(true);
        config.consume_fuel(true);
        let engine = Engine::new(&config).map_err(|e| e.to_string())?;
        let component = Component::from_binary(&engine, bytes).map_err(|e| e.to_string())?;
        let mut linker: Linker<HostState> = Linker::new(&engine);
        bindings::spice::plugin::host::add_to_linker::<HostState, HostState>(
            &mut linker,
            |state: &mut HostState| state,
        )
        .map_err(|e| e.to_string())?;
        let mut store = Store::new(&engine, HostState::default());
        store.limiter(|state| &mut state.limits);
        store.set_fuel(FUEL_PER_CALL).map_err(|e| e.to_string())?;
        let plugin =
            Plugin::instantiate(&mut store, &component, &linker).map_err(|e| e.to_string())?;
        Ok(Self { store, plugin })
    }

    pub fn set_frame_context(&mut self, frame: FrameContext) {
        self.store.data_mut().frame = frame;
    }

    pub fn frame_context(&self) -> &FrameContext {
        &self.store.data().frame
    }

    pub fn set_options(&mut self, options: Vec<PluginOption>) {
        self.store.data_mut().options = options;
    }

    /// Load a component from a file on the native host.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
        Self::from_bytes(&bytes)
    }

    pub fn info(&mut self) -> Result<PluginInfo, String> {
        self.plugin
            .spice_plugin_plugin_api()
            .call_info(&mut self.store)
            .map_err(|e| e.to_string())
    }

    pub fn configure(&mut self, options: Vec<PluginOption>) -> Result<(), String> {
        self.store.data_mut().options = options.clone();
        self.plugin
            .spice_plugin_plugin_api()
            .call_configure(&mut self.store, &options)
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())
    }

    pub fn on_event(&mut self, event: Event) -> Result<Action, String> {
        self.plugin
            .spice_plugin_plugin_api()
            .call_on_event(&mut self.store, &event)
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())
    }

    pub fn invoke(
        &mut self,
        operation: String,
        arguments: Vec<PluginOption>,
    ) -> Result<Vec<Metric>, String> {
        self.plugin
            .spice_plugin_plugin_api()
            .call_invoke(&mut self.store, &operation, &arguments)
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())
    }

    pub fn logs(&self) -> &[String] {
        &self.store.data().logs
    }
}
