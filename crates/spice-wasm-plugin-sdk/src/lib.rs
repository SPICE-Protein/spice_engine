//! Guest SDK for SPICE Engine WASM Component Model plugins.
#![deny(unsafe_code)]

/// Generated bindings for the `spice:plugin@0.1.0` world.
#[allow(unsafe_code)]
pub mod abi {
    wit_bindgen::generate!({
        path: "wit",
        world: "plugin",
        pub_export_macro: true,
    });
}

pub use abi::exports::spice::plugin::plugin_api::Guest;
pub use abi::export;
pub use abi::spice::plugin::types::{
    Action, Event, FrameInfo, Metric, PluginInfo, PluginKind, PluginOption, Selection, Value,
};

pub mod host {
    use super::{FrameInfo, Selection};

    pub fn log(message: &str) {
        crate::abi::spice::plugin::host::log(message);
    }

    pub fn current_frame() -> FrameInfo {
        crate::abi::spice::plugin::host::current_frame()
    }

    pub fn select(expression: &str) -> Result<Selection, String> {
        crate::abi::spice::plugin::host::select(expression)
    }
}
