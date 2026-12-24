//! The stable WIT contract for SPICE Engine WebAssembly plugins.
//!
//! This crate owns the canonical `wit/` directory. Host and guest crates should
//! depend on this crate or copy the contract into their published package and
//! verify that the copy is byte-identical, following the Litz contract pattern.
#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

/// Contract package name and version.
pub const PACKAGE: &str = "spice:plugin@0.1.0";
/// Short host-visible ABI identifier.
pub const ABI: &str = "spice-plugin-1";
/// Exported world name.
pub const WORLD: &str = "plugin";

/// Directory containing the canonical WIT documents.
pub fn wit_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("wit")
}

/// Canonical plugin contract file.
pub fn wit_file() -> PathBuf {
    wit_dir().join("spice-plugin.wit")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contract_files_exist() {
        assert!(wit_file().is_file());
        let text = std::fs::read_to_string(wit_file()).expect("read WIT");
        assert!(text.contains("package spice:plugin@0.1.0"));
        assert!(text.contains("world plugin"));
    }

    #[test]
    fn contract_parses() {
        let mut resolve = wit_parser::Resolve::default();
        resolve.push_path(wit_file()).expect("WIT parses");
        assert!(
            resolve
                .packages
                .iter()
                .any(|(_, p)| p.name.to_string() == PACKAGE)
        );
    }

    #[test]
    fn sdk_copy_is_byte_identical_in_the_workspace() {
        let sdk = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../spice-wasm-plugin-sdk/wit/spice-plugin.wit");
        if sdk.is_file() {
            assert_eq!(
                std::fs::read(wit_file()).expect("canonical WIT"),
                std::fs::read(sdk).expect("SDK WIT"),
                "SDK WIT copy drifted from the canonical contract"
            );
        }
    }
}
