# spice-wasm-plugin-sdk

Guest SDK for SPICE Engine WebAssembly Component Model plugins.

The SDK owns the generated `wit-bindgen` bindings and re-exports the guest trait, export macro, contract records, and host capability helpers. Plugin crates should depend on this SDK instead of invoking `wit-bindgen` directly.

The contract is copied into this crate so a published plugin SDK remains self contained. The contract crate test keeps the copy synchronized in the source repository.
