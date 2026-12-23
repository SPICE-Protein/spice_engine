# spice-wasm-contract

The WIT contract shared by the SPICE Engine host and sandboxed WebAssembly plugins.

The contract is deliberately independent of Rust and JavaScript. A plugin compiled in Rust, C, C++, Go, or another Component Model language can implement the same world as long as it follows `wit/spice-plugin.wit`.

The current contract is a foundation for:

- analyzers and metric providers;
- selection providers;
- runtime callbacks;
- workflow steps;
- docking and PPI scorers.

The host does not expose filesystem, network, wall clock, randomness, or raw engine pointers to a plugin. Capabilities are explicit in the WIT world.
