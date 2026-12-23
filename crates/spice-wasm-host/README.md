# spice-wasm-host

Native host boundary for sandboxed SPICE Engine WebAssembly Component Model plugins.

The host deliberately exposes only the WIT interfaces from `spice-wasm-contract`. It does not provide WASI by default. Filesystem, network, wall clock, randomness, and engine pointers are not available to guests unless a future WIT capability explicitly adds them.
