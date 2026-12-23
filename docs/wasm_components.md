# SPICE WebAssembly Component Model

SPICE Engine now has two WebAssembly boundaries:

1. The existing raw `extern "C"` browser ABI under `src/web.rs` and `web/`. It remains the browser simulation API and keeps its current no-`wasm-bindgen` contract.
2. The new WIT-based Component Model plugin ABI under `crates/spice-wasm-contract/`. It is for sandboxed plugins and is independent of JavaScript and Rust ABI details.

## Crates

```text
crates/spice-wasm-contract/       canonical WIT contract
crates/spice-wasm-plugin-sdk/     guest bindings and export helpers
crates/spice-wasm-host/           native host loader and sandbox boundary
```

The contract is copied into the SDK so a published guest SDK is self-contained. `spice-wasm-contract` tests that the copy stays byte-identical.

## Plugin world

The package is `spice:plugin@0.1.0` and the world is `plugin`.

The guest exports:

- `info` for discovery;
- `configure` for typed options;
- `on-event` for runtime callbacks;
- `invoke` for analyzer, scorer, or workflow operations.

The host imports:

- bounded logging;
- typed options;
- frame metadata;
- bounded coordinate reads;
- selection resolution.

The host does not expose WASI, filesystem, network, wall clock, randomness, or raw engine pointers.

## Capability categories

The contract currently names these plugin categories:

- analyzer;
- metric-provider;
- selection-provider;
- runtime-callback;
- workflow-step;
- scorer.

They are intentionally broad enough for the next Command schema, Runtime callback, Analyzer registry, Selection language, and Workflow control work.

## Native host

`spice-wasm-host` uses Wasmtime's Component Model with fuel and a 64 MiB memory limit. It is a native host crate and is not part of the browser `wasm32-unknown-unknown` graph.

The browser raw ABI remains unchanged while the component host contract stabilizes. A later JS component loader can use the same WIT world without changing the raw `Sim` API.

## Guest SDK

A guest plugin should depend on `spice-wasm-plugin-sdk`, implement the generated `Guest` trait, and export the component using the SDK's `export!` macro. Plugin authors should not invoke `wit-bindgen` directly or maintain their own type definitions.

## Versioning

The host-visible ABI identifier is `spice-plugin-1`. A breaking WIT world change requires a new package/world or ABI identifier. Additive changes should be reviewed for Component Model compatibility before keeping the same ABI.
