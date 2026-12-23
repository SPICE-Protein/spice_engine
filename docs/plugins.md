# SPICE Engine plugin and extension model

SPICE Engine keeps the simulation core in Rust and exposes extension points around stable data contracts. The first plugin boundary is a Rust registry and trait API. A dynamic library ABI can be added later after the contracts and versioning rules have settled.

## What the other engines suggest

- GROMACS separates force providers, option providers, output providers, and setup callbacks behind an MD module boundary.
- NAMD makes configuration programmable and exposes callbacks for state reporting, analysis, and user forces.
- LAMMPS treats pair, fix, compute, region, run, minimize, and command styles as registry entries and supports dynamically loaded plugins.
- Desmond composes trajectory analyzers and shares expensive frame calculations between analyzers.
- Materials Studio combines scripting, GUI actions, server execution, and multi-step workflows.

SPICE should take the separation and composition ideas while keeping the core engine independent of a scripting runtime.

## Extension categories

### Structure and preparation

- `StructureLoader`: PDB, mmCIF, future formats, and repair policies.
- `StructureRepair`: altLoc selection, residue completion, protonation, topology checks.
- `StructureExporter`: PDB, mmCIF, trajectory frames, and diagnostic reports.

### Simulation

- `ForceProvider`: adds forces, energy, virial, and optional parameters.
- `IntegratorProvider`: defines an integration update and its runtime options.
- `ConstraintProvider`: applies geometric or positional constraints.
- `SamplerProvider`: enhanced sampling, replica workflows, or bias updates.
- `RuntimeCallback`: before step, after step, checkpoint, frame output, crash, and completion hooks.

### Analysis and docking

- `Analyzer`: consumes a frame or trajectory and returns typed results.
- `SelectionProvider`: resolves atom/residue/chain selections.
- `Scorer`: docking, PPI, rescoring, or ranking features.
- `Clusterer`: pose or trajectory clustering.
- `MetricProvider`: exposes scalar, vector, per atom, or time series metrics.

### Workflow and interface

- `CommandProvider`: adds commands and completion entries.
- `WorkflowStep`: a typed step usable from `.secs` and headless batch runs.
- `JobBackend`: local, thread pool, cluster, or remote execution.
- `ReportSink`: terminal, JSONL, table, or notebook output.

## Recommended lifecycle

```text
registered
  -> configured
  -> prepared
  -> attached to a session
  -> called at runtime
  -> checkpointed
  -> detached
```

Every extension should declare:

- a stable name and semantic version;
- required engine capabilities;
- accepted options with types and defaults;
- thread and GPU requirements;
- checkpoint state schema, if it keeps state;
- deterministic behavior and random seed handling;
- output schema and error recovery behavior.

## Command and TUI integration

Plugins should not parse raw terminal text themselves. They register a command schema containing:

- verb and aliases;
- positional arguments;
- `key=value` options;
- value completion;
- help topic and examples;
- validation before execution.

The TUI can then provide the same completion, help, and validation behavior as `.secs`, REPL, WebAssembly, and Python callers.

## ABI roadmap

1. Rust trait and registry API inside the crate.
2. Typed command schemas and callback events.
3. JSON/JSONL process plugins for analysis and workflow tasks.
4. Versioned dynamic library ABI only for extensions that need in-process performance.

The process plugin route is useful for Python or external tools without making the engine depend on their ABI. In-process plugins should be version checked and rejected when the engine major version or capability contract is incompatible.

## First implementation priorities

1. `Analyzer` and `MetricProvider` registry.
2. `RuntimeCallback` events with bounded callback cost.
3. `CommandProvider` schemas and contextual completion.
4. `StructureLoader` and `StructureRepair` registry.
5. `Scorer` registry for docking and PPI.
6. `ForceProvider` and `ConstraintProvider` after the force/energy ownership contract is finalized.
7. `JobBackend` for asynchronous local and remote workflows.
