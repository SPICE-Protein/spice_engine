//! Typed command metadata shared by SPICE Engine frontends and extensions.

use super::parse::METRIC_CATALOG;
use crate::engine::SpiceEngine;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandValueType {
    String,
    Integer,
    Float,
    Boolean,
    Path,
    Metric,
    Selection,
    Enum,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandArgument {
    pub name: String,
    pub value_type: CommandValueType,
    pub positional: bool,
    pub required: bool,
    pub description: String,
    pub choices: Vec<String>,
}

impl CommandArgument {
    pub fn positional(
        name: impl Into<String>,
        value_type: CommandValueType,
        description: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            value_type,
            positional: true,
            required: true,
            description: description.into(),
            choices: Vec::new(),
        }
    }

    pub fn option(
        name: impl Into<String>,
        value_type: CommandValueType,
        description: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            value_type,
            positional: false,
            required: false,
            description: description.into(),
            choices: Vec::new(),
        }
    }

    pub fn with_choices(mut self, choices: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.choices = choices.into_iter().map(Into::into).collect();
        self.value_type = CommandValueType::Enum;
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandSpec {
    pub verb: String,
    pub aliases: Vec<String>,
    pub summary: String,
    pub arguments: Vec<CommandArgument>,
    pub examples: Vec<String>,
}

impl CommandSpec {
    pub fn new(verb: impl Into<String>, summary: impl Into<String>) -> Self {
        Self {
            verb: verb.into(),
            aliases: Vec::new(),
            summary: summary.into(),
            arguments: Vec::new(),
            examples: Vec::new(),
        }
    }

    pub fn alias(mut self, alias: impl Into<String>) -> Self {
        self.aliases.push(alias.into());
        self
    }

    pub fn argument(mut self, argument: CommandArgument) -> Self {
        self.arguments.push(argument);
        self
    }

    pub fn example(mut self, example: impl Into<String>) -> Self {
        self.examples.push(example.into());
        self
    }
}

pub trait CommandHandler: Send + Sync {
    fn execute(
        &self,
        engine: &mut SpiceEngine,
        session: &mut super::CommandSession,
        arguments: &[String],
    ) -> Result<super::CommandReport, String>;
}

#[derive(Clone)]
pub struct RegisteredCommand {
    pub spec: CommandSpec,
    pub handler: Arc<dyn CommandHandler>,
}

impl std::fmt::Debug for RegisteredCommand {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RegisteredCommand")
            .field("spec", &self.spec)
            .finish()
    }
}

#[derive(Debug, Clone, Default)]
pub struct CommandSchema {
    commands: Vec<CommandSpec>,
    registered: Vec<RegisteredCommand>,
}

impl CommandSchema {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, spec: CommandSpec) -> Result<(), String> {
        self.validate_spec(&spec)?;
        self.commands.push(spec);
        self.commands.sort_by(|a, b| a.verb.cmp(&b.verb));
        Ok(())
    }

    pub fn register_handler(
        &mut self,
        spec: CommandSpec,
        handler: Arc<dyn CommandHandler>,
    ) -> Result<(), String> {
        self.register(spec.clone())?;
        self.registered.push(RegisteredCommand { spec, handler });
        Ok(())
    }

    fn validate_spec(&self, spec: &CommandSpec) -> Result<(), String> {
        let names =
            std::iter::once(spec.verb.as_str()).chain(spec.aliases.iter().map(String::as_str));
        for name in names {
            if name.trim().is_empty()
                || !name
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
            {
                return Err(format!("invalid command name '{name}'"));
            }
            if self.commands.iter().any(|c| {
                c.verb.eq_ignore_ascii_case(name)
                    || c.aliases.iter().any(|a| a.eq_ignore_ascii_case(name))
            }) {
                return Err(format!("command '{name}' is already registered"));
            }
        }
        if spec.arguments.iter().any(|a| a.name.trim().is_empty()) {
            return Err(format!(
                "command '{}' has an argument with an empty name",
                spec.verb
            ));
        }
        Ok(())
    }

    pub fn commands(&self) -> &[CommandSpec] {
        &self.commands
    }

    pub fn find(&self, name: &str) -> Option<&CommandSpec> {
        self.commands.iter().find(|c| {
            c.verb.eq_ignore_ascii_case(name)
                || c.aliases.iter().any(|a| a.eq_ignore_ascii_case(name))
        })
    }

    pub fn handler(&self, name: &str) -> Option<&Arc<dyn CommandHandler>> {
        self.registered
            .iter()
            .find(|c| {
                c.spec.verb.eq_ignore_ascii_case(name)
                    || c.spec.aliases.iter().any(|a| a.eq_ignore_ascii_case(name))
            })
            .map(|c| &c.handler)
    }

    pub fn validate_arguments(&self, name: &str, arguments: &[String]) -> Result<(), String> {
        let spec = self
            .find(name)
            .ok_or_else(|| format!("unknown command '{name}'"))?;
        let positional = spec
            .arguments
            .iter()
            .filter(|a| a.positional && a.required)
            .count();
        let supplied_positional = arguments.iter().filter(|a| !a.contains('=')).count();
        if supplied_positional < positional {
            return Err(format!(
                "command '{}' requires at least {positional} positional argument(s)",
                spec.verb
            ));
        }
        for argument in arguments
            .iter()
            .filter_map(|a| a.split_once('=').map(|(k, v)| (k, v)))
        {
            let Some(spec_arg) = spec
                .arguments
                .iter()
                .find(|a| a.name.eq_ignore_ascii_case(argument.0))
            else {
                continue;
            };
            if !spec_arg.choices.is_empty()
                && !spec_arg
                    .choices
                    .iter()
                    .any(|choice| choice.eq_ignore_ascii_case(argument.1))
            {
                return Err(format!(
                    "invalid value '{}' for {} (choices: {})",
                    argument.1,
                    spec_arg.name,
                    spec_arg.choices.join(", ")
                ));
            }
        }
        Ok(())
    }

    pub fn verbs(&self) -> Vec<String> {
        self.commands.iter().map(|c| c.verb.clone()).collect()
    }

    pub fn help_lines(&self) -> Vec<String> {
        let mut out = vec!["SPICE Engine commands:".to_string()];
        for command in &self.commands {
            let aliases = if command.aliases.is_empty() {
                String::new()
            } else {
                format!(" [{}]", command.aliases.join(", "))
            };
            out.push(format!(
                "  {:<14}{} — {}",
                command.verb, aliases, command.summary
            ));
        }
        out
    }

    pub fn completion(&self, prefix: &str) -> Vec<String> {
        let prefix = prefix.to_ascii_lowercase();
        self.commands
            .iter()
            .flat_map(|c| std::iter::once(c.verb.clone()).chain(c.aliases.iter().cloned()))
            .filter(|name| name.to_ascii_lowercase().starts_with(&prefix))
            .collect()
    }

    pub fn completion_for_line(&self, line: &str) -> Vec<String> {
        let parts: Vec<_> = line.split_whitespace().collect();
        if parts.len() <= 1 && !line.ends_with(char::is_whitespace) {
            return self.completion(parts.first().copied().unwrap_or(""));
        }
        let verb = parts.first().copied().unwrap_or("");
        let current = if line.ends_with(char::is_whitespace) {
            ""
        } else {
            parts.last().copied().unwrap_or("")
        };
        let Some(spec) = self.find(verb) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for argument in &spec.arguments {
            if !argument.positional {
                out.push(format!("{}=", argument.name));
                for choice in &argument.choices {
                    out.push(format!("{}={choice}", argument.name));
                }
            } else if !argument.choices.is_empty() {
                out.extend(argument.choices.iter().cloned());
            }
        }
        out.into_iter()
            .filter(|item| {
                item.to_ascii_lowercase()
                    .starts_with(&current.to_ascii_lowercase())
            })
            .collect()
    }
}

/// Metadata for all built-in SPICE Engine commands. Parsing and execution stay
/// in their existing modules; this schema is the shared discovery and extension
/// contract used by TUI, REPL, scripts, WebAssembly, Python, and plugins.
pub fn builtin_command_schema() -> CommandSchema {
    let mut schema = CommandSchema::new();
    let specs = [
        CommandSpec::new("open", "Load and prepare a PDB or mmCIF structure")
            .argument(CommandArgument::positional(
                "path",
                CommandValueType::Path,
                "Input structure path",
            ))
            .argument(
                CommandArgument::option(
                    "repair",
                    CommandValueType::Enum,
                    "Missing sidechain policy",
                )
                .with_choices(["auto", "none"]),
            )
            .argument(
                CommandArgument::option(
                    "forcefield",
                    CommandValueType::Enum,
                    "MD force-field family",
                )
                .with_choices(["amber19", "charmm36m", "martini3"]),
            )
            .argument(
                CommandArgument::option("water", CommandValueType::Enum, "Rigid water model")
                    .with_choices(["opc", "tip3p", "tip4p", "spce"]),
            ),
        CommandSpec::new("open_pdb", "Download and prepare a structure from RCSB PDB")
            .alias("open-pdb"),
        CommandSpec::new("equilibrate", "Run a temperature equilibration protocol"),
        CommandSpec::new("run", "Advance the simulation").argument(CommandArgument::option(
            "steps",
            CommandValueType::Integer,
            "Number of steps",
        )),
        CommandSpec::new("repeat", "Repeat a command a bounded number of times").alias("loop"),
        CommandSpec::new("step", "Advance one or more integration steps"),
        CommandSpec::new("pause", "Pause the TUI run loop"),
        CommandSpec::new("resume", "Resume the TUI run loop"),
        CommandSpec::new("reset", "Reset velocities or pseudo-labels"),
        CommandSpec::new("set", "Set a runtime simulation parameter"),
        CommandSpec::new("restraint", "Add or clear distance restraints"),
        CommandSpec::new("plot", "Configure plot subscriptions"),
        CommandSpec::new("watch", "Configure live metric subscriptions").argument(
            CommandArgument::positional("metric", CommandValueType::Metric, "Metric name"),
        ),
        CommandSpec::new("measure", "Read metrics from the current frame").argument(
            CommandArgument::positional("metric", CommandValueType::Metric, "Metric name"),
        ),
        CommandSpec::new("pockets", "Detect binding pockets"),
        CommandSpec::new("analyze", "Run a registered analyzer")
            .argument(CommandArgument::positional(
                "name",
                CommandValueType::String,
                "Analyzer name",
            ))
            .argument(CommandArgument::option(
                "selection",
                CommandValueType::Selection,
                "Atom selection expression",
            )),
        CommandSpec::new("select", "Resolve an atom selection expression").argument(
            CommandArgument::positional(
                "expression",
                CommandValueType::Selection,
                "Selection expression",
            ),
        ),
        CommandSpec::new("profiler", "Run a performance profiler (md or dock)").alias("profile"),
        CommandSpec::new(
            "benchmark",
            "Benchmark MD settings and print a recommended .secs script",
        )
        .alias("bench"),
        CommandSpec::new("dock", "Run small molecule docking"),
        CommandSpec::new("dock_ppi", "Run protein-protein docking"),
        CommandSpec::new("ppi_router", "Inspect or configure the PPI router"),
        CommandSpec::new("fep", "Run an alchemical free energy protocol").alias("alchemical"),
        CommandSpec::new("boresch", "Configure Boresch restraints"),
        CommandSpec::new("traj", "Configure trajectory recording"),
        CommandSpec::new("save", "Save a trajectory, frame, or checkpoint"),
        CommandSpec::new("load", "Load a checkpoint"),
        CommandSpec::new("restore", "Restore a checkpoint"),
        CommandSpec::new("let", "Set a workflow variable"),
        CommandSpec::new("vars", "List workflow variables").alias("env"),
        CommandSpec::new("if", "Conditionally execute one command"),
        CommandSpec::new("workflow", "Configure workflow execution policy"),
        CommandSpec::new("status", "Show engine status").alias("info"),
        CommandSpec::new("script", "Run a .secs script").alias("source"),
        CommandSpec::new("help", "Show command help").alias("?"),
        CommandSpec::new("quit", "Exit the frontend")
            .alias("exit")
            .alias("q"),
    ];
    for spec in specs {
        let _ = schema.register(spec);
    }
    schema
}

/// Completion candidates for built-in metric values, kept here so schema-aware
/// clients do not need to import the parser implementation.
pub fn metric_choices() -> Vec<String> {
    METRIC_CATALOG
        .iter()
        .map(|(_, name, _)| (*name).to_string())
        .collect()
}
