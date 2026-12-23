use std::collections::{HashMap, VecDeque};
use std::io::{self, BufRead};
use std::sync::mpsc::{Receiver, Sender};
use std::thread;
use std::time::Duration;

use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
#[cfg(not(unix))]
use ratatui::DefaultTerminal;
use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::symbols::Marker;
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Axis, Block, Borders, Chart, Dataset, GraphType, List, ListItem, Paragraph, Row, Table,
};
use spice_engine::command::{CommandSession, OpenArgs, complete_command, metric_canonical_name};
use spice_engine::metrics::Metric;

use super::Cli;
use super::worker::{EngineStatus, UiSnapshot, WorkerCmd, WorkerMsg, WorkerState};
#[cfg(unix)]
use super::{TuiTerminalGuard, close, dup, dup2, pipe};

pub(super) struct App {
    input: String,
    cursor: usize,
    history: Vec<String>,
    history_idx: Option<usize>,
    completions: Vec<String>,
    logs: VecDeque<String>,
    snapshot: UiSnapshot,
    series: HashMap<Metric, VecDeque<(f64, f64)>>,
    should_quit: bool,
}

impl App {
    fn new() -> Self {
        let mut logs = VecDeque::with_capacity(200);
        logs.push_back(
            "SPICE Engine TUI ready. Type `open <file.pdb|file.cif> [repair=auto]`, `open_pdb <id>`, or `help`, Tab to autocomplete.".into(),
        );
        Self {
            input: String::new(),
            cursor: 0,
            history: Vec::new(),
            history_idx: None,
            completions: Vec::new(),
            logs,
            snapshot: UiSnapshot {
                loaded: false,
                structure_name: "(none)".into(),
                n_atoms: 0,
                n_residues: 0,
                step_count: 0,
                time_ps: 0.0,
                running: false,
                engine_status: EngineStatus::Idle,
                traj_enabled: false,
                snapshot_count: 0,
                crashed: None,
                plot_metrics: vec![Metric::PotentialEnergyKcal, Metric::SoluteTemperatureK],
                watch_values: Vec::new(),
                new_points: Vec::new(),
                plot_window: 300,
            },
            series: HashMap::new(),
            should_quit: false,
        }
    }

    fn push_log(&mut self, msg: String) {
        if self.logs.len() >= 200 {
            self.logs.pop_front();
        }
        self.logs.push_back(msg);
    }

    fn clear_logs(&mut self) {
        self.logs.clear();
        self.logs.push_back("Log cleared. Type `help` for commands.".into());
    }

    fn cursor_left(&mut self) {
        if self.cursor > 0 {
            self.cursor = self.input[..self.cursor]
                .char_indices()
                .last()
                .map(|(i, _)| i)
                .unwrap_or(0);
        }
    }

    fn cursor_right(&mut self) {
        if self.cursor < self.input.len() {
            self.cursor += self.input[self.cursor..]
                .chars()
                .next()
                .map(char::len_utf8)
                .unwrap_or(0);
        }
    }

    fn backspace(&mut self) {
        if self.cursor > 0 {
            let prev = self.input[..self.cursor]
                .char_indices()
                .last()
                .map(|(i, _)| i)
                .unwrap_or(0);
            self.input.drain(prev..self.cursor);
            self.cursor = prev;
            self.completions.clear();
        }
    }

    fn apply_snapshot(&mut self, snap: UiSnapshot) {
        let win = snap.plot_window.max(10);
        for &(m, x, y) in &snap.new_points {
            let buf = self.series.entry(m).or_default();
            buf.push_back((x, y));
            while buf.len() > win {
                buf.pop_front();
            }
        }
        self.snapshot = snap;
    }

    fn apply_completion(&mut self) {
        let cands = complete_command(&self.input);
        if cands.is_empty() {
            self.completions.clear();
            return;
        }
        if cands.len() == 1 {
            self.replace_last_token(&cands[0]);
            self.completions.clear();
        } else {
            // Fill longest common prefix if helpful
            if let Some(lcp) = longest_common_prefix(&cands) {
                let last_len = self
                    .input
                    .split_whitespace()
                    .last()
                    .map(|s| s.len())
                    .unwrap_or(0);
                let ends_ws = self.input.ends_with(char::is_whitespace);
                if !ends_ws && lcp.len() > last_len {
                    self.replace_last_token(&lcp);
                }
            }
            self.completions = cands;
        }
    }

    fn replace_last_token(&mut self, replacement: &str) {
        if self.input.ends_with(char::is_whitespace) || self.input.trim().is_empty() {
            self.input.push_str(replacement);
        } else if let Some(idx) = self.input.rfind(char::is_whitespace) {
            self.input.truncate(idx + 1);
            self.input.push_str(replacement);
        } else {
            self.input = replacement.to_string();
        }
        self.cursor = self.input.len();
    }
}

pub(super) fn longest_common_prefix(items: &[String]) -> Option<String> {
    let first = items.first()?;
    let mut prefix = first.clone();
    for s in &items[1..] {
        while !s
            .to_ascii_lowercase()
            .starts_with(&prefix.to_ascii_lowercase())
        {
            prefix.pop()?;
        }
    }
    Some(prefix)
}

pub(super) fn run_tui_loop<W: io::Write>(
    terminal: &mut ratatui::Terminal<ratatui::backend::CrosstermBackend<W>>,
    cmd_tx: Sender<WorkerCmd>,
    msg_rx: Receiver<WorkerMsg>,
) -> std::io::Result<()> {
    let mut app = App::new();

    while !app.should_quit {
        while let Ok(msg) = msg_rx.try_recv() {
            match msg {
                WorkerMsg::Log(line) => app.push_log(line),
                WorkerMsg::EngineStatus(st) => app.snapshot.engine_status = st,
                WorkerMsg::Snapshot(snap) => app.apply_snapshot(snap),
                WorkerMsg::Quit => app.should_quit = true,
            }
        }

        terminal.draw(|f| draw_ui(f, &app))?;

        if event::poll(Duration::from_millis(40))? {
            if let Event::Key(key) = event::read()? {
                if key.kind != KeyEventKind::Press {
                    continue;
                }
                if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('c') {
                    let _ = cmd_tx.send(WorkerCmd::Shutdown);
                    break;
                }
                if key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char('l') {
                    app.clear_logs();
                    continue;
                }
                if key.code == KeyCode::F(1) {
                    app.push_log("Keys: Enter execute · Tab complete · ↑/↓ history · Ctrl+L clear log · Ctrl+P run/pause · Ctrl+N step · Ctrl+C quit".into());
                    continue;
                }
                match key.code {
                    KeyCode::Enter => {
                        let line = app.input.trim().to_string();
                        app.input.clear();
                        app.cursor = 0;
                        app.completions.clear();
                        app.history_idx = None;
                        if !line.is_empty() {
                            app.history.push(line.clone());
                            app.push_log(format!("> {line}"));
                            let _ = cmd_tx.send(WorkerCmd::ExecuteLine(line));
                        }
                    }
                    KeyCode::Tab => {
                        app.apply_completion();
                    }
                    KeyCode::Up => {
                        if !app.history.is_empty() {
                            let next = match app.history_idx {
                                None => app.history.len() - 1,
                                Some(0) => 0,
                                Some(i) => i - 1,
                            };
                            app.history_idx = Some(next);
                            app.input = app.history[next].clone();
                            app.cursor = app.input.len();
                        }
                    }
                    KeyCode::Down => {
                        if let Some(i) = app.history_idx {
                            if i + 1 < app.history.len() {
                                app.history_idx = Some(i + 1);
                                app.input = app.history[i + 1].clone();
                            } else {
                                app.history_idx = None;
                                app.input.clear();
                            }
                            app.cursor = app.input.len();
                        }
                    }
                    KeyCode::Left => app.cursor_left(),
                    KeyCode::Right => app.cursor_right(),
                    KeyCode::Backspace => app.backspace(),
                    KeyCode::Char(' ') if app.input.is_empty() => {
                        let _ = cmd_tx.send(WorkerCmd::TogglePause);
                    }
                    KeyCode::Char('p') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                        let _ = cmd_tx.send(WorkerCmd::TogglePause);
                    }
                    KeyCode::Char('n') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                        let _ = cmd_tx.send(WorkerCmd::StepOnce);
                    }
                    KeyCode::Char(c) => {
                        app.input.insert(app.cursor, c);
                        app.cursor += c.len_utf8();
                        app.completions.clear();
                    }
                    KeyCode::Esc => {
                        app.completions.clear();
                    }
                    _ => {}
                }
            }
        }
    }
    Ok(())
}

pub(super) fn draw_ui(f: &mut ratatui::Frame, app: &App) {
    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(10),
            Constraint::Length(if app.completions.is_empty() { 3 } else { 4 }),
        ])
        .split(f.area());

    // 1. Header bar
    let status = match &app.snapshot.engine_status {
        EngineStatus::Crashed(err) => Span::styled(
            format!(" Engine: CRASHED: {err} "),
            Style::default()
                .fg(Color::White)
                .bg(Color::Red)
                .add_modifier(Modifier::BOLD),
        ),
        EngineStatus::Idle => Span::styled(
            " Engine: IDLE ",
            Style::default().fg(Color::Black).bg(Color::DarkGray),
        ),
        EngineStatus::Downloading(id) => Span::styled(
            format!(" Engine: DOWNLOADING {id} "),
            Style::default()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
        EngineStatus::Building => Span::styled(
            " Engine: BUILDING ",
            Style::default()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
        EngineStatus::Loading => Span::styled(
            " Engine: LOADING ",
            Style::default()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
        EngineStatus::Equilibrating => Span::styled(
            " Engine: EQUILIBRATING ",
            Style::default()
                .fg(Color::White)
                .bg(Color::Magenta)
                .add_modifier(Modifier::BOLD),
        ),
        EngineStatus::Running => Span::styled(
            " Engine: RUNNING ",
            Style::default()
                .fg(Color::Black)
                .bg(Color::Green)
                .add_modifier(Modifier::BOLD),
        ),
        EngineStatus::Paused => Span::styled(
            " Engine: PAUSED ",
            Style::default()
                .fg(Color::Black)
                .bg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        ),
        EngineStatus::Saving => Span::styled(
            " Engine: SAVING ",
            Style::default()
                .fg(Color::White)
                .bg(Color::Blue)
                .add_modifier(Modifier::BOLD),
        ),
        EngineStatus::Docking => Span::styled(
            " Engine: DOCKING ",
            Style::default()
                .fg(Color::White)
                .bg(Color::Magenta)
                .add_modifier(Modifier::BOLD),
        ),
    };

    let traj_badge = if app.snapshot.traj_enabled {
        Span::styled(
            format!(" TRAJ ON ({}) ", app.snapshot.snapshot_count),
            Style::default().fg(Color::Black).bg(Color::Cyan),
        )
    } else {
        Span::styled(" TRAJ OFF ", Style::default().fg(Color::DarkGray))
    };

    let header_line = Line::from(vec![
        Span::styled(
            format!(" SPICE Engine v{} ", env!("CARGO_PKG_VERSION")),
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw("│ "),
        Span::raw(format!(
            "{} ({} res, {} atoms) ",
            app.snapshot.structure_name, app.snapshot.n_residues, app.snapshot.n_atoms
        )),
        Span::raw("│ "),
        Span::raw(format!(
            "step {} · {:.3} ps ",
            app.snapshot.step_count, app.snapshot.time_ps
        )),
        Span::raw("│ "),
        status,
        Span::raw(" "),
        traj_badge,
    ]);
    let header = Paragraph::new(header_line).block(
        Block::default()
            .borders(Borders::ALL)
            .title(" Status [Space Run/Pause · Ctrl+N Step · Ctrl+L Clear log · F1 Help · Ctrl+C Quit] "),
    );
    f.render_widget(header, outer[0]);

    // 2. Main area: Plot (left) + Watch & Logs (right)
    let body = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(65), Constraint::Percentage(35)])
        .split(outer[1]);

    draw_plot(f, body[0], app);

    let right = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Percentage(55), Constraint::Percentage(45)])
        .split(body[1]);

    // Watch table
    let rows: Vec<Row> = app
        .snapshot
        .watch_values
        .iter()
        .map(|(k, v)| Row::new(vec![k.clone(), v.clone()]))
        .collect();
    let table = Table::new(
        rows,
        [Constraint::Percentage(52), Constraint::Percentage(48)],
    )
    .block(
        Block::default()
            .borders(Borders::ALL)
            .title(" Watch Metrics "),
    )
    .column_spacing(1);
    f.render_widget(table, right[0]);

    // Logs
    let log_items: Vec<ListItem> = app
        .logs
        .iter()
        .rev()
        .take(50)
        .rev()
        .map(|l| {
            let style = if l.starts_with("ERROR") || l.starts_with("CRASHED") {
                Style::default().fg(Color::Red)
            } else if l.starts_with('>') {
                Style::default().fg(Color::Cyan)
            } else {
                Style::default()
            };
            ListItem::new(Line::from(Span::styled(l.as_str(), style)))
        })
        .collect();
    let logs = List::new(log_items).block(Block::default().borders(Borders::ALL).title(" Log "));
    f.render_widget(logs, right[1]);

    // 3. Command input bar (+ optional completion hint)
    let mut cmd_lines = Vec::new();
    if !app.completions.is_empty() {
        let preview = app
            .completions
            .iter()
            .take(8)
            .cloned()
            .collect::<Vec<_>>()
            .join("  ");
        cmd_lines.push(Line::from(Span::styled(
            format!("Tab completions: {preview}"),
            Style::default().fg(Color::DarkGray),
        )));
    }
    cmd_lines.push(Line::from(vec![
        Span::styled(
            "> ",
            Style::default()
                .fg(Color::Green)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(&app.input),
    ]));
    let cmd_box = Paragraph::new(cmd_lines).block(
        Block::default()
            .borders(Borders::ALL)
            .title(" SPICE Engine Command (Enter execute · Tab complete · ↑/↓ history) "),
    );
    f.render_widget(cmd_box, outer[2]);

    let cursor_y = outer[2].y + 1 + if app.completions.is_empty() { 0 } else { 1 };
    let cursor_x = outer[2].x + 3 + app.cursor as u16;
    f.set_cursor_position((cursor_x.min(outer[2].right().saturating_sub(2)), cursor_y));
}

pub(super) fn draw_plot(f: &mut ratatui::Frame, area: ratatui::layout::Rect, app: &App) {
    let palette = [
        Color::Cyan,
        Color::Yellow,
        Color::Green,
        Color::Magenta,
        Color::Red,
    ];

    let mut owned_data: Vec<(String, Vec<(f64, f64)>, Color)> = Vec::new();
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;

    for (idx, m) in app.snapshot.plot_metrics.iter().enumerate() {
        if let Some(buf) = app.series.get(m) {
            if !buf.is_empty() {
                let pts: Vec<(f64, f64)> = buf.iter().copied().collect();
                for &(x, y) in &pts {
                    x_min = x_min.min(x);
                    x_max = x_max.max(x);
                    y_min = y_min.min(y);
                    y_max = y_max.max(y);
                }
                owned_data.push((
                    metric_canonical_name(*m).to_string(),
                    pts,
                    palette[idx % palette.len()],
                ));
            }
        }
    }

    if owned_data.is_empty() {
        let msg = Paragraph::new(vec![
            Line::from(""),
            Line::from("  No time-series points yet."),
            Line::from("  1. `open data/2LYZ.cif` or `open_pdb 2LYZ`"),
            Line::from("  2. `equilibrate` or `run` (or press Space)"),
            Line::from("  3. `plot add PotentialEnergyKcal Rg` or `plot preset thermo`"),
            Line::from("  Profile the MD step: `profiler md` (see `help profiler`)"),
        ])
        .block(Block::default().borders(Borders::ALL).title(" Live Plot "));
        f.render_widget(msg, area);
        return;
    }

    if (x_max - x_min).abs() < 1e-9 {
        x_min -= 0.1;
        x_max += 0.1;
    }
    if (y_max - y_min).abs() < 1e-9 {
        y_min -= 1.0;
        y_max += 1.0;
    } else {
        let pad = (y_max - y_min) * 0.08;
        y_min -= pad;
        y_max += pad;
    }

    let datasets: Vec<Dataset> = owned_data
        .iter()
        .map(|(name, pts, color)| {
            Dataset::default()
                .name(name.as_str())
                .marker(Marker::Braille)
                .graph_type(GraphType::Line)
                .style(Style::default().fg(*color))
                .data(pts)
        })
        .collect();

    let chart = Chart::new(datasets)
        .block(Block::default().borders(Borders::ALL).title(" Live Plot "))
        .x_axis(
            Axis::default()
                .title("Time (ps)")
                .bounds([x_min, x_max])
                .labels([format!("{x_min:.2}"), format!("{x_max:.2}")]),
        )
        .y_axis(
            Axis::default()
                .bounds([y_min, y_max])
                .labels([format!("{y_min:.2}"), format!("{y_max:.2}")]),
        );
    f.render_widget(chart, area);
}

pub(super) fn init_worker_state_from_cli(cli: &Cli, tx: &Sender<WorkerMsg>) -> WorkerState {
    let mut state = WorkerState {
        param_set: None,
        engine: None,
        session: CommandSession::default(),
        structure_name: String::from("(none)"),
        running: false,
        crashed: None,
    };
    if let Some(ref state_path) = cli.state {
        state.handle_load_state(state_path, tx);
    } else if let Some(ref cif) = cli.cif {
        state.handle_open(
            &OpenArgs {
                path: cif.display().to_string(),
                ph: cli.ph,
                temp_k: cli.temp,
                pressure_bar: cli.pressure,
                ionic_strength_m: cli.ionic,
                box_pad_a: cli.box_pad,
                ..Default::default()
            },
            tx,
        );
    }
    state
}

#[cfg(unix)]
pub(super) fn run_tui_with_redirect(
    cmd_tx: Sender<WorkerCmd>,
    msg_tx: Sender<WorkerMsg>,
    msg_rx: Receiver<WorkerMsg>,
) -> io::Result<()> {
    use std::os::unix::io::FromRawFd;

    let tty_fd = unsafe { dup(1) };
    let saved_stdout = unsafe { dup(1) };
    let saved_stderr = unsafe { dup(2) };
    if tty_fd < 0 || saved_stdout < 0 || saved_stderr < 0 {
        unsafe {
            if tty_fd >= 0 {
                close(tty_fd);
            }
            if saved_stdout >= 0 {
                close(saved_stdout);
            }
            if saved_stderr >= 0 {
                close(saved_stderr);
            }
        }
        return Err(io::Error::last_os_error());
    }

    let mut fds = [0i32; 2];
    if unsafe { pipe(fds.as_mut_ptr()) } != 0 {
        let err = io::Error::last_os_error();
        unsafe {
            close(tty_fd);
            close(saved_stdout);
            close(saved_stderr);
        }
        return Err(err);
    }
    let (read_fd, write_fd) = (fds[0], fds[1]);

    unsafe {
        dup2(write_fd, 1);
        dup2(write_fd, 2);
        close(write_fd);
    }

    let read_file = unsafe { std::fs::File::from_raw_fd(read_fd) };
    let pipe_reader = thread::spawn(move || {
        let mut reader = io::BufReader::new(read_file);
        let mut buf = String::new();
        while let Ok(n) = reader.read_line(&mut buf) {
            if n == 0 {
                break;
            }
            for seg in buf.split('\r') {
                let trimmed = seg.trim_end_matches(['\n', '\r', ' ', '\t']);
                if !trimmed.is_empty() {
                    let _ = msg_tx.send(WorkerMsg::Log(trimmed.to_string()));
                }
            }
            buf.clear();
        }
    });

    let tty_out = unsafe { std::fs::File::from_raw_fd(tty_fd) };
    let backend = ratatui::backend::CrosstermBackend::new(tty_out);
    let terminal = match ratatui::Terminal::new(backend) {
        Ok(t) => t,
        Err(e) => {
            unsafe {
                dup2(saved_stdout, 1);
                dup2(saved_stderr, 2);
                close(saved_stdout);
                close(saved_stderr);
            }
            let _ = pipe_reader.join();
            return Err(e);
        }
    };

    let mut guard = TuiTerminalGuard {
        terminal,
        saved_stdout,
        saved_stderr,
    };
    crossterm::terminal::enable_raw_mode()?;
    crossterm::execute!(
        guard.terminal.backend_mut(),
        crossterm::terminal::EnterAlternateScreen
    )?;

    let res = run_tui_loop(&mut guard.terminal, cmd_tx, msg_rx);
    drop(guard);
    let _ = pipe_reader.join();
    res
}
