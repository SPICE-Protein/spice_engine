use super::*;

fn with_engine_and_session<T>(
    handle: i32,
    f: impl FnOnce(&mut SpiceEngine, &mut crate::command::CommandSession) -> T,
) -> Result<T, String> {
    if handle <= 0 {
        return Err("invalid handle".into());
    }
    let idx = (handle - 1) as usize;
    ENGINES.with(|reg| {
        let mut reg = reg.borrow_mut();
        let engine = reg
            .get_mut(idx)
            .and_then(|s| s.as_mut())
            .ok_or_else(|| "invalid handle".to_string())?;
        CMD_SESSIONS.with(|sess| {
            let mut sess = sess.borrow_mut();
            let session = sess
                .get_mut(idx)
                .and_then(|s| s.as_mut())
                .ok_or_else(|| "invalid handle".to_string())?;
            Ok(f(engine, session))
        })
    })
}

/// Execute a single ChimeraX-style SPICE Engine Command line. OUT holds `CommandReport` JSON.
#[unsafe(no_mangle)]
pub extern "C" fn spice_run_command(handle: i32, cmd_ptr: *const u8, cmd_len: usize) -> i32 {
    guarded(|| {
        let cmd = match read_str(cmd_ptr, cmd_len) {
            Ok(s) => s.to_string(),
            Err(e) => return set_err(e),
        };
        match with_engine_and_session(handle, move |e, sess| sess.execute_line(e, &cmd)) {
            Ok(Ok(report)) => {
                set_out(&report.to_json());
                0
            }
            Ok(Err(msg)) => set_err(msg),
            Err(msg) => set_err(msg),
        }
    })
}

/// Execute a multi-line `.secs` (SPICE Engine Command Script) string. OUT holds `CommandReport` JSON.
#[unsafe(no_mangle)]
pub extern "C" fn spice_run_secs(handle: i32, script_ptr: *const u8, script_len: usize) -> i32 {
    guarded(|| {
        let script = match read_str(script_ptr, script_len) {
            Ok(s) => s.to_string(),
            Err(e) => return set_err(e),
        };
        match with_engine_and_session(handle, move |e, sess| sess.execute_secs(e, &script)) {
            Ok(Ok(reports)) => {
                let report = crate::command::CommandReport::merge(reports);
                set_out(&report.to_json());
                0
            }
            Ok(Err(msg)) => set_err(msg),
            Err(msg) => set_err(msg),
        }
    })
}

/// Command / metric autocomplete for SPICE Engine Command. OUT holds a JSON array of strings.
#[unsafe(no_mangle)]
pub extern "C" fn spice_complete_command(prefix_ptr: *const u8, prefix_len: usize) -> i32 {
    guarded(|| {
        let prefix = match read_str(prefix_ptr, prefix_len) {
            Ok(s) => s,
            Err(e) => return set_err(e),
        };
        let candidates = crate::command::complete_command(prefix);
        set_out(&json!(candidates));
        0
    })
}
