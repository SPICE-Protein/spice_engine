use super::*;

#[unsafe(no_mangle)]
pub extern "C" fn spice_rigid_scale_probe(handle: i32, lam: f64) -> i32 {
    guarded(|| {
        let out = with_engine(handle, move |e| {
            let dev = ComputationDevice::Cpu;
            e.state.debug_rigid_scale_probe(lam, &dev)
        });
        match out {
            Ok((u, w, p)) => {
                set_out(&json!({ "u_kcal": u, "virial_kcal": w, "pressure_bar": p }));
                0
            }
            Err(_) => set_err("invalid handle"),
        }
    })
}

// ---- control parity ------------------------------------------------------------

/// Hot integrator switch: "langevin_middle" (default gamma 0.5) |
/// "langevin_strong" (gamma 10) | "nve" (VerletVelocity, no thermostat —
/// energy-conservation probe).
#[unsafe(no_mangle)]
pub extern "C" fn spice_set_integrator(handle: i32, mode_ptr: *const u8, mode_len: usize) -> i32 {
    guarded(|| {
        let mode = match read_str(mode_ptr, mode_len) {
            Ok(s) => s.to_string(),
            Err(e) => return set_err(e),
        };
        let r = with_engine(handle, move |e| {
            let integrator = match mode.as_str() {
                "langevin_middle" => {
                    crate::engine::md_core::Integrator::LangevinMiddle { gamma: 0.5 }
                }
                "langevin_strong" => {
                    crate::engine::md_core::Integrator::LangevinMiddle { gamma: 10.0 }
                }
                "nve" => crate::engine::md_core::Integrator::VerletVelocity { thermostat: None },
                other => {
                    return Err(format!(
                        "unknown integrator mode '{other}' (langevin_middle | langevin_strong | nve)"
                    ));
                }
            };
            e.state.cfg.integrator = integrator;
            Ok(())
        });
        match r {
            Ok(Ok(())) => 0,
            Ok(Err(msg)) => set_err(msg),
            Err(_) => set_err("invalid handle"),
        }
    })
}

/// Arm the fail-fast trend monitor. IN JSON: {"preset":"rl_fail_fast"|"default"}
/// or knobs {"window","check_every","z_threshold","energy_floor_ps",
/// "rg_floor_ps","ss_floor_ps","skip_steps"}. Fires as `crashed=true` +
/// `trend_alarm` on the next step.
#[unsafe(no_mangle)]
pub extern "C" fn spice_set_trend(handle: i32, cfg_ptr: *const u8, cfg_len: usize) -> i32 {
    guarded(|| {
        let spec = match read_json(cfg_ptr, cfg_len) {
            Ok(v) => v,
            Err(e) => return set_err(e),
        };
        let g = |k: &str, d: f64| spec.get(k).and_then(|v| v.as_f64()).unwrap_or(d);
        let gu = |k: &str, d: usize| {
            spec.get(k)
                .and_then(|v| v.as_u64())
                .map(|x| x as usize)
                .unwrap_or(d)
        };
        let cfg = match spec.get("preset").and_then(|v| v.as_str()) {
            Some("rl_fail_fast") => crate::engine::TrendConfig::rl_fail_fast(),
            Some("default") => crate::engine::TrendConfig {
                enabled: true,
                ..Default::default()
            },
            Some(other) => {
                return set_err(format!(
                    "unknown trend preset '{other}' (rl_fail_fast | default, or pass knobs)"
                ));
            }
            None => crate::engine::TrendConfig {
                enabled: true,
                window: gu("window", 60),
                check_every: gu("check_every", 5),
                z_threshold: g("z_threshold", 3.0),
                energy_floor_ps: g("energy_floor_ps", 50.0),
                rg_floor_ps: g("rg_floor_ps", 0.1),
                ss_floor_ps: g("ss_floor_ps", 0.01),
            },
        };
        let skip = gu("skip_steps", 0);
        let r = with_engine(handle, move |e| e.set_trend_monitor_skip(cfg, skip));
        match r {
            Ok(()) => 0,
            Err(_) => set_err("invalid handle"),
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn spice_reset_trend(handle: i32) -> i32 {
    guarded(|| match with_engine(handle, |e| e.reset_trend()) {
        Ok(()) => 0,
        Err(_) => set_err("invalid handle"),
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn spice_clear_trend(handle: i32) -> i32 {
    guarded(|| match with_engine(handle, |e| e.clear_trend_monitor()) {
        Ok(()) => 0,
        Err(_) => set_err("invalid handle"),
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn spice_has_trend(handle: i32) -> i32 {
    guarded(
        || match with_engine_ref(handle, |e| e.has_trend_monitor()) {
            Ok(has) => {
                set_out(&json!({ "has": has }));
                0
            }
            Err(_) => set_err("invalid handle"),
        },
    )
}

/// Bisect knob: skip the Langevin thermostat on rigid water.
#[unsafe(no_mangle)]
pub extern "C" fn spice_set_skip_water_thermostat(handle: i32, skip: i32) -> i32 {
    guarded(|| {
        let r = with_engine(handle, move |e| {
            e.state.cfg.overrides.skip_water_thermostat = skip != 0;
        });
        match r {
            Ok(()) => 0,
            Err(_) => set_err("invalid handle"),
        }
    })
}

/// Harmonic distance restraint (AF3-style ligand coordination, SMD pulls).
#[unsafe(no_mangle)]
pub extern "C" fn spice_add_restraint(handle: i32, i0: u32, i1: u32, r0: f32, k: f32) -> i32 {
    guarded(|| {
        let r = with_engine(handle, move |e| {
            e.add_distance_restraint(i0 as usize, i1 as usize, r0, k)
        });
        match r {
            Ok(()) => 0,
            Err(_) => set_err("invalid handle"),
        }
    })
}

/// Re-target restraint #idx (the ramp of a steered pull); rc 1 = applied,
/// rc 0 = index out of range.
#[unsafe(no_mangle)]
pub extern "C" fn spice_update_restraint(handle: i32, idx: u32, r0: f32, k: f32) -> i32 {
    guarded(|| {
        let r = with_engine(handle, move |e| {
            e.update_distance_restraint(idx as usize, r0, k)
        });
        match r {
            Ok(true) => 1,
            Ok(false) => 0,
            Err(_) => set_err("invalid handle"),
        }
    })
}

/// Release ALL restraints — the unbiased window of quench-and-refold.
#[unsafe(no_mangle)]
pub extern "C" fn spice_clear_restraints(handle: i32) -> i32 {
    guarded(
        || match with_engine(handle, |e| e.clear_distance_restraints()) {
            Ok(()) => 0,
            Err(_) => set_err("invalid handle"),
        },
    )
}

/// Post-build equilibration (ffi `equilibrate`): NVT strain-relief ramp +
/// hold, barostat frozen. IN JSON (all optional): {"ramp_steps":300,
/// "t_start_k":100, "k_restraint":0, "hold_steps":100,
/// "restrain_hydrogens":false, "friction_gamma":10}. Runs `total` steps
/// SYNCHRONOUSLY — at ~12 ms/step (mini, single-thread scalar wasm) a
/// 400-step default ramp blocks the tab for ~5 s. OUT: observables JSON on
/// success; {"error": ...} if the system blows up mid-ramp. Resets the
/// metrics/pseudo-label history on success (same contract as native).
#[unsafe(no_mangle)]
pub extern "C" fn spice_equilibrate(handle: i32, cfg_ptr: *const u8, cfg_len: usize) -> i32 {
    guarded(|| {
        let spec = if cfg_len == 0 {
            json!({})
        } else {
            match read_json(cfg_ptr, cfg_len) {
                Ok(v) => v,
                Err(e) => return set_err(e),
            }
        };
        let d = crate::equilibrate::EquilConfig::default();
        let g = |k: &str, dflt: f32| {
            spec.get(k)
                .and_then(|v| v.as_f64())
                .map(|x| x as f32)
                .unwrap_or(dflt)
        };
        let gu = |k: &str, dflt: usize| {
            spec.get(k)
                .and_then(|v| v.as_u64())
                .map(|x| x as usize)
                .unwrap_or(dflt)
        };
        let cfg = crate::equilibrate::EquilConfig {
            ramp_steps: gu("ramp_steps", d.ramp_steps),
            t_start_k: g("t_start_k", d.t_start_k),
            k_restraint: g("k_restraint", d.k_restraint),
            hold_steps: gu("hold_steps", d.hold_steps),
            restrain_hydrogens: spec
                .get("restrain_hydrogens")
                .and_then(|v| v.as_bool())
                .unwrap_or(d.restrain_hydrogens),
            friction_gamma: g("friction_gamma", d.friction_gamma),
        };
        let r = with_engine(handle, move |e| {
            match crate::equilibrate::equilibrate(e, &cfg) {
                Ok(()) => Ok(observables(e)),
                Err(msg) => Err(msg),
            }
        });
        match r {
            Ok(Ok(o)) => {
                set_out(&o);
                0
            }
            Ok(Err(msg)) => set_err(msg),
            Err(_) => set_err("invalid handle"),
        }
    })
}

// ==== SPICE Engine Command & .secs batch script ================================

