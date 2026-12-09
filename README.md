# PUND rise-shape optimization: total work

Searches for the voltage-rise shape that switches a ferroelectric capacitor
with the least energy dissipated, while still switching it fully. Bayesian
optimization (Xopt constrained Expected Improvement) runs directly on the
instruments. Nothing is subtracted between pulses: every quantity is the
device's total current and energy.

This grew out of the `"total_work"` mode of
[Ferroelectric_PUND_trigger_sync_BO_useful](https://github.com/YuejunShen/Ferroelectric_PUND_trigger_sync_BO_useful)
(the P−U subtraction method, ΔP constraint; next to this folder locally); that mode is the `"pu"` scheme here, with the same data format.

> [!CAUTION]
> This program drives laboratory instruments and applies voltage to a connected
> device. Before enabling an output, review in `total_work_bo/config.py` the
> instrument addresses, channel scaling, current gain, electrode area, waveform
> timing and voltage limits. Validate the waveform and trigger on a scope
> without a device first.

## Method

Two pulse schemes, set by `PUNDWaveformConfig.scheme` (details in `total_work_bo/schemes.py`).
In both, P is the BO-shaped rise (`rise_time_s`) followed straight away by a
fall to 0 V: no flat top, so any switching the rise leaves undone shows up in
the constraint.

### `"cycle"` (default): reset + P

```text
reset (-amplitude, reset_pulse_width_s) -> gap1 (20 ns) -> P -> post-baseline (20 ns) -> next period
```

Each period ends in the state it started in (P switched up, the reset switches
back down), so the work over one period, `∫ V·I dt`, is all dissipated.

| Quantity | Definition | Role |
| --- | --- | --- |
| Period_work | `∫ V·I dt` over one whole period | measured |
| Reset_dissipation | ½ × the period work of the **reset reference** (P replaced by a positive reset, the reset's mirror image) | reference |
| **Work** | Period_work − Reset_dissipation: the dissipation of the arb protocol | **minimized** |
| Reset_charge | `−∫ I dt / area` over the reset pulse (its start to P's) | constraint |

- The reset reference is measured right before every linear rise (initial,
  drift and confirmation references). Its traces are `resetref_*`, and its
  values are `Reset_ref_work` and `Reset_ref_charge` on that linear rise's history row.
- **Feasible** if `Reset_charge ≥ full-switch reference × (1 − charge_relative_tolerance)`.
  The full-switch reference is the reset charge in the reset reference period, whose
  positive reset is a guaranteed full switch. Polarization that P leaves
  unswitched is not switched back by the reset, so the reset charge drops.
- The subtraction assumes the reset dissipates the same in both periods, which
  holds once P switches fully. A protocol that leaves P unswitched also makes the
  reset switch less, so its Work is too low and can be negative. Work is only
  meaningful for feasible protocols, which is what the constraint enforces.
- The two 20 ns gaps at 0 V let the AWG edges (~20 ns with the STEP filter)
  settle, so the reset charge picks up none of P's capacitive charge
  (~10 pF × the protocol's start or end voltage, a few % of the switching
  charge). Set `gap1_s`/`post_baseline_s` to 0 for none; `pre_baseline_s` is 0.
- The scope captures `scope_capture_periods + 1` periods: the period-work
  window starts at P's rise, and the reset window of the first period starts at
  the trace's edge.
- Checked offline against a simulated device (switching + 10 pF + leakage, the
  AWG edge, the 50 Ω sense resistor): for fully switching protocols, Period_work −
  Reset_dissipation equals `∫ V·I dt` over the P segment to 0.001 pJ. Not yet
  checked on hardware; the tolerance (0.02, ~2–3 % of the switching) should be
  set against the spread of `Reset_charge_NORM` over a run's linear rises.

### `"pu"`: reset + P + U

```text
reset (-amplitude) -> gap1 -> P -> gap2 -> U -> post-baseline
U = linear rise 0 -> amplitude (u_rise_time_s) -> flat top (pulse_width_s) -> fall
```

Gaps and fast edges (reset edges, P and U falls, `other_ramp_time_s`) are 20 ns
(2 AWG samples; runs before 2026-12-04 used 10 ns edges). U_charge depends on the
edge time (+9 % from 10 to 20 ns, `measure_ramp_timing.py`), so compare runs with
the same value.

| Quantity | Definition | Role |
| --- | --- | --- |
| Work | `∫ V·I_P dt` on every scope sample, over P's rise (switching + capacitive charging + leakage), or with `work_to_gap2_end` from P's start to U's start (through P's fall and gap2, so the capacitive energy given back on the fall is subtracted) | minimized |
| U_charge | `∫ I_U dt / area` over U's rise | constraint |
| P_rise_charge | `∫ I_P dt / area` over P's rise | logged only |

- U is the same linear drive after every protocol and at every τ: its rise
  lasts `u_rise_time_s` (default 1 µs), not `rise_time_s`. Charge its rise draws
  above the linear-rise reference's is polarization that P left unswitched.
  **Feasible** if `U_charge ≤ linear reference × (1 + charge_relative_tolerance)`.
- U's flat top balances the negative reset but is not integrated. On BTO_PLD219_2
  (τ = 1 µs) it adds ~35 pC of leakage to the ~14 pC rise but only ~3 % of the
  leftover switching.
- The linear reference grows with U's rise time, roughly `0.030 + 0.017·t[µs]` C/m² on
  BTO_PLD219_2 at 1.2 V (~10 pF of capacitive charge plus ~7 µA of leakage). With
  `u_rise_time_s` fixed it no longer changes across a τ sweep, so the tolerance is
  the same absolute allowance at every τ. Runs made before `u_rise_time_s` existed
  had U rise over `rise_time_s` (`PUNDWaveformConfig.from_saved` restores that).
- `u_rise_follows_p = True` makes U rise over `rise_time_s` again (also in a sweep:
  each run's U rise = its τ; `u_rise_time_s` is then unused). The linear reference
  then grows with τ as above, so at long τ the tolerance and the zero-offset wobble
  (±0.18 µA × τ) become large compared with the switching charge.
- Earlier `"pu"` runs used `pre_baseline_s = post_baseline_s = 2e-6`.

In both schemes, one rule (`feasible`) is used for BO, for the `feasible` column, and
for choosing and ranking the confirmation candidates. V has the sense-resistor
IR drop removed (`correct_voltage_for_sense_resistor`). I and V have the scope's zero offsets
`InstrumentConfig.current_zero_offset_a` and `voltage_zero_offset_v` removed. They are
never set by hand: every run measures both with the AWG on at 0 V at its start
(~10 s, same V/div as the run; the values used are in `run_config_*.json` and
`zero_offsets_*.json`; I0 ≈ +5.6–6.3 µA, V0 ≈ +4.1–5.6 mV on 2026-12-01/02), and a
measurement without them is refused. `expected_current_zero_offset_a` /
`expected_voltage_zero_offset_v` only trigger a warning when a run's values are
more than 2 µA / 2 mV off. V0 adds `V0·∫I dt` to Work, ~1 pJ per switch. Without it, an offset I0 adds `I0·∫V dt` to Work:
on BTO_PLD219_2 (I0 ≈ +5–10 µA at 20 mV/div) that was most of the linear-rise Work
at τ ≥ 10 µs, and BO went for protocols held at negative V.

## One run (`run_experiment.py`)

0. **Zero offsets** (always): the scope's I and V offsets with the
   AWG on at 0 V, used for the whole run.
1. **Warm-up:** `warmup_repeats` linear rises (+ `initial_warmup_repeats` at
   program start), saved to `warmup/` if `save_warmup`.
2. **Initial phase:** `linear_repeats` linear rises mixed with
   `initial_random_measurements` random shapes (`random_design="spread"`
   spans the whole voltage range).
3. **BO phase:** `bo_steps` constrained-EI steps. With
   `constraint_transform="log_deficit"` the GP models the log of the distance past
   full switching (`constraint_log_offset`), which stretches the region where
   feasible and infeasible differ by ~1 %.
   - **Drift correction:** a linear rise every `reference_interval` steps; each
     row is normalized against the linear rises around it (`reference_window`).
   - **No feasible point yet:** extra random shapes, up to
     `max_extra_random_measurements`; then the bound moves to the closest value reached.
4. **Confirmation:** the `confirm_top` lowest-Work feasible protocols are
   re-measured `confirm_repeats` times, shuffled, one linear reference per
   round, and ranked by mean Work in `confirm_summary_*.csv`. A candidate meets
   the target if its mean constraint charge is within the limit.
5. **Video** of the whole run (`bo_evolution_*.mp4`, needs FFmpeg).

## Install

Windows, Python ≥ 3.10, VISA (Keysight IO Libraries or NI-VISA), FFmpeg for MP4.

```powershell
python -m pip install -r requirements.txt   # matplotlib numpy packaging pandas pyvisa xopt
```

`run_in_xopt_env.ps1` runs `run_experiment.py` in the lab's Conda environment
(`bto-xopt-latest`); edit its path for another machine. Run every script from
this folder.

## Scripts

| Script | Purpose |
| --- | --- |
| `run_experiment.py` | One run with `total_work_bo/config.py`. |
| `settings_gui.py` | Settings window: every config value in one form (tabs per section), opens with the values saved last time (`last_settings.json`, only what differs from `config.py`), checks them on Save, and can start a run or sweep. `run_experiment.py`, sweeps and the measure scripts all use these saved values; a sweep's `SETTINGS` override them. |
| `measure_ramp_timing.py` | Timing check of the fast edges at several `other_ramp_time_s`: measured vs commanded 50 % crossings, interactive overlay of V and I per edge (`--plot <folder>` to reopen). |
| `measure_current_offset.py` | Stand-alone offset check (every run also measures its own): AWG on at 0 V, scope at run settings: prints the current- and voltage-channel offsets (to update the `expected_*` values behind the warning). |
| `run_parameter_sweep.py` | Grid sweep (settings at the top): every combination of the swept `SETTINGS` × `REPEATS`, repeats as the outer loop, into `<date>\SWEEP_NAME_<HHMM>\`. Resume with `START_RUN`/`RESUME_FOLDER`. After every run every sweep figure (`total_work_bo/plots/`, see below) are remade in a background process (`post_processing.log`), and once more after the last run. |
| `plot_sweep_results.py --sweep-folder <folder>` | Sweep summary, no hardware: `sweep_all_runs.csv`, `sweep_best_per_setting.csv` (constraint as `charge_*`), Work reduction vs x (best runs beyond the limit crossed out), absolute Work (log-log, power-law fit → `sweep_power_law_fit.csv`) and constraint charge vs x, best-protocol V, I_P and `∫I_P dt` vs t and t/τ. Unfinished runs are skipped. |
| `python -m total_work_bo.plots <folder> [--no-landscape] [--refit]` | Every sweep figure at once, no hardware: the sweep summary, the paper figures, the candidates (spread and shapes) and the landscape (what the sweep runs after each run). Each also alone: `python -m total_work_bo.plots.<module> <folder>`. |
| `python -m total_work_bo.plots.paper_figures <folder>` | Paper-style figures (Nature layout) of a "pu" rise-time sweep: `paper_fig1_summary` (best shape per τ; Work, reduction and U charge vs τ) and `paper_fig2_traces` (BO optimum vs linear rise: V, I, running Work, charge vs t/τ), with the plotted numbers as CSV. |
| `python -m total_work_bo.plots.candidates <folder>` | The confirmed candidates at each τ (5 per run × repeats, e.g. 15). `candidates_spread`: how close their performance is — W vs U charge per τ (mean ± sd of 5 measurements, each run's U limit dashed), then W relative to the best and U charge / linear vs τ, against the measurement noise. `candidates_shapes`: how different their shapes are — measured V_P(t/τ) of the best, the near-optimal ones (meet the U limit, W within `NEAR_PCT` = 10 % of the best) and the rest, then the RMS shape difference to the best vs the W difference and vs τ, next to best vs linear. Numbers in `candidates_spread_data.csv`, curves in `candidates_shapes_curves.csv`. |
| `python -m total_work_bo.plots.landscape <folder> [--refit]` | Protocol landscape of a "pu" rise-time sweep into `<folder>\landscape\`: per τ a GP of W/W_lin and of the U-charge ratio over all measured protocols (cached in `gp_fits.pkl`, refitted per τ when new data arrive); sensitivity per node, PCA of the best shapes, Work and U-charge maps (GP and raw points) on shared and per-τ axes, the line linear → best, leave-one-run-out validation. Needs scikit-learn. |
| `make_evolution_video.py [--history … \| --data-folder …]` | Video of one run, no hardware. |

Every run appends a row to `H:\Ferroelectric_BTO_optimization\run_log_total_work.csv` (the folder is `DATA_ROOT` in `total_work_bo/config.py`).

## Outputs (per run folder `BO_total_work_<device>_<HHMM>[_<sweep tag>]`)

| File | Contents |
| --- | --- |
| `run_config_*.json` | Every setting used. |
| `bo_history_*.csv` | One row per measurement: commanded `V0..Vn`, measured `Measured_V0..Vn`, the scheme's columns (`schemes.py`), `feasible`, `phase`, confirmation `candidate`. |
| `trace_*_iteration_NNN.csv` | Whole capture: time, current, voltage (used / raw / IR drop). |
| `rise_*_iteration_NNN.csv` | P's rise window, 1000 points: voltage (used / raw / IR drop), I_P (`rise_current_a`). |
| `resetref_trace_*_iteration_NNN.csv` | `"cycle"`: the reset reference measured before that linear rise. |
| `confirm_summary_*.csv` | Ranked confirmed protocols. |
| `warmup/` | Warm-up traces and the `warmup_*.csv` table. |
| `bo_evolution_*.mp4` | Evolution video. |

## Code layout (`total_work_bo/`)

| Module | Role |
| --- | --- |
| `config.py` | All settings (frozen dataclasses). |
| `schemes.py` | The two schemes: measured quantities, constraint direction, history columns. |
| `waveform.py` | Periods of both schemes, the reset reference, rise bases, window timing. |
| `instruments.py` | AWG upload/output, scope setup and readout. |
| `measurement.py` | `apply_rise_and_measure`, `apply_reset_reference_and_measure`: upload, capture, align to the trigger, reduce. |
| `analysis.py` | Window integrals: P-rise work and charge, U charge, period work, reset charge. |
| `optimizer.py` | `BayesianRiseOptimizer`: phases, drift reference, constrained EI, confirmation. |
| `storage.py` | Run config, history, traces, warm-up, confirmation summary, run log. |
| `control_panel.py` | Live window with "Stop safely". |
| `experiment.py` | `run_once`: one whole run. |
| `sweep.py`, `sweep_spec.py` | Grid sweep (and the settings window's sweep tab). |
| `plots/` | Every figure, from saved files only (index in `plots/__init__.py`): `post_sweep.py` (all sweep figures, after each run), `sweep_summary.py`, `paper_figures.py`, `candidates.py`, `landscape.py`, `video.py` (evolution video), `style.py` (shared look). |
| `post_sweep.py` | Forwards the old `python -m total_work_bo.post_sweep` to `plots/`, for a sweep started before the move; delete when it has finished. |

## Known caveats

- **Window edges ("pu"):** P's rise window ends where the AWG steps down from
  the rise's last value; the finite edge (10–20 ns) reaches into the last points,
  and into the first ones when the rise starts away from 0 V. The shape plots
  show the whole window, so these edges are visible at its ends.
- **Lower bound use at long τ:** with `minimum_voltage_v = -1.0`, BO at
  τ ≥ 6 µs ("pu" runs) holds P near the reset level for most of the window and
  switches late, effectively a shorter rise.
- Raw data stays outside the repository (`.gitignore`). The SCPI commands
  assume the instruments above.
