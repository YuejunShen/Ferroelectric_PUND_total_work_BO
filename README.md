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
U = linear rise 0 -> amplitude (rise_time_s) -> flat top (pulse_width_s) -> fall
```

| Quantity | Definition | Role |
| --- | --- | --- |
| Work | `∫ V·I_P dt` over P's rise: switching + capacitive charging + leakage | minimized |
| U_charge | `∫ I_U dt / area` over U's rise | constraint |
| P_rise_charge | `∫ I_P dt / area` over P's rise | logged only |

- U is the same linear drive after every protocol, so charge its rise draws
  above the linear-rise reference's is polarization that P left unswitched.
  **Feasible** if `U_charge ≤ linear reference × (1 + charge_relative_tolerance)`.
- U's flat top balances the negative reset but is not integrated. On BTO_PLD219_2
  (τ = 1 µs) it adds ~35 pC of leakage to the ~14 pC rise but only ~3 % of the
  leftover switching.
- The linear reference grows with τ, roughly `0.030 + 0.017·τ[µs]` C/m² on
  BTO_PLD219_2 at 1.2 V (~10 pF of capacitive charge plus ~7 µA of leakage), so a
  fixed relative tolerance is a ~4× larger absolute allowance at 10 µs than at 1 µs.
- Earlier `"pu"` runs used `pre_baseline_s = post_baseline_s = 2e-6`.

In both schemes, one rule (`feasible`) is used for BO, for the `feasible` column, and
for choosing and ranking the confirmation candidates. V has the sense-resistor
IR drop removed (`correct_voltage_for_sense_resistor`).

## One run (`run_experiment.py`)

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
| `run_parameter_sweep.py` | Grid sweep (settings at the top): every combination of the swept `SETTINGS` × `REPEATS`, repeats as the outer loop, into `<date>\SWEEP_NAME_<HHMM>\`. Resume with `START_RUN`/`RESUME_FOLDER`. Ends with the sweep summary. |
| `plot_sweep_results.py --sweep-folder <folder>` | Sweep summary, no hardware: `sweep_all_runs.csv`, `sweep_best_per_setting.csv` (constraint as `charge_*`), Work reduction vs x (best runs beyond the limit crossed out), absolute Work (log-log, power-law fit → `sweep_power_law_fit.csv`) and constraint charge vs x, best-protocol V, I_P and `∫I_P dt` vs t and t/τ. Unfinished runs are skipped. |
| `make_evolution_video.py [--history … \| --data-folder …]` | Video of one run, no hardware. |

Every run appends a row to `D:\Ferroelectric_BTO_optimization\run_log_total_work.csv`.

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
| `sweep.py`, `sweep_summary.py` | Grid sweep; sweep tables and plots. |
| `video.py` | Evolution video. |

## Known caveats

- **Window edges ("pu"):** P's rise window ends where the AWG steps down from
  the rise's last value; the finite edge (10–20 ns) reaches into the last points,
  and into the first ones when the rise starts away from 0 V. The shape plots
  cut 20 ns at each end.
- **Lower bound use at long τ:** with `minimum_voltage_v = -1.0`, BO at
  τ ≥ 6 µs ("pu" runs) holds P near the reset level for most of the window and
  switches late, effectively a shorter rise.
- Raw data stays outside the repository (`.gitignore`). The SCPI commands
  assume the instruments above.
