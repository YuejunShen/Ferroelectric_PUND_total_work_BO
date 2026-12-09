"""One BO run: warm-up, initial phase, BO phase, confirmation, video."""

import dataclasses
import json

import numpy as np

from .config import ExperimentConfig
from .control_panel import ControlPanel
from .instruments import measure_zero_offsets
from .measurement import Measurement, apply_reset_reference_and_measure, apply_rise_and_measure
from .optimizer import LINEAR_PHASES, BayesianRiseOptimizer
from .schemes import SCHEMES
from .storage import (append_run_log, rewrite_history_references, save_confirmation_summary,
                      save_measurement, save_run_config, save_warmup_measurement)
from .plots.video import default_output_path, make_video
from .waveform import rise_voltage


def run_once(cfg: ExperimentConfig, sweep_label: str = "", sweep_overrides: dict | None = None,
             repeat_index: int | None = None, block_on_finish: bool = True,
             initial_warmup: bool = False) -> bool:
    """Returns True if "Stop safely" was clicked (a sweep then ends).
    initial_warmup: the first run since the program started, so
    cfg.initial_warmup_repeats more warm-up rises come first."""
    cfg = _with_measured_zero_offsets(cfg)
    save_run_config(cfg)
    append_run_log(cfg, sweep_label=sweep_label, sweep_overrides=sweep_overrides, repeat_index=repeat_index)
    optimizer = BayesianRiseOptimizer(cfg.waveform, cfg.bo)
    panel = ControlPanel(cfg)
    proposed = optimizer.propose()
    panel.show_next(proposed, "Initial linear rise")

    _warm_up(cfg, panel, proposed, cfg.warmup_repeats + (cfg.initial_warmup_repeats if initial_warmup else 0))
    planned = 0 if panel.stop_requested else cfg.bo.total_measurements
    iteration = 0
    # Extra random shapes (no feasible point yet, see optimizer.py) extend the run.
    while iteration < planned + optimizer.extra_random_measurements:
        print(f"Iteration {iteration}: applying {proposed}")
        measurement, reference, values = _measure(cfg, panel, proposed, optimizer.next_is_linear())
        result = optimizer.observe(measurement.proposed_control_voltages_v, values)
        _save(cfg, optimizer, measurement, reference, iteration, result)
        commanded = rise_voltage(proposed, np.linspace(0.0, 1.0, proposed.size), cfg.waveform.rise_basis)
        knot_error = np.abs(measurement.measured_control_voltages_v - commanded).max()
        print(f"{_result_text(cfg, result)}, phase={result['phase']}, max|measured-commanded|={knot_error:.4g} V")
        proposed = panel.run_responsive(optimizer.propose)
        panel.update(measurement, result, proposed, iteration)
        if panel.stop_requested:
            print(f"Stop requested -- finishing cleanly after iteration {iteration}.")
            break
        iteration += 1

    if cfg.bo.confirm_top > 0 and not panel.stop_requested and cfg.history_file.exists():
        _confirm_top_protocols(cfg, optimizer, panel, iteration)
    if cfg.history_file.exists():
        try:
            video_path = make_video(cfg.history_file, default_output_path(cfg.history_file), cfg.waveform)
            print(f"Evolution video saved to {video_path}")
        except Exception as exc:
            print(f"Could not generate evolution video: {exc}")
    panel.finish(block=block_on_finish)
    return panel.stop_requested


def _with_measured_zero_offsets(cfg: ExperimentConfig) -> ExperimentConfig:
    """cfg with this run's scope zero offsets on both channels, measured now
    with the AWG on at 0 V (InstrumentConfig.current_zero_offset_a)."""
    print("Measuring the scope's zero offsets (AWG on at 0 V) ...")
    offsets = measure_zero_offsets(cfg, captures=cfg.zero_offset_captures, verbose=False)
    previous = cfg.instruments
    print(f"Zero offsets for this run: I0 = {offsets['current_zero_offset_a'] * 1e6:+.3f} uA "
          f"(std {offsets['current_std_a'] * 1e6:.3f}; expected {previous.expected_current_zero_offset_a * 1e6:+.3f}), "
          f"V0 = {offsets['voltage_zero_offset_v'] * 1e3:+.3f} mV "
          f"(std {offsets['voltage_std_v'] * 1e3:.3f}; expected {previous.expected_voltage_zero_offset_v * 1e3:+.3f})")
    # Far from the usual values: a cable, a channel setting or the scope changed.
    if (abs(offsets["current_zero_offset_a"] - previous.expected_current_zero_offset_a) > 2e-6
            or abs(offsets["voltage_zero_offset_v"] - previous.expected_voltage_zero_offset_v) > 2e-3):
        print("WARNING: zero offsets differ from the expected ones by more than 2 uA / 2 mV -- check the setup.")
    instruments = dataclasses.replace(previous, current_zero_offset_a=offsets["current_zero_offset_a"],
                                      voltage_zero_offset_v=offsets["voltage_zero_offset_v"])
    cfg = dataclasses.replace(cfg, instruments=instruments)
    cfg.output_directory.mkdir(parents=True, exist_ok=True)
    (cfg.output_directory / f"zero_offsets_{cfg.run_timestamp}.json").write_text(json.dumps(offsets, indent=2))
    return cfg


def _measure(cfg: ExperimentConfig, panel: ControlPanel, protocol, linear: bool
             ) -> tuple[Measurement, Measurement | None, dict]:
    """The protocol's measurement; for a "cycle" linear rise, first the reset
    reference period, whose work and reset charge join the linear rise's values."""
    reference = None
    if linear and cfg.waveform.scheme == "cycle":
        reference = panel.run_responsive(apply_reset_reference_and_measure, cfg)
    measurement = panel.run_responsive(apply_rise_and_measure, protocol, cfg)
    values = dict(measurement.values)
    if reference is not None:
        values.update(Reset_ref_work=reference.values["Period_work"], Reset_ref_charge=reference.values["Reset_charge"])
    return measurement, reference, values


def _warm_up(cfg: ExperimentConfig, panel: ControlPanel, linear, repeats: int) -> None:
    if repeats <= 0:
        return
    print(f"Applying the linear rise {repeats} time(s) before measuring...")
    for index in range(1, repeats + 1):
        measurement = panel.run_responsive(apply_rise_and_measure, linear, cfg)
        if cfg.save_warmup:
            save_warmup_measurement(measurement, index, cfg)
        panel.set_status(f"Linear warm-up {index}/{repeats}")
        if panel.stop_requested:
            print(f"Stop requested -- ending during warm-up ({index}/{repeats}), before any measurement was saved.")
            return


def _save(cfg, optimizer, measurement, reference, iteration, result) -> None:
    save_measurement(measurement, iteration, result, cfg, reference)
    if result["phase"] in LINEAR_PHASES:
        # The new linear rise moved the reference of rows already written.
        rewrite_history_references(cfg, optimizer.data)


def _result_text(cfg: ExperimentConfig, result: dict) -> str:
    scheme = SCHEMES[cfg.waveform.scheme]
    return (f"Work={result['Work']:.8g} J, {scheme.constraint}={result[scheme.constraint]:.8g} C/m^2 "
            f"(limit {result[scheme.limit]:.8g}), feasible={result['feasible']}")


def _confirm_top_protocols(cfg: ExperimentConfig, optimizer: BayesianRiseOptimizer,
                           panel: ControlPanel, iteration: int) -> None:
    """Re-measure BO's best few protocols (BOConfig.confirm_top) and write
    confirm_summary_<timestamp>.csv ranking them by mean Work."""
    candidates = optimizer.confirmation_candidates()
    if candidates.empty:
        print("No feasible protocol to confirm -- skipping the confirmation phase.")
        return
    plan = optimizer.confirmation_plan(candidates)
    print(f"\nConfirming the top {len(candidates)} protocol(s) (evaluations "
          f"{', '.join(map(str, candidates['source_evaluation']))}): "
          f"{cfg.bo.confirm_repeats} rounds, {len(plan)} measurements")
    for step, (protocol, candidate) in enumerate(plan):
        label = "linear reference" if candidate is None else f"candidate {candidate}"
        print(f"Iteration {iteration}: confirmation {step + 1}/{len(plan)}, {label}")
        measurement, reference, values = _measure(cfg, panel, protocol, candidate is None)
        result = optimizer.observe_confirmation(measurement.proposed_control_voltages_v, values, candidate)
        _save(cfg, optimizer, measurement, reference, iteration, result)
        print(_result_text(cfg, result))
        panel.update(measurement, result, plan[step + 1][0] if step + 1 < len(plan) else protocol, iteration)
        iteration += 1
        if panel.stop_requested:
            print("Stop requested -- ending the confirmation phase early.")
            break
    summary = optimizer.confirmation_summary(candidates)
    path = save_confirmation_summary(cfg, summary)
    norm = SCHEMES[cfg.waveform.scheme].norm
    print(summary[["rank", "candidate", "source_evaluation", "bo_Work_NORM", "n", "Work_NORM_mean",
                   "Work_NORM_std", f"{norm}_mean", "feasible_fraction"]].to_string(index=False))
    best = summary.iloc[0]
    print(f"Confirmed best: candidate {int(best['candidate'])} (evaluation {int(best['source_evaluation'])}), "
          f"Work reduction {best['work_reduction_pct']:.1f} +/- {100 * best['Work_NORM_sem']:.1f} % "
          f"(mean +/- s.e.m.)" + ("" if best["meets_target"] else " -- NONE met the charge limit on average"))
    print(f"Confirmation summary saved to {path}")
