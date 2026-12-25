"""Finish one run that was stopped during its BO phase: measure only what is
missing (the remaining BO steps and drift references, then the confirmation
phase) and append it to the run's own files, so the run ends as one history.

    python resume_run.py <run folder> [--check]

--check: rebuild the optimizer from the saved history, verify it reproduces the
saved normalized values, print the plan and exit (no instruments).

The settings are the run's own run_config_*.json, not last_settings.json. The
sample may have drifted during the pause, so linear references are never mixed
across it: a row's rolling reference uses only linear rises from its own side of
the pause, and the confirmation's pooled reference uses only the BO-phase
references measured after it. The zero offsets are measured again and the
warm-up repeated. resume_info.json records every resume (when, at which
evaluation, the new zero offsets, the reference pool); the history as it was is
kept as history_before_resume_<n>.csv.
"""

import argparse
import dataclasses
import datetime as dt
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from total_work_bo import experiment
from total_work_bo.config import BOConfig, DeviceConfig, ExperimentConfig, InstrumentConfig, PUNDWaveformConfig
from total_work_bo.control_panel import ControlPanel
from total_work_bo.optimizer import CONFIRMATION_PHASES, SEARCH_LINEAR_PHASES, BayesianRiseOptimizer, _centered_mean
from total_work_bo.plots.video import default_output_path, make_video
from total_work_bo.waveform import linear_controls, rise_voltage

INFO_NAME = "resume_info.json"


class ResumedOptimizer(BayesianRiseOptimizer):
    """The run's optimizer with its saved rows; pauses: the first evaluation after each pause."""

    def restore(self, history: pd.DataFrame, pauses: list[int]) -> None:
        if self._cycle:
            raise ValueError('Only "pu" runs can be resumed')
        self.pauses = sorted(pauses)
        columns = [*self.input_names, *self.scheme.measured, "phase", "phase_evaluation", "candidate"]
        data = history.set_index("evaluation")[columns]
        if list(data.index) != list(range(len(data))):
            raise ValueError("The history has missing or repeated evaluations")
        initial = data["phase"].iloc[:self._linear_slots.size]
        if not np.array_equal((initial == "linear rise").to_numpy(), self._linear_slots):
            raise ValueError("The history's initial phase does not match the run's random seed")
        later = data.index >= self._linear_slots.size
        self._extra_random = set(data.index[later & (data["phase"] == "random initial")])
        data.index.name = None
        self.data = data
        self._fit_reference()
        self.data = self._normalized(self.data)
        self._make_generator()

    def _fit_reference(self):
        super()._fit_reference()
        if self.bo_cfg.reference_interval == 0 or not self.pauses:
            return
        linear = self.data[self.data["phase"].isin(SEARCH_LINEAR_PHASES)]
        at = linear.index.to_numpy(dtype=float)
        values = self._reference_values(linear)
        parts = []
        for start, end in zip([0, *self.pauses], [*self.pauses, np.inf]):
            use = (at >= start) & (at < end)
            if not use.any():
                continue  # nothing after this pause yet: the older reference holds
            smooth = [_centered_mean(v[use], self.bo_cfg.reference_window) for v in values]
            # held flat out to the pause on both sides
            first = [start] if at[use][0] > start else []
            last = [end - 1] if np.isfinite(end) and at[use][-1] < end - 1 else []
            parts.append([np.concatenate([first, at[use], last])]
                         + [np.concatenate([s[:1] if first else [], s, s[-1:] if last else []]) for s in smooth])
        self._reference = tuple(np.concatenate(column) for column in zip(*parts))


def load_run(folder: Path) -> ExperimentConfig:
    saved = json.loads(next(folder.glob("run_config_*.json")).read_text())
    top = {f.name for f in dataclasses.fields(ExperimentConfig)} - {"instruments", "waveform", "bo", "device"}
    cfg = ExperimentConfig(instruments=InstrumentConfig(**saved["instruments"]),
                           waveform=PUNDWaveformConfig.from_saved(saved["waveform"]),
                           bo=BOConfig(**saved["bo"]), device=DeviceConfig(**saved["device"]),
                           **{**{k: v for k, v in saved.items() if k in top}, "data_mother_path": folder.parent})
    if cfg.output_directory.resolve() != folder.resolve():
        raise SystemExit(f"The config's run folder is {cfg.output_directory}, not {folder}")
    return cfg


def restore(cfg: ExperimentConfig, history: pd.DataFrame, pauses: list[int]) -> tuple[ExperimentConfig, ResumedOptimizer]:
    """The optimizer as it was, and cfg with the confirmation pool cut to the references after the last pause."""
    bo_steps = len(range(pauses[-1], cfg.bo.total_measurements))
    optimizer = ResumedOptimizer(cfg.waveform, cfg.bo)
    after = sum(optimizer._is_reference(e) for e in range(pauses[-1], pauses[-1] + bo_steps))
    cfg = dataclasses.replace(cfg, bo=dataclasses.replace(
        cfg.bo, confirm_reference_pool=min(cfg.bo.confirm_reference_pool, after)))
    optimizer = ResumedOptimizer(cfg.waveform, cfg.bo)
    optimizer.restore(history, pauses)
    return cfg, optimizer


def warm_up(cfg: ExperimentConfig, panel: ControlPanel, linear, done: int, repeats: int) -> None:
    """The start-of-program warm-up, numbered on from the run's first one."""
    print(f"Applying the linear rise {repeats} time(s) before measuring...")
    for index in range(1, repeats + 1):
        measurement = panel.run_responsive(experiment.apply_rise_and_measure, linear, cfg)
        if cfg.save_warmup:
            experiment.save_warmup_measurement(measurement, done + index, cfg)
        panel.set_status(f"Linear warm-up {index}/{repeats}")
        if panel.stop_requested:
            print("Stop requested -- ending during the warm-up; nothing was added to the history.")
            return


def main(folder: Path, check: bool = False) -> bool:
    """Returns True when the run was finished (confirmation included)."""
    cfg = load_run(folder)
    history = pd.read_csv(cfg.history_file)
    if history["phase"].isin(CONFIRMATION_PHASES).any():
        raise SystemExit("This run already has confirmation rows -- nothing to resume.")
    info_path = folder / INFO_NAME
    info = json.loads(info_path.read_text()) if info_path.exists() else []
    start = len(history)
    pauses = sorted({*(entry["first_evaluation"] for entry in info if entry["first_evaluation"] < start), start})
    cfg, optimizer = restore(cfg, history, pauses)
    planned = cfg.bo.total_measurements + optimizer.extra_random_measurements
    for name in ("Work_NORM", "U_charge_NORM"):
        error = np.abs(optimizer.data[name].to_numpy() - history[name].to_numpy()).max()
        print(f"Restored {name}: max difference from the saved history {error:.2g}")
        if error > 1e-9:
            raise SystemExit("The restored optimizer does not match the history -- not resuming.")
    print(f"{folder.name}: {start} measurements saved, {planned - start} to go (evaluations {start}-{planned - 1}), "
          f"then {cfg.bo.confirmation_measurements} confirmation measurements; "
          f"pooled reference: confirmation references + the last {cfg.bo.confirm_reference_pool} BO-phase ones")
    if check:
        return False

    shutil.copy2(cfg.history_file, folder / f"history_before_resume_{len(info) + 1}.csv")
    offsets_file = folder / f"zero_offsets_{cfg.run_timestamp}.json"
    original_offsets = offsets_file.read_bytes() if offsets_file.exists() else None
    cfg = experiment._with_measured_zero_offsets(cfg)  # writes offsets_file: kept in resume_info.json instead
    new_offsets = json.loads(offsets_file.read_text())
    if original_offsets is not None:
        offsets_file.write_bytes(original_offsets)
    entry = {"resumed_at": dt.datetime.now().isoformat(timespec="seconds"), "first_evaluation": start,
             "warmup_repeats": cfg.warmup_repeats + cfg.initial_warmup_repeats, "zero_offsets": new_offsets,
             "confirm_reference_pool": cfg.bo.confirm_reference_pool}
    info_path.write_text(json.dumps([*info, entry], indent=2))

    panel = ControlPanel(cfg)
    linear = linear_controls(cfg.waveform, cfg.bo.rise_points)
    panel.show_next(linear, "Resumed run: linear warm-up")
    warmed = len(list((folder / "warmup").glob("warmup_trace_*.csv")))
    warm_up(cfg, panel, linear, warmed, cfg.warmup_repeats + cfg.initial_warmup_repeats)

    iteration = start
    if not panel.stop_requested:
        proposed = panel.run_responsive(optimizer.propose)
    while iteration < planned and not panel.stop_requested:
        print(f"Iteration {iteration}: applying {proposed}")
        measurement, reference, values = experiment._measure(cfg, panel, proposed, optimizer.next_is_linear())
        result = optimizer.observe(measurement.proposed_control_voltages_v, values)
        experiment._save(cfg, optimizer, measurement, reference, iteration, result)
        commanded = rise_voltage(proposed, np.linspace(0.0, 1.0, proposed.size), cfg.waveform.rise_basis)
        error = np.abs(measurement.measured_control_voltages_v - commanded).max()
        print(f"{experiment._result_text(cfg, result)}, phase={result['phase']}, max|measured-commanded|={error:.4g} V")
        iteration += 1
        if iteration < planned:
            proposed = panel.run_responsive(optimizer.propose)
        panel.update(measurement, result, proposed, iteration - 1)
    if panel.stop_requested:
        print(f"Stop requested -- {len(optimizer.data)} measurements saved; run this script again to go on.")
        panel.finish(block=False)
        return False
    experiment._confirm_top_protocols(cfg, optimizer, panel, iteration)
    finished = not panel.stop_requested
    try:
        print(f"Evolution video saved to {make_video(cfg.history_file, default_output_path(cfg.history_file), cfg.waveform)}")
    except Exception as exc:
        print(f"Could not generate evolution video: {exc}")
    panel.finish(block=False)
    return finished


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Finish a run that was stopped during its BO phase.")
    parser.add_argument("run_folder", type=Path)
    parser.add_argument("--check", action="store_true", help="restore and verify only, no instruments")
    args = parser.parse_args()
    raise SystemExit(0 if main(args.run_folder, args.check) or args.check else 3)
