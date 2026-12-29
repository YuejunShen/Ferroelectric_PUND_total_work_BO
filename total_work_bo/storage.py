"""Files written by a run: run config, BO history, raw traces, warm-up,
confirmation summary, and one row per run in the run log."""

import csv
import dataclasses
import datetime as dt
import json
import shutil
from pathlib import Path

import pandas as pd

from .config import DATA_ROOT, ExperimentConfig, data_path
from .measurement import Measurement
from .schemes import scheme_of

# One table across all total-work runs and days, outside any day's folder.
RUN_LOG_PATH = DATA_ROOT / "run_log_total_work.csv"
RUN_LOG_COLUMNS = ["logged_at", "run_timestamp", "device_name", "scheme", "rise_basis", "rise_points",
                   "rise_time_s", "amplitude_v", "initial_random_measurements", "bo_steps",
                   "charge_relative_tolerance", "reference_interval", "sweep_label", "repeat_index",
                   "sweep_overrides_json", "output_directory"]
# bo_history: evaluation, trace_file, rise_file, V0..Vn, Measured_V0..Vn, then
# the scheme's columns (schemes.Scheme.history). "candidate" (last) is the
# confirmation candidate number, blank outside the confirmation phase.


def append_run_log(cfg: ExperimentConfig, sweep_label: str = "", sweep_overrides: dict | None = None,
                   repeat_index: int | None = None) -> None:
    """One row per run (single or in a sweep): when it started and its main settings."""
    RUN_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_file = not RUN_LOG_PATH.exists()
    row = {
        "logged_at": dt.datetime.now().isoformat(timespec="seconds"),
        "run_timestamp": cfg.run_timestamp,
        "device_name": cfg.device.device_name,
        "scheme": cfg.waveform.scheme,
        "rise_basis": cfg.waveform.rise_basis,
        "rise_points": cfg.bo.rise_points,
        "rise_time_s": cfg.waveform.rise_time_s,
        "amplitude_v": cfg.waveform.amplitude_v,
        "initial_random_measurements": cfg.bo.initial_random_measurements,
        "bo_steps": cfg.bo.bo_steps,
        "charge_relative_tolerance": cfg.bo.charge_relative_tolerance,
        "reference_interval": cfg.bo.reference_interval,
        "sweep_label": sweep_label,
        "repeat_index": "" if repeat_index is None else repeat_index,
        "sweep_overrides_json": json.dumps(sweep_overrides or {}),
        "output_directory": str(cfg.output_directory),
    }
    with RUN_LOG_PATH.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RUN_LOG_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def save_run_config(cfg: ExperimentConfig) -> None:
    """Every setting of the run, as run_config_<timestamp>.json."""
    cfg.output_directory.mkdir(parents=True, exist_ok=True)
    payload = dataclasses.asdict(cfg)
    payload["output_directory"] = str(cfg.output_directory)
    payload["history_file"] = str(cfg.history_file)
    path = cfg.output_directory / f"run_config_{cfg.run_timestamp}.json"
    path.write_text(json.dumps(payload, indent=2, default=str))
    if cfg.waveform.leakage_curve_file:  # the curve used, next to the data it was used on
        shutil.copyfile(data_path(cfg.waveform.leakage_curve_file), cfg.output_directory / "leakage_curve.csv")


def _write_traces(measurement: Measurement, folder: Path, stem: str, prefix: str = "") -> tuple[Path, Path]:
    """<prefix>trace_<stem>.csv (whole capture) and <prefix>rise_<stem>.csv (P's rise window)."""
    folder.mkdir(parents=True, exist_ok=True)
    trace_path = folder / f"{prefix}trace_{stem}.csv"
    with trace_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_s", "current_a", "voltage_v", "voltage_measured_v", "voltage_resistor_v"])
        writer.writerows(zip(measurement.time_s, measurement.current_a, measurement.voltage_v,
                             measurement.voltage_measured_v, measurement.voltage_resistor_v))
    rise_path = folder / f"{prefix}rise_{stem}.csv"
    with rise_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["rise_time_s", "rise_voltage_v", "rise_voltage_measured_v",
                         "rise_voltage_resistor_v", "rise_current_a"])
        writer.writerows(zip(measurement.rise_time_s, measurement.rise_voltage_v,
                             measurement.rise_voltage_measured_v, measurement.rise_voltage_resistor_v,
                             measurement.rise_current_a))
    return trace_path, rise_path


def _knot_columns(measurement: Measurement) -> list[str]:
    # V0..Vn: what BO proposed (Xopt's GP input); Measured_V0..Vn: the scope's
    # rise voltage at the same knot times.
    return ([f"V{i}" for i in range(measurement.proposed_control_voltages_v.size)]
            + [f"Measured_V{i}" for i in range(measurement.measured_control_voltages_v.size)])


def save_measurement(measurement: Measurement, iteration: int, result: dict, cfg: ExperimentConfig,
                     reset_reference: Measurement | None = None) -> None:
    """Traces and the history row of one measurement; reset_reference: "cycle"'s
    reference period measured just before it (its traces as resetref_*)."""
    stem = f"{cfg.run_timestamp}_iteration_{iteration:03d}"
    trace_path, rise_path = _write_traces(measurement, cfg.output_directory, stem)
    row = dict(result, reset_ref_trace_file="")
    if reset_reference is not None:
        row["reset_ref_trace_file"] = _write_traces(reset_reference, cfg.output_directory, stem, "resetref_")[0].name
    columns = scheme_of(cfg.waveform).history
    new_file = not cfg.history_file.exists()
    with cfg.history_file.open("a", newline="") as handle:
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(["evaluation", "trace_file", "rise_file", *_knot_columns(measurement), *columns])
        writer.writerow([iteration, trace_path.name, rise_path.name,
                         *measurement.proposed_control_voltages_v, *measurement.measured_control_voltages_v,
                         *["" if pd.isna(row.get(name)) else row[name] for name in columns[:-1]],
                         "" if pd.isna(row.get("candidate")) else int(row["candidate"])])


def save_warmup_measurement(measurement: Measurement, index: int, cfg: ExperimentConfig) -> None:
    """One warm-up rise: its trace/rise CSVs and a row of warmup_<timestamp>.csv,
    in the run folder's warmup/ subfolder. Not part of the BO history."""
    folder = cfg.output_directory / "warmup"
    trace_path, rise_path = _write_traces(measurement, folder, f"{cfg.run_timestamp}_{index:03d}", prefix="warmup_")
    table_path = folder / f"warmup_{cfg.run_timestamp}.csv"
    new_file = not table_path.exists()
    with table_path.open("a", newline="") as handle:
        writer = csv.writer(handle)
        if new_file:
            writer.writerow(["warmup", "logged_at", "trace_file", "rise_file", *_knot_columns(measurement),
                             *measurement.values])
        writer.writerow([index, dt.datetime.now().isoformat(timespec="seconds"), trace_path.name, rise_path.name,
                         *measurement.proposed_control_voltages_v, *measurement.measured_control_voltages_v,
                         *measurement.values.values()])


def save_confirmation_summary(cfg: ExperimentConfig, summary: pd.DataFrame) -> Path:
    path = cfg.output_directory / f"confirm_summary_{cfg.run_timestamp}.csv"
    summary.to_csv(path, index=False)
    return path


def rewrite_history_references(cfg: ExperimentConfig, data: pd.DataFrame) -> None:
    """A new linear rise moves the reference of rows already in the history
    CSV; overwrite their referenced columns with the optimizer's current
    values. Written to a temporary file first, so an interrupted rewrite
    never loses the history."""
    with cfg.history_file.open(newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames
        rows = list(reader)
    for row in rows:
        current = data.loc[int(row["evaluation"])]
        for name in scheme_of(cfg.waveform).referenced:
            row[name] = current[name]
    temporary = cfg.history_file.with_suffix(".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(cfg.history_file)
