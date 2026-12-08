"""The sweep defined in settings_gui.py's Sweep tab (last_sweep.json).

Swept parameters: a setting (dotted config key) and its values, given as a
list or as linspace / logspace (start, stop, count). Every other setting is
the GUI's saved value (settings_store.load_config). Started with
run_parameter_sweep.py --gui.
"""

import datetime as dt
import json
from pathlib import Path

import numpy as np

from .config import ExperimentConfig
from .settings_store import load_config, settings
from .sweep import Sweep, _combinations, _set_nested
from .waveform import pund_timing

# Duration model, calibrated on scan_1702 (50 "pu" runs, 2026-12-02/03,
# 256 averages, 8 Bernstein controls): within ~4 % of every run's real time.
MEASURE_BASE_S = 3.34  # one measurement: AWG upload, capture, transfer, save ...
MEASURE_PER_PERIOD_US_S = 0.0192  # ... plus this per us of captured AWG period
BO_STEP_EXTRA_S = 2.4  # GP fit + acquisition per BO step
VIDEO_PER_FRAME_S = 0.38  # evolution video, one frame per history row
OFFSETS_S = 15.0  # zero offsets at the run's start
SUMMARY_S = 60.0  # sweep summary tables and plots at the end

SWEEP_FILE = Path(__file__).resolve().parent.parent / "last_sweep.json"
MODES = ("list", "linspace", "logspace")
PARAMETER_ROWS = 3
DEFAULT_SPEC = {
    "parameters": [{"key": "waveform.rise_time_s", "mode": "logspace", "values": "1e-6, 100e-6, 10"}]
                  + [{"key": "", "mode": "list", "values": ""}] * (PARAMETER_ROWS - 1),
    "repeats": 5,
    "bo_max_above_amplitude_v": 0.25,
    "name": "total_work_rise_time_scan",
    "round_times_to_samples": True,
    "start_run": 1,
    "skip_runs": "",
    "resume_folder": "",
}


def load_spec() -> dict:
    spec = json.loads(json.dumps(DEFAULT_SPEC))
    if SWEEP_FILE.exists():
        spec.update(json.loads(SWEEP_FILE.read_text(encoding="utf-8")))
    spec["parameters"] = (spec["parameters"] + DEFAULT_SPEC["parameters"][len(spec["parameters"]):])[:PARAMETER_ROWS]
    return spec


def save_spec(spec: dict) -> None:
    SWEEP_FILE.write_text(json.dumps(spec, indent=2), encoding="utf-8")


def parameter_values(parameter: dict, sample_rate_hz: float, round_times: bool) -> list:
    """The values of one swept parameter row (empty key: [])."""
    key = parameter["key"].strip()
    if not key:
        return []
    kinds = {s.key: s.kind for s in settings()}
    if key not in kinds:
        raise ValueError(f"Unknown setting {key!r}")
    kind, text, mode = kinds[key], parameter["values"], parameter["mode"]
    items = [item.strip() for item in text.split(",") if item.strip()]
    if mode == "list":
        if kind is str:
            return items
        if kind is bool:
            return [item.lower() in ("1", "true", "yes", "on") for item in items]
        values = [float(item) for item in items]
    else:
        if len(items) != 3:
            raise ValueError(f"{key}: {mode} needs start, stop, count")
        start, stop, count = float(items[0]), float(items[1]), int(float(items[2]))
        if mode == "logspace":
            if start <= 0 or stop <= 0:
                raise ValueError(f"{key}: logspace needs positive start and stop")
            values = list(np.logspace(np.log10(start), np.log10(stop), count))
        else:
            values = list(np.linspace(start, stop, count))
    if not values:
        raise ValueError(f"{key}: no values")
    if kind is int:
        return [int(round(v)) for v in values]
    if round_times and key.endswith("_s"):
        step = 1.0 / sample_rate_hz  # whole AWG samples, or the waveform is refused
        values = [float(np.round(round(v / step) * step, 12)) for v in values]
    return [float(v) for v in values]


def build(spec: dict) -> tuple[Sweep, int, set[int]]:
    """(Sweep, start_run, skip_runs) for run_sweep."""
    base = load_config()
    swept = {}
    for parameter in spec["parameters"]:
        values = parameter_values(parameter, base.waveform.sample_rate_hz, spec["round_times_to_samples"])
        if values:
            if parameter["key"] in swept:
                raise ValueError(f"{parameter['key']} is listed twice")
            swept[parameter["key"]] = values
    if not swept:
        raise ValueError("No swept parameter: pick at least one setting")
    repeats = int(spec["repeats"])
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    margin = spec["bo_max_above_amplitude_v"]
    margin = None if margin in ("", None) else float(margin)
    resume = str(spec.get("resume_folder") or "").strip()
    folder = Path(resume) if resume else base.data_mother_path / f"{spec['name']}_{dt.datetime.now():%H%M}"
    skip = {int(x) for x in str(spec.get("skip_runs") or "").replace(";", ",").split(",") if x.strip()}
    return Sweep(swept, repeats, folder, margin), int(spec.get("start_run") or 1), skip


def estimate_run_seconds(cfg: ExperimentConfig, initial_warmup: bool = False) -> float:
    """Expected wall time of one run_once(cfg) (no extra random shapes)."""
    bo, waveform = cfg.bo, cfg.waveform
    period_us = pund_timing(waveform).period_duration_s * 1e6 * cfg.scope_capture_periods
    measure = MEASURE_BASE_S + MEASURE_PER_PERIOD_US_S * period_us
    confirm = bo.confirm_repeats * (bo.confirm_top + 1) + 1 if bo.confirm_top else 0
    rows = bo.total_measurements + confirm
    plain = (cfg.warmup_repeats + (cfg.initial_warmup_repeats if initial_warmup else 0)
             + rows - bo.bo_steps)
    if waveform.scheme == "cycle":  # a reset reference before every linear rise
        plain += bo.linear_repeats + bo.reference_measurements + (bo.confirm_repeats + 1 if bo.confirm_top else 0)
    return OFFSETS_S + plain * measure + bo.bo_steps * (measure + BO_STEP_EXTRA_S) + rows * VIDEO_PER_FRAME_S


def estimate_sweep_seconds(base: ExperimentConfig, swept: dict, repeats: int, start_run: int = 1,
                           skip_runs: set[int] = frozenset()) -> tuple[float, int]:
    """(expected wall time, runs left) of a sweep from start_run on, minus skip_runs."""
    combos = _combinations(swept)
    seconds, runs, index = 0.0, 0, 0
    for _ in range(repeats):
        for combo in combos:
            index += 1
            if index < start_run or index in skip_runs:
                continue
            cfg = base
            for path, value in combo.items():
                cfg = _set_nested(cfg, path, value)
            seconds += estimate_run_seconds(cfg, initial_warmup=runs == 0)
            runs += 1
    return seconds + (SUMMARY_S if runs else 0.0), runs
