"""Automatic vertical range of the scope for the stand-alone tests
(run_relaxation_test.py, run_hysteresis_test.py): the whole capture fits on
screen (no clipping) and fills it as far as is safe (small quantization error).

The screen is +/-4 divisions around the channel offset; a reading at
CLIP_DIVISIONS or beyond counts as clipped. The current channel is set so the
largest |reading| of the whole capture sits at TARGET_DIVISIONS; it is
re-ranged when the peak leaves ACCEPT_DIVISIONS. The voltage channel needs no
measurement: its peak is known from the waveform.

Every scale change shifts the scope's DC zero offsets (and its gain by up to
~1-2 %), so the zero offsets are measured for every scale pair used.
"""

import dataclasses
import json
import math
from pathlib import Path

import numpy as np

from .config import ExperimentConfig
from .instruments import measure_zero_offsets

CLIP_DIVISIONS = 3.9
TARGET_DIVISIONS = 3.0
ACCEPT_DIVISIONS = (2.0, 3.6)
CURRENT_SCALE_LIMITS_V_PER_DIV = (0.002, 1.0)
VOLTAGE_SCALE_LIMITS_V_PER_DIV = (0.05, 5.0)


def round_up(value: float, digits: int = 2) -> float:
    """value rounded up to `digits` significant figures (a scale never ends up smaller than asked)."""
    exponent = math.floor(math.log10(value)) - digits + 1
    return round(math.ceil(value / 10.0 ** exponent - 1e-9) * 10.0 ** exponent, 12)


def voltage_scale(peak_v: float) -> float:
    """Voltage V/div putting a known peak |V| at TARGET_DIVISIONS."""
    low, high = VOLTAGE_SCALE_LIMITS_V_PER_DIV
    return float(np.clip(round_up(peak_v / TARGET_DIVISIONS), low, high))


def current_peak_divisions(cfg: ExperimentConfig, current_a: np.ndarray) -> float:
    """Largest |current reading| in divisions from the channel offset (undoing
    the gain and the zero offset applied to current_a)."""
    inst = cfg.instruments
    raw = (np.asarray(current_a) + (inst.current_zero_offset_a or 0.0)) / cfg.device.effective_current_gain_a_per_v
    return float(np.max(np.abs(raw - inst.current_offset_v)) / inst.current_scale_v_per_div)


def next_current_scale(scale: float, peak_divisions: float) -> float | None:
    """None if the range is right; else the current V/div to try next (x2.5
    if clipped, since the true peak is unknown; else the peak at TARGET_DIVISIONS)."""
    low, high = CURRENT_SCALE_LIMITS_V_PER_DIV
    if peak_divisions >= CLIP_DIVISIONS:
        new = scale * 2.5
    elif ACCEPT_DIVISIONS[0] <= peak_divisions <= ACCEPT_DIVISIONS[1]:
        return None
    else:
        new = round_up(scale * peak_divisions / TARGET_DIVISIONS)
    new = float(np.clip(new, low, high))
    return None if math.isclose(new, scale) else new


def with_scales(cfg: ExperimentConfig, current_v_per_div: float, voltage_v_per_div: float,
                offsets: dict | None = None, **instrument_changes) -> ExperimentConfig:
    """cfg with these channel scales (and zero offsets; None: 0, good enough for ranging captures)."""
    offsets = offsets or {"current_zero_offset_a": 0.0, "voltage_zero_offset_v": 0.0}
    return dataclasses.replace(cfg, instruments=dataclasses.replace(
        cfg.instruments, current_scale_v_per_div=current_v_per_div, voltage_scale_v_per_div=voltage_v_per_div,
        current_zero_offset_a=offsets["current_zero_offset_a"],
        voltage_zero_offset_v=offsets["voltage_zero_offset_v"], **instrument_changes))


class ZeroOffsets:
    """The scope's zero offsets per (current, voltage) V/div pair, measured on
    first use (or every time, with fresh=True), all logged to one JSON file."""

    def __init__(self, cfg: ExperimentConfig, path: Path):
        self.cfg, self.path = cfg, path
        self.cache: dict[tuple[float, float], dict] = {}
        self.history: list[dict] = []

    def get(self, current_v_per_div: float, voltage_v_per_div: float, fresh: bool = False) -> dict:
        key = (current_v_per_div, voltage_v_per_div)
        if fresh or key not in self.cache:
            print(f"  Measuring the scope's zero offsets at {current_v_per_div:g} / {voltage_v_per_div:g} V/div "
                  "(current / voltage) ...")
            offsets = measure_zero_offsets(with_scales(self.cfg, *key, scope_time_step_s=1e-9),
                                           captures=self.cfg.zero_offset_captures, verbose=False)
            print(f"  I0 = {offsets['current_zero_offset_a'] * 1e6:+.3f} uA, "
                  f"V0 = {offsets['voltage_zero_offset_v'] * 1e3:+.3f} mV")
            self.cache[key] = offsets
            self.history.append({"current_scale_v_per_div": key[0], "voltage_scale_v_per_div": key[1], **offsets})
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.history, indent=2))
        return self.cache[key]
