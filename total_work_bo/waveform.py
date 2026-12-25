"""Building the ARB waveform (pure functions, no hardware). See schemes.py.

    "cycle": pre-baseline -> reset (-amplitude) -> gap1 -> P -> post-baseline
    "pu":    pre-baseline -> reset (-amplitude) -> gap1 -> P -> gap2 -> U -> post-baseline
    P = BO-shaped rise, then (p_flat_top_s, default 0) held at its end value, then down to 0
    U = linear rise 0 -> amplitude (cfg.u_rise_s: u_rise_time_s, or rise_time_s with
        u_rise_follows_p) -> flat top -> fall, the same for every protocol

"cycle"'s reset reference (build_reset_reference_waveform) replaces P by a
positive reset, the reset's mirror image: half its period work is the reset's
dissipation, and its reset switches fully.
"""

from dataclasses import dataclass
import math

import numpy as np

from .config import PUNDWaveformConfig


@dataclass(frozen=True)
class ArbWaveform:
    voltage_v: np.ndarray
    sample_rate_hz: float

    @property
    def duration_s(self) -> float:
        return self.voltage_v.size / self.sample_rate_hz


@dataclass(frozen=True)
class PundTiming:
    """Window positions (seconds from the AWG buffer restart, t = 0)."""
    rise_time_s: float
    p_rise_start_s: float  # P's rise ("cycle" reset reference: the positive reset's start)
    u_rise_start_s: float | None  # "pu" only
    u_rise_time_s: float | None  # "pu" only: U's linear rise (cfg.u_rise_s)
    reset_start_s: float
    reset_window_s: float  # reset pulse + gap1: from the reset's start to P's
    period_duration_s: float


def _constant(value: float, duration_s: float, sample_rate_hz: float) -> np.ndarray:
    return np.full(int(round(duration_s * sample_rate_hz)), value, dtype=float)


def _ramp(start: float, stop: float, duration_s: float, sample_rate_hz: float) -> np.ndarray:
    return np.linspace(start, stop, int(round(duration_s * sample_rate_hz)), endpoint=False, dtype=float)


def rise_voltage(controls: np.ndarray, normalized_t: np.ndarray, basis: str) -> np.ndarray:
    """The rise V at normalized times in [0, 1] from BO controls.

    "points": voltages at evenly spaced times, linearly interpolated.
    "bernstein": coefficients c_k of V(s) = sum_k c_k C(n, k) s^k (1 - s)^(n - k), n = len(c) - 1.
    """
    controls = np.asarray(controls, dtype=float)
    s = np.clip(np.asarray(normalized_t, dtype=float), 0.0, 1.0)
    if basis == "points":
        return np.interp(s, np.linspace(0.0, 1.0, controls.size), controls)
    if basis == "bernstein":
        degree = controls.size - 1
        k = np.arange(degree + 1)
        binomial = np.array([math.comb(degree, i) for i in k], dtype=float)
        return (binomial * s[..., None] ** k * (1.0 - s[..., None]) ** (degree - k)) @ controls
    raise ValueError(f"Unknown rise basis {basis!r}")


def linear_controls(cfg: PUNDWaveformConfig, points: int) -> np.ndarray:
    """Controls of the linear rise linear_minimum_voltage_v -> amplitude_v
    (the same straight line in both bases)."""
    return np.linspace(cfg.linear_minimum_voltage_v, cfg.amplitude_v, points)


def _rise_samples(controls: np.ndarray, cfg: PUNDWaveformConfig, basis: str,
                  duration_s: float | None = None) -> np.ndarray:
    """Controls over duration_s (default rise_time_s, P's rise)."""
    duration_s = cfg.rise_time_s if duration_s is None else duration_s
    count = int(round(duration_s * cfg.sample_rate_hz))
    if count <= 0:
        raise ValueError("rise duration must be positive")
    return rise_voltage(controls, np.linspace(0.0, 1.0, count), basis)


def _reset_duration(cfg: PUNDWaveformConfig) -> float:
    return cfg.reset_pulse_width_s + 2.0 * cfg.other_ramp_time_s


def pund_timing(cfg: PUNDWaveformConfig, reset_reference: bool = False) -> PundTiming:
    """Timing of build_pund_waveform's period (or, reset_reference, of
    build_reset_reference_waveform's)."""
    reset_duration = _reset_duration(cfg)
    p_start = cfg.pre_baseline_s + reset_duration + cfg.gap1_s
    u_rise = None
    if reset_reference:
        u_start, end = None, p_start + reset_duration
    elif cfg.scheme == "cycle":
        u_start, end = None, p_start + cfg.rise_time_s + cfg.p_flat_top_s + cfg.other_ramp_time_s
    else:
        u_rise = cfg.u_rise_s
        u_start = p_start + cfg.rise_time_s + cfg.p_flat_top_s + cfg.other_ramp_time_s + cfg.gap2_s
        end = u_start + u_rise + cfg.pulse_width_s + cfg.other_ramp_time_s
    return PundTiming(rise_time_s=cfg.rise_time_s, p_rise_start_s=p_start, u_rise_start_s=u_start,
                      u_rise_time_s=u_rise,
                      reset_start_s=cfg.pre_baseline_s, reset_window_s=reset_duration + cfg.gap1_s,
                      period_duration_s=end + cfg.post_baseline_s)


def _check_timing(cfg: PUNDWaveformConfig) -> None:
    # Segments are built from rounded sample counts but the analysis windows
    # (pund_timing) use the nominal times, so a fractional sample would
    # misalign the analysis windows against the pulses -- refuse it.
    durations = {"rise_time_s": cfg.rise_time_s, "u_rise_time_s": cfg.u_rise_s,
                 "pulse_width_s": cfg.pulse_width_s, "p_flat_top_s": cfg.p_flat_top_s,
                 "reset_pulse_width_s": cfg.reset_pulse_width_s, "other_ramp_time_s": cfg.other_ramp_time_s,
                 "pre_baseline_s": cfg.pre_baseline_s, "post_baseline_s": cfg.post_baseline_s,
                 "gap1_s": cfg.gap1_s, "gap2_s": cfg.gap2_s}
    fractional = {name: value for name, value in durations.items()
                  if value < 0 or abs(value * cfg.sample_rate_hz - round(value * cfg.sample_rate_hz)) > 1e-6}
    if fractional:
        raise ValueError(f"Negative or not a whole number of samples at {cfg.sample_rate_hz:g} Sa/s: "
                         f"{fractional} -- round them (multiples of 10 ns at 100 MSa/s)")


def _reset_pulse(cfg: PUNDWaveformConfig, sign: float) -> np.ndarray:
    """sign * amplitude: ramp, flat top (reset_pulse_width_s), ramp."""
    rate, ramp, level = cfg.sample_rate_hz, cfg.other_ramp_time_s, sign * cfg.amplitude_v
    return np.concatenate((_ramp(0.0, level, ramp, rate), _constant(level, cfg.reset_pulse_width_s, rate),
                           _ramp(level, 0.0, ramp, rate)))


def _period(cfg: PUNDWaveformConfig, pulses: list[np.ndarray], timing: PundTiming) -> tuple[ArbWaveform, PundTiming]:
    """pre-baseline, the reset, gap1, then pulses, then post-baseline."""
    rate = cfg.sample_rate_hz
    voltage = np.concatenate((_constant(0.0, cfg.pre_baseline_s, rate), _reset_pulse(cfg, -1.0),
                              _constant(0.0, cfg.gap1_s, rate), *pulses, _constant(0.0, cfg.post_baseline_s, rate)))
    if voltage.size > cfg.maximum_arb_points:
        raise ValueError(f"ARB waveform has {voltage.size} points; limit is {cfg.maximum_arb_points}")
    if np.max(np.abs(voltage)) > cfg.safety_max_voltage_v:
        raise ValueError("Waveform exceeds safety_max_voltage_v")
    return ArbWaveform(voltage_v=voltage, sample_rate_hz=rate), timing


def build_pund_waveform(control_voltages_v: np.ndarray, cfg: PUNDWaveformConfig) -> tuple[ArbWaveform, PundTiming]:
    """One period of cfg.scheme with P's rise given by the BO controls."""
    controls = np.asarray(control_voltages_v, dtype=float)
    if controls.ndim != 1 or controls.size < 2 or not np.all(np.isfinite(controls)):
        raise ValueError("control_voltages_v must be a finite 1D array with at least 2 values")
    lowest = min(cfg.linear_minimum_voltage_v, cfg.minimum_voltage_v)
    highest = max(cfg.amplitude_v, cfg.maximum_voltage_v)
    if np.any((controls < lowest) | (controls > highest)):
        raise ValueError("A rise control is outside the configured linear/BO ranges")
    _check_timing(cfg)
    rate, ramp, amplitude = cfg.sample_rate_hz, cfg.other_ramp_time_s, cfg.amplitude_v
    p_rise = _rise_samples(controls, cfg, cfg.rise_basis)
    pulses = [p_rise, _constant(p_rise[-1], cfg.p_flat_top_s, rate), _ramp(p_rise[-1], 0.0, ramp, rate)]
    if cfg.scheme == "pu":
        pulses += [_constant(0.0, cfg.gap2_s, rate), _rise_samples(linear_controls(cfg, 2), cfg, "points", cfg.u_rise_s),
                   _constant(amplitude, cfg.pulse_width_s, rate), _ramp(amplitude, 0.0, ramp, rate)]
    return _period(cfg, pulses, pund_timing(cfg))


def build_reset_reference_waveform(cfg: PUNDWaveformConfig) -> tuple[ArbWaveform, PundTiming]:
    """"cycle"'s reference period: the reset, gap1, then its mirror image
    (+amplitude) instead of P, then the post-baseline."""
    _check_timing(cfg)
    return _period(cfg, [_reset_pulse(cfg, 1.0)], pund_timing(cfg, reset_reference=True))


def normalize_for_generator(voltage_v: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Samples in [-1, 1] plus the Vpp and offset that decode them to volts."""
    samples = np.asarray(voltage_v, dtype=float)
    if not np.all(np.isfinite(samples)):
        raise ValueError("Waveform voltages must be finite")
    low, high = float(np.min(samples)), float(np.max(samples))
    if np.isclose(low, high):
        return np.zeros_like(samples), 0.02, low
    return 2.0 * (samples - low) / (high - low) - 1.0, high - low, (high + low) / 2.0
