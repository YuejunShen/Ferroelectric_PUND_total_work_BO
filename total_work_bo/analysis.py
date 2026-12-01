"""Quantities of one captured trace (pure numpy, no hardware); see schemes.py.
Nothing is subtracted between pulses.

"pu":
- Work = integral(V * I_P dt) over P's rise (switching + capacitive + leakage).
- U_charge = integral(I_U dt) / area over U's rise.
- P_rise_charge = integral(I_P dt) / area over P's rise (logged only).
"cycle":
- Period_work = integral(V * I dt) over one whole period: all dissipated,
  since the period ends in the state it started in.
- Reset_charge = -integral(I dt) / area over the reset pulse (its start to
  P's): the polarization it switched back, plus its leakage.
"""

import numpy as np

from .waveform import PundTiming

RISE_TRACE_POINTS = 1000


def _validate_trace(time_s: np.ndarray, values: np.ndarray) -> None:
    if time_s.shape != values.shape or time_s.ndim != 1 or time_s.size < 2:
        raise ValueError("time_s and values must be equal-length 1D arrays")
    if np.any(np.diff(time_s) <= 0):
        raise ValueError("time_s must be strictly increasing")


def _trapz(y, x) -> float:
    y, x = np.asarray(y, dtype=float), np.asarray(x, dtype=float)
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def _period_windows(time_s: np.ndarray, start_s: float, relative_time: np.ndarray,
                    timing: PundTiming, periods: int):
    """Absolute sample times of one rise window in every captured period that holds it whole."""
    if periods < 1:
        raise ValueError("periods must be at least 1")
    for period in range(periods):
        times = period * timing.period_duration_s + start_s + relative_time
        if times[0] >= time_s[0] and times[-1] <= time_s[-1]:
            yield times


def on_p_rise(time_s: np.ndarray, values: np.ndarray, timing: PundTiming,
              periods: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """A measured signal during P's rise, on RISE_TRACE_POINTS times over
    [0, rise_time_s], averaged across the captured periods."""
    time_s, values = np.asarray(time_s, dtype=float), np.asarray(values, dtype=float)
    _validate_trace(time_s, values)
    relative_time = np.linspace(0.0, timing.rise_time_s, RISE_TRACE_POINTS)
    traces = [np.interp(times, time_s, values)
              for times in _period_windows(time_s, timing.p_rise_start_s, relative_time, timing, periods)]
    if not traces:
        raise ValueError("No complete P rise in the captured time range")
    return relative_time, np.mean(traces, axis=0)


def _window_integral(time_s: np.ndarray, integrand: np.ndarray, start_s: float, duration_s: float,
                     timing: PundTiming, periods: int, name: str) -> float:
    """integral(integrand dt) over [start_s, start_s + duration_s] of each
    period, averaged over every one captured whole, on the scope's own sample spacing."""
    time_s, integrand = np.asarray(time_s, dtype=float), np.asarray(integrand, dtype=float)
    _validate_trace(time_s, integrand)
    step = float(np.median(np.diff(time_s)))
    relative_time = np.linspace(0.0, duration_s, int(round(duration_s / step)) + 1)
    values = [_trapz(np.interp(times, time_s, integrand), times)
              for times in _period_windows(time_s, start_s, relative_time, timing, periods)]
    if not values:
        raise ValueError(f"No complete {name} in the captured time range")
    return float(np.mean(values))


def u_rise_charge(time_s: np.ndarray, current_a: np.ndarray, timing: PundTiming, periods: int = 1) -> float:
    """"pu": integral(I dt) over U's rise (C, not yet divided by the area).
    U's flat top is left out: on BTO_PLD219_2 it adds ~35 pC of leakage but
    only ~3 % of the leftover switching."""
    return _window_integral(time_s, current_a, timing.u_rise_start_s, timing.rise_time_s, timing, periods, "U rise")


def period_work(time_s: np.ndarray, voltage_v: np.ndarray, current_a: np.ndarray, timing: PundTiming,
                periods: int = 1) -> float:
    """"cycle": integral(V * I dt) over one period (J). Any full period gives
    the same, so the window starts at P's rise, away from the trace's start."""
    power = np.asarray(voltage_v, dtype=float) * np.asarray(current_a, dtype=float)
    return _window_integral(time_s, power, timing.p_rise_start_s, timing.period_duration_s, timing, periods,
                            "period")


def reset_charge(time_s: np.ndarray, current_a: np.ndarray, timing: PundTiming, periods: int = 1) -> float:
    """"cycle": -integral(I dt) over the reset pulse and gap1, from the
    reset's start to P's (C, not yet divided by the area; positive). V is 0 at
    both ends, so the reset's capacitive charge cancels."""
    return -_window_integral(time_s, current_a, timing.reset_start_s, timing.reset_window_s, timing, periods,
                             "reset pulse")


def p_rise_work_and_charge(relative_time: np.ndarray, current_a: np.ndarray, voltage_v: np.ndarray,
                           area_m2: float) -> tuple[float, float]:
    """(Work = integral(V * I_P dt) in J, integral(I_P dt) / area in C/m^2) over P's rise."""
    relative_time, current_a, voltage_v = (np.asarray(a, dtype=float) for a in (relative_time, current_a, voltage_v))
    if not (relative_time.shape == current_a.shape == voltage_v.shape and relative_time.size >= 2):
        raise ValueError("relative_time, current_a and voltage_v must be equal-length arrays")
    if area_m2 <= 0:
        raise ValueError("area_m2 must be positive")
    return _trapz(voltage_v * current_a, relative_time), _trapz(current_a, relative_time) / area_m2
