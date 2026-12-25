"""Hysteresis loops (P vs V) from a triangular wave, at several frequencies
and amplitudes, each at the DC offset that closes the loop. Edit the settings
below, then run this file. It drives the AWG and the scope: never start it
while a BO run or sweep is running.

Starts from config.py plus last_settings.json (settings_gui.py): instruments,
device (area, sense-resistor correction), AWG sample rate and filter, the
safety ceiling and the scope averaging. The PUND settings are not used.

Waveform: V(t) = offset + amplitude * triangle(f t), the triangle going
0 -> +1 -> -1 -> 0 over one period, played continuously only while a capture
runs: the scope is set up first, then the AWG goes on for SETTLE_PERIODS
periods (at least MIN_SETTLE_S) to reach the steady state, the scope acquires
(scope_average_count triggers), and the AWG goes off before the data
transfer. Each capture's time under voltage (on_time_s) and cycle count are
logged. |V| never exceeds MAX_VOLTAGE_V: amplitude + |offset| <= MAX_VOLTAGE_V
for every waveform, and anything above it is refused before it is played. All
current is taken as polarization change, nothing is subtracted:

    P(t) = integral(I dt) / area   over one period, starting at V's maximum
    closure = P(end) - P(start)    (C/m^2): the net charge per period / area

A loop is closed when closure = 0. Leakage or imprint leaves a net DC charge
per period; shifting the triangle up or down changes it, so for every
(frequency, amplitude):
  1. scope range (total_work_bo/scope_range.py): the voltage channel puts
     amplitude + the largest offset allowed at 3 of the 4 divisions; the
     current channel is set so the peak current sits at ~3 divisions (no
     clipping, little quantization error), and any capture that clips later
     is repeated at a larger V/div (closure = 0 does not depend on the gain).
     The scope's zero offsets are measured for every scale pair used. If the
     peak current is below MIN_PEAK_CURRENT_A the combination is skipped, and
     so are the lower frequencies at that amplitude (frequencies run from the
     highest down);
  2. grid: one loop at each offset in OFFSETS_V (those within MAX_VOLTAGE_V);
  3. fit: a straight line closure = a + b * offset by least squares, its
     residual scatter being the closure noise. Closure is noisy (~0.05 % of
     the loop height at 1 MHz), so the closing offset comes from the line,
     never from the single smallest |closure|:
     - slope not nonzero at TREND_CONFIDENCE (t-test): the loop is closed
       within noise at any offset -> offset 0 (its grid loop is the result;
       status "closed within noise"); a real slope whose zero crossing is not
       known to within MAX_OFFSET_SE_V -> offset 0 too ("crossing uncertain");
     - else the line's zero crossing; if it lies beyond the grid, the grid is
       extended a step at a time toward it (never past MAX_VOLTAGE_V) and the
       line refitted; one loop is measured at the crossing (status "fit", or
       "beyond limit" if the crossing is out of reach, at the limit).
     The noise, slope and crossing (with its standard error) go to the summary.

The x-axis voltage is the device voltage (the sense-resistor IR drop removed
if DeviceConfig.correct_voltage_for_sense_resistor). Loop P is centred
((max + min) / 2 = 0) for the plots and the loop metrics:
Pr+ / Pr- = P at V = 0 on the descending / ascending branch,
Vc- / Vc+ = V at P = 0 on the descending / ascending branch.

Writes, in <day>\\hysteresis_test\\BO_total_work_<device>_<HHMM>_hysteresis\\:
hysteresis_log_<timestamp>.csv (every loop measured), hysteresis_summary_<timestamp>.csv
(the closed loop of each combination), trace_*.csv (every capture), loop_*.csv
(the closed loops: t, V, P), zero_offsets_<timestamp>.json, and the figures
hysteresis_loops_by_frequency.png, hysteresis_loops_by_amplitude.png,
hysteresis_offset_search.png, hysteresis_summary.png. Replot an existing run:

    python run_hysteresis_test.py --replot H:\\...\\hysteresis_summary_<timestamp>.csv
"""

import argparse
import csv
import dataclasses
import datetime as dt
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from total_work_bo.config import ExperimentConfig
from total_work_bo.instruments import ArbGenerator, configured_scope, read_scope_channel
from total_work_bo.measurement import _trigger_time
from total_work_bo.scope_range import (ACCEPT_DIVISIONS, CLIP_DIVISIONS, ZeroOffsets, next_current_scale,
                                       voltage_scale, with_scales)
from total_work_bo.settings_store import load_config
from total_work_bo.stop_window import StopRequested, StopWindow
from total_work_bo.storage import save_run_config
from total_work_bo.waveform import ArbWaveform

# Measured from the highest down. Kept to the range the PUND data already
# covers well (triangle quarter period = linear rise tau = 1 / (4 f): 0.25-10 us);
# below ~25 kHz the switching peak sinks toward the noise and leakage takes over.
FREQUENCIES_HZ: list[float] = [1e6, 5e5, 2.5e5, 1e5, 5e4, 2.5e4]
# A combination whose peak current (at offset 0) is below this is skipped, and
# so are the lower frequencies at that amplitude (the current only drops with
# f). The current noise is ~0.4 uA (256 averages), so this keeps peak/noise >= ~50.
MIN_PEAK_CURRENT_A = 20e-6
# Hard ceiling on |V| = amplitude + |offset| (below the settings' safety_max_voltage_v if that is higher).
# Amplitudes stop at 2.0 V; the extra 0.4 V is room for the closing offset only.
MAX_VOLTAGE_V = 2.4
# The offset search needs room under MAX_VOLTAGE_V: an amplitude with fewer
# than 3 grid offsets inside it is measured at offset 0 only (offset_status
# "no offset room"; not the case for these amplitudes at 2.4 V).
AMPLITUDES_V: list[float] = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
# Offset grid tried for every combination (only the offsets with amplitude +
# |offset| <= MAX_VOLTAGE_V); extended (same step) out to +/- MAX_OFFSET_V, and
# never past MAX_VOLTAGE_V, if closure keeps its sign over it.
OFFSETS_V = np.round(np.linspace(-0.09, 0.09, 7), 4)
MAX_OFFSET_V = 0.4
# The closure-vs-offset line is used only if its slope is nonzero at this
# confidence (two-sided t-test, n - 2 degrees of freedom) AND its zero
# crossing is known to within MAX_OFFSET_SE_V; otherwise offset 0.
TREND_CONFIDENCE = 0.99
MAX_OFFSET_SE_V = 0.02
SETTLE_PERIODS = 50  # periods played before the scope starts acquiring ...
MIN_SETTLE_S = 0.005  # ... and at least this long
SCOPE_TIMEOUT_MS = 15_000  # a stalled acquisition errors out (AWG off) instead of leaving the wave on
SCOPE_POINTS_PER_PERIOD = 20_000  # scope sample step = period / this, rounded up to a 1-2-2.5-4-5 step, >= 1 ns
LOOP_POINTS = 4_000  # points of the saved loop_*.csv (P is integrated on the scope's own spacing)
TEST_NAME = "hysteresis_test"


# ---------------------------------------------------------------- analysis (no hardware)

def _crossings(x: np.ndarray, y: np.ndarray) -> float:
    """Mean x where y changes sign (linear interpolation); NaN if it never does."""
    j = np.flatnonzero(np.sign(y[:-1]) * np.sign(y[1:]) < 0)
    if j.size == 0:
        return float("nan")
    return float(np.mean(x[j] - y[j] * (x[j + 1] - x[j]) / (y[j + 1] - y[j])))


def fit_closure(offsets_v, closures) -> dict:
    """Least-squares line closure = a + b * offset: slope b, its standard
    error, the residual scatter (closure noise), the zero crossing with its
    standard error, and whether the line is to be trusted: slope nonzero at
    TREND_CONFIDENCE and crossing known to within MAX_OFFSET_SE_V."""
    x, y = np.asarray(offsets_v, dtype=float), np.asarray(closures, dtype=float)
    n = x.size
    sxx = float(np.sum((x - x.mean()) ** 2))
    b = float(np.sum((x - x.mean()) * (y - y.mean())) / sxx)
    a = float(y.mean() - b * x.mean())
    noise = float(np.sqrt(np.sum((y - a - b * x) ** 2) / (n - 2))) if n > 2 else float("nan")
    se_b = noise / np.sqrt(sxx) if n > 2 else float("inf")
    root = -a / b if b != 0 else float("nan")
    root_se = noise / abs(b) * np.sqrt(1.0 / n + (root - x.mean()) ** 2 / sxx) if b != 0 else float("inf")
    t_critical = float(student_t.ppf(0.5 + TREND_CONFIDENCE / 2, n - 2)) if n > 2 else float("inf")
    trend = bool(n > 2 and abs(b) > t_critical * se_b)
    significant = trend and root_se <= MAX_OFFSET_SE_V
    return {"slope": b, "slope_se": float(se_b), "noise": noise, "trend": trend, "significant": significant,
            "root": float(root), "root_se": float(root_se)}


def analyse_loop(time_s: np.ndarray, current_a: np.ndarray, voltage_v: np.ndarray, start_s: float,
                 period_s: float, area_m2: float) -> dict:
    """P vs V over [start_s, start_s + period_s] (start at V's maximum, so the
    seam of an unclosed loop sits at the loop's tip), on the trace's own
    sample spacing, with the closure and the loop metrics."""
    if start_s < time_s[0] or start_s + period_s > time_s[-1]:
        raise ValueError("The capture does not hold one whole period after the start")
    step = float(np.median(np.diff(time_s)))
    t = start_s + np.linspace(0.0, period_s, int(round(period_s / step)) + 1)
    i, v = np.interp(t, time_s, current_a), np.interp(t, time_s, voltage_v)
    p = np.concatenate(([0.0], np.cumsum(0.5 * (i[1:] + i[:-1]) * np.diff(t)))) / area_m2
    centred = p - 0.5 * (p.max() + p.min())
    lowest = int(np.argmin(v))
    down, up = slice(0, lowest + 1), slice(lowest, None)
    return {"t": t - start_s, "v": v, "p": p, "p_centred": centred,
            "closure": float(p[-1] - p[0]), "loop_height": float(np.ptp(p)),
            "pr_plus": _crossings(centred[down], v[down]), "pr_minus": _crossings(centred[up], v[up]),
            "vc_minus": _crossings(v[down], centred[down]), "vc_plus": _crossings(v[up], centred[up])}


def triangle(frequency_hz: float, amplitude_v: float, offset_v: float, rate_hz: float) -> ArbWaveform:
    """One period, 0 -> +1 -> -1 -> 0 (times amplitude, plus offset), a whole
    multiple of 4 samples so both tips land on a sample."""
    n = max(8, 4 * int(round(rate_hz / frequency_hz / 4)))
    phase = np.arange(n) / n
    return ArbWaveform(voltage_v=offset_v + amplitude_v * np.interp(phase, [0.0, 0.25, 0.75, 1.0], [0, 1, -1, 0]),
                       sample_rate_hz=rate_hz)


def _scope_step(period_s: float) -> float:
    wanted = max(1e-9, period_s / SCOPE_POINTS_PER_PERIOD)
    return min(m * 10.0 ** k for k in range(-9, -2) for m in (1, 2, 2.5, 4, 5) if m * 10.0 ** k >= wanted * (1 - 1e-9))


# ---------------------------------------------------------------- measurement

@dataclasses.dataclass
class Capture:
    time_s: np.ndarray  # t = 0 at the AWG sync edge (the triangle's start, V = offset, rising)
    current_a: np.ndarray
    voltage_v: np.ndarray  # device voltage (IR drop removed if configured)
    voltage_measured_v: np.ndarray
    peak_divisions: float  # largest |current reading| in scope divisions from the channel offset
    on_time_s: float  # how long the AWG output was on for this capture


def _at(cfg: ExperimentConfig, period_s: float, current_v_per_div: float, voltage_v_per_div: float,
        offsets: dict | None = None) -> ExperimentConfig:
    """cfg with this capture's scope step, channel scales and zero offsets."""
    return with_scales(cfg, current_v_per_div, voltage_v_per_div, offsets, scope_time_step_s=_scope_step(period_s))


def capture(cfg: ExperimentConfig, wave: ArbWaveform) -> Capture:
    """Set the scope up, play the wave for SETTLE_PERIODS periods, acquire
    1.35 periods (averaged), switch the AWG off, then read the data."""
    if np.max(np.abs(wave.voltage_v)) > min(cfg.waveform.safety_max_voltage_v, MAX_VOLTAGE_V) + 1e-9:
        raise ValueError(f"Waveform exceeds {min(cfg.waveform.safety_max_voltage_v, MAX_VOLTAGE_V)} V")
    cfg = dataclasses.replace(cfg, instruments=dataclasses.replace(cfg.instruments,
                                                                   oscilloscope_timeout_ms=SCOPE_TIMEOUT_MS))
    inst = cfg.instruments
    channels = (inst.current_channel, inst.voltage_channel, inst.trigger_channel)
    generator = ArbGenerator(cfg)
    generator.upload(wave)
    on_at = None
    try:
        with configured_scope(cfg, 1.35 * wave.duration_s) as scope:  # set up before the output goes on
            scope.query("*OPC?")
            generator.output(True)
            on_at = time.perf_counter()
            time.sleep(max(MIN_SETTLE_S, SETTLE_PERIODS * wave.duration_s))
            scope.write(":DIGITIZE " + ",".join(f"CHANNEL{ch}" for ch in channels))
            scope.query("*OPC?")
            generator.output(False)  # the scope holds the acquired record
            on_time = time.perf_counter() - on_at
            time_i, raw_i = read_scope_channel(scope, inst.current_channel)
            _, raw_v = read_scope_channel(scope, inst.voltage_channel)
            time_trigger, trigger_v = read_scope_channel(scope, inst.trigger_channel)
    finally:
        generator.output(False)
    if not raw_i.size == raw_v.size == trigger_v.size:
        raise RuntimeError("Scope returned unequal current, voltage and trigger lengths")
    current = raw_i * cfg.device.effective_current_gain_a_per_v - inst.current_zero_offset_a
    voltage_measured = raw_v * inst.voltage_scale_factor - inst.voltage_zero_offset_v
    voltage = (voltage_measured - current * cfg.device.current_sense_resistor_ohm
               if cfg.device.correct_voltage_for_sense_resistor else voltage_measured)
    return Capture(time_s=time_i - _trigger_time(time_trigger, trigger_v, inst.trigger_level_v),
                   current_a=current, voltage_v=voltage, voltage_measured_v=voltage_measured,
                   peak_divisions=float(np.max(np.abs(raw_i - inst.current_offset_v)) / inst.current_scale_v_per_div),
                   on_time_s=on_time)


def _write_trace(path: Path, c: Capture) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_s", "current_a", "voltage_v", "voltage_measured_v"])
        writer.writerows(zip(c.time_s, c.current_a, c.voltage_v, c.voltage_measured_v))


def _write_loop(path: Path, loop: dict) -> None:
    keep = np.unique(np.linspace(0, loop["t"].size - 1, LOOP_POINTS + 1).round().astype(int))
    pd.DataFrame({"time_s": loop["t"][keep], "voltage_v": loop["v"][keep], "p_c_per_m2": loop["p"][keep],
                  "p_centred_c_per_m2": loop["p_centred"][keep]}).to_csv(path, index=False)


class HysteresisTest:
    LOG_COLUMNS = ["frequency_hz", "amplitude_v", "offset_v", "stage", "logged_at", "closure_c_per_m2",
                   "closure_rel", "loop_height_c_per_m2", "pr_plus_c_per_m2", "pr_minus_c_per_m2", "vc_plus_v",
                   "vc_minus_v", "current_scale_v_per_div", "voltage_scale_v_per_div", "peak_divisions",
                   "on_time_s", "trace_file"]

    def __init__(self, cfg: ExperimentConfig, stop_window: StopWindow):
        self.cfg, self.stop_window = cfg, stop_window
        self.folder = cfg.output_directory
        self.log_path = self.folder / f"hysteresis_log_{cfg.run_timestamp}.csv"
        self.summary_path = self.folder / f"hysteresis_summary_{cfg.run_timestamp}.csv"
        self.zero = ZeroOffsets(cfg, self.folder / f"zero_offsets_{cfg.run_timestamp}.json")
        self.scale = cfg.instruments.current_scale_v_per_div  # current V/div, carried to the next combination
        self.volts = cfg.instruments.voltage_scale_v_per_div  # voltage V/div of this combination
        self.count = 0
        self.on_time_s = 0.0  # total time under voltage, all captures (ranging and re-ranging included)
        self.cycles = 0.0  # total triangle periods applied

    def _capture(self, frequency, amplitude, offset, ranging: bool = False) -> tuple[Capture, ArbWaveform]:
        """One capture at the current scales (ranging: zero offsets not needed, taken as 0)."""
        wave = triangle(frequency, amplitude, offset, self.cfg.waveform.sample_rate_hz)
        offsets = None if ranging else self.zero.get(self.scale, self.volts)
        result = capture(_at(self.cfg, wave.duration_s, self.scale, self.volts, offsets), wave)
        self.on_time_s += result.on_time_s
        self.cycles += result.on_time_s / wave.duration_s
        self.stop_window.check()
        return result, wave

    def auto_range(self, frequency: float, amplitude: float) -> float:
        """Set self.scale so the peak current sits at ~3 of the 4 divisions
        (scope_range.py), at offset 0; returns the peak current in A. Stops
        early once the peak is clearly below MIN_PEAK_CURRENT_A: that
        combination is skipped anyway."""
        for _ in range(6):
            result, _ = self._capture(frequency, amplitude, 0.0, ranging=True)
            peak_a = float(np.max(np.abs(result.current_a)))
            if result.peak_divisions < CLIP_DIVISIONS and peak_a < 0.5 * MIN_PEAK_CURRENT_A:
                break
            new = next_current_scale(self.scale, result.peak_divisions)
            print(f"  current range: peak {result.peak_divisions:.2f} div at {self.scale:g} V/div"
                  + ("" if new is None else f" -> {new:g} V/div"))
            if new is None:
                break
            self.scale = new
        return peak_a

    def measure(self, writer, frequency, amplitude, offset, stage) -> dict:
        result, wave = self._capture(frequency, amplitude, offset)
        # Every capture is kept on range: clipped -> wider, peak below ACCEPT_DIVISIONS -> narrower.
        # Mixed scales are fine here: closure = 0 does not depend on the gain.
        for _ in range(6):
            peak = result.peak_divisions
            if ACCEPT_DIVISIONS[0] <= peak < CLIP_DIVISIONS:
                break
            new = next_current_scale(self.scale, peak)
            if new is None:
                print(f"  WARNING: peak {peak:.2f} div at {self.scale:g} V/div, the end of the allowed V/div range")
                break
            print(f"  {'clipped' if peak >= CLIP_DIVISIONS else 'peak low'} ({peak:.2f} div) -> {new:g} V/div, "
                  "measuring again")
            self.scale = new
            result, wave = self._capture(frequency, amplitude, offset)
        period = wave.duration_s
        loop = analyse_loop(result.time_s, result.current_a, result.voltage_v, 0.25 * period, period,
                            self.cfg.device.electrode_area_m2)
        self.count += 1
        name = f"trace_{self.cfg.run_timestamp}_f{1 / period:.4g}Hz_amp{amplitude:g}V_{self.count:04d}.csv"
        _write_trace(self.folder / name, result)
        row = {"frequency_hz": 1 / period, "amplitude_v": amplitude, "offset_v": offset, "stage": stage,
               "logged_at": dt.datetime.now().isoformat(timespec="seconds"),
               "closure_c_per_m2": loop["closure"], "closure_rel": loop["closure"] / loop["loop_height"],
               "loop_height_c_per_m2": loop["loop_height"], "pr_plus_c_per_m2": loop["pr_plus"],
               "pr_minus_c_per_m2": loop["pr_minus"], "vc_plus_v": loop["vc_plus"], "vc_minus_v": loop["vc_minus"],
               "current_scale_v_per_div": self.scale, "voltage_scale_v_per_div": self.volts,
               "peak_divisions": result.peak_divisions, "on_time_s": result.on_time_s, "trace_file": name}
        writer.writerow([row[c] for c in self.LOG_COLUMNS])
        print(f"  {stage:6s} offset {offset * 1e3:+7.1f} mV: closure {loop['closure']:+.4g} C/m^2 "
              f"({100 * row['closure_rel']:+.2f} % of the loop height), peak {result.peak_divisions:.2f} div, "
              f"on {1e3 * result.on_time_s:.0f} ms")
        return dict(row, loop=loop)

    def combination(self, writer, frequency, amplitude) -> tuple[dict | None, str, dict, float]:
        """Grid, line fit, extension, one loop at the closing offset; returns
        (result row, offset status, line fit, peak current in A). Result row
        None: peak current below MIN_PEAK_CURRENT_A."""
        limit = min(MAX_OFFSET_V, MAX_VOLTAGE_V - amplitude, self.cfg.waveform.safety_max_voltage_v - amplitude)
        self.volts = voltage_scale(amplitude + limit)  # fixed over the offset search: the peak |V| it can reach
        peak_a = self.auto_range(frequency, amplitude)
        if peak_a < MIN_PEAK_CURRENT_A:
            return None, "low current", {}, peak_a
        grid = [float(o) for o in OFFSETS_V if abs(o) <= limit + 1e-9]
        if len(grid) < 3:  # too little room under MAX_VOLTAGE_V for a line fit: offset 0 only
            nan = float("nan")
            print(f"  only {limit * 1e3:.0f} mV of room under {MAX_VOLTAGE_V:g} V: offset 0 only, no search")
            return (self.measure(writer, frequency, amplitude, 0.0, "grid"), "no offset room",
                    {"noise": nan, "slope": nan, "root": nan, "root_se": nan}, peak_a)
        rows = [self.measure(writer, frequency, amplitude, o, "grid") for o in grid]
        step = float(np.min(np.diff(np.sort(OFFSETS_V))))
        while True:
            fit = fit_closure([r["offset_v"] for r in rows], [r["closure_c_per_m2"] for r in rows])
            measured = sorted(r["offset_v"] for r in rows)
            if not fit["significant"]:  # no real slope, or a crossing too far / too vague to use
                status, target = ("crossing uncertain" if fit["trend"] else "closed within noise"), 0.0
                break
            if measured[0] - 1e-9 <= fit["root"] <= measured[-1] + 1e-9:
                status, target = "fit", fit["root"]
                break
            offset = round(measured[-1] + step if fit["root"] > measured[-1] else measured[0] - step, 4)
            if abs(offset) > limit + 1e-9:
                status, target = "beyond limit", float(np.clip(fit["root"], -limit, limit))
                break
            rows.append(self.measure(writer, frequency, amplitude, offset, "extend"))
        print(f"  line fit: slope {fit['slope']:+.3g} C/m^2 per V ({abs(fit['slope']) / fit['slope_se']:.1f} s.e.), "
              f"noise {fit['noise']:.2g} C/m^2, crossing {1e3 * fit['root']:+.1f} +/- {1e3 * fit['root_se']:.1f} mV "
              f"-> {status}")
        target = round(target, 4)
        same = [r for r in rows if abs(r["offset_v"] - target) < 5e-5]
        best = same[0] if same else self.measure(writer, frequency, amplitude, target, "fit")
        return best, status, fit, peak_a

    def run(self) -> None:
        summary_columns = ["frequency_hz", "amplitude_v", "best_offset_v", "closure_c_per_m2", "closure_rel",
                           "loop_height_c_per_m2", "pr_plus_c_per_m2", "pr_minus_c_per_m2", "vc_plus_v",
                           "vc_minus_v", "offset_status", "closure_noise_c_per_m2", "closure_slope_c_per_m2_per_v",
                           "fit_offset_v", "fit_offset_se_v", "current_scale_v_per_div", "peak_current_a", "status",
                           "trace_file", "loop_file"]

        def write_summary(**values):
            summary_writer.writerow([values.get(c, "") for c in summary_columns])
            summary.flush()

        too_low: set[float] = set()  # amplitudes whose current fell below MIN_PEAK_CURRENT_A
        with self.log_path.open("w", newline="") as log, self.summary_path.open("w", newline="") as summary:
            writer, summary_writer = csv.writer(log), csv.writer(summary)
            writer.writerow(self.LOG_COLUMNS)
            summary_writer.writerow(summary_columns)
            for frequency in sorted(FREQUENCIES_HZ, reverse=True):
                for amplitude in AMPLITUDES_V:
                    print(f"\n{frequency:g} Hz, {amplitude:g} V:")
                    if amplitude in too_low:
                        print("  skipped: the current was too small already at a higher frequency")
                        write_summary(frequency_hz=frequency, amplitude_v=amplitude, status="low current")
                        continue
                    best, offset_status, fit, peak_a = self.combination(writer, frequency, amplitude)
                    log.flush()
                    if best is None:
                        too_low.add(amplitude)
                        print(f"  skipped: peak current {peak_a * 1e6:.1f} uA < {MIN_PEAK_CURRENT_A * 1e6:g} uA; "
                              "lower frequencies at this amplitude are skipped too")
                        write_summary(frequency_hz=frequency, amplitude_v=amplitude, peak_current_a=peak_a,
                                      status="low current")
                        continue
                    loop_name = best["trace_file"].replace("trace_", "loop_", 1)
                    _write_loop(self.folder / loop_name, best["loop"])
                    write_summary(**{c: best[c] for c in summary_columns[3:10]}, frequency_hz=best["frequency_hz"],
                                  amplitude_v=amplitude, best_offset_v=best["offset_v"], offset_status=offset_status,
                                  closure_noise_c_per_m2=fit["noise"], closure_slope_c_per_m2_per_v=fit["slope"],
                                  fit_offset_v=fit["root"], fit_offset_se_v=fit["root_se"],
                                  current_scale_v_per_div=best["current_scale_v_per_div"], peak_current_a=peak_a,
                                  status="ok", trace_file=best["trace_file"], loop_file=loop_name)
                    print(f"  -> offset {best['offset_v'] * 1e3:+.1f} mV ({offset_status}), closure "
                          f"{100 * best['closure_rel']:+.2f} %, Pr+ {best['pr_plus_c_per_m2']:.4g}, "
                          f"Pr- {best['pr_minus_c_per_m2']:.4g} C/m^2, Vc+ {best['vc_plus_v']:.3g}, "
                          f"Vc- {best['vc_minus_v']:.3g} V")


def run_hysteresis(cfg: ExperimentConfig) -> Path:
    for frequency in FREQUENCIES_HZ:  # fail now, not an hour in
        points = triangle(frequency, 1.0, 0.0, cfg.waveform.sample_rate_hz).voltage_v.size
        if points > cfg.waveform.maximum_arb_points:
            raise ValueError(f"{frequency:g} Hz needs {points} AWG points (limit {cfg.waveform.maximum_arb_points})")
    if max(AMPLITUDES_V) > MAX_VOLTAGE_V:
        raise ValueError(f"Amplitudes must not exceed MAX_VOLTAGE_V = {MAX_VOLTAGE_V} V")
    cfg = dataclasses.replace(cfg, waveform=dataclasses.replace(
        cfg.waveform, safety_max_voltage_v=min(cfg.waveform.safety_max_voltage_v, MAX_VOLTAGE_V)))
    save_run_config(cfg)
    print(f"Hysteresis test: {FREQUENCIES_HZ} Hz x {AMPLITUDES_V} V, offsets {list(OFFSETS_V)} V "
          f"(extended toward the line's zero crossing if needed, |V| <= {MAX_VOLTAGE_V} V). "
          f"Folder: {cfg.output_directory}")
    stop_window = StopWindow("Hysteresis test")
    test = HysteresisTest(cfg, stop_window)
    try:
        test.run()
    except StopRequested:
        print("Stop requested -- ended cleanly after the last measurement.")
    except KeyboardInterrupt:
        print("\nHysteresis test stopped by user (Ctrl+C).")
    finally:
        stop_window.close()
        ArbGenerator(cfg).output(False)
        print("AWG output confirmed off.")
        print(f"Time under voltage: {test.on_time_s:.1f} s in total, {test.cycles:.3g} triangle periods.")
    return test.summary_path


# ---------------------------------------------------------------- plots

def _shades(values, colormap: str) -> dict:
    """One hue, light (smallest) to dark (largest): an ordered magnitude."""
    values = sorted(values)
    return dict(zip(values, matplotlib.colormaps[colormap](np.linspace(0.45, 1.0, len(values)))))


def _frequency_label(f: float) -> str:
    return f"{f / 1e6:g} MHz" if f >= 1e6 else f"{f / 1e3:g} kHz" if f >= 1e3 else f"{f:g} Hz"


def _panels(n: int):
    columns = min(n, 3)
    rows = int(np.ceil(n / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(4.2 * columns + 1.8, 3.6 * rows), squeeze=False,
                                layout="constrained")
    for axis in axes.flat[n:]:
        axis.set_visible(False)
    return figure, axes.flat


def _loops_figure(summary: pd.DataFrame, folder: Path, panel_by: str, curve_by: str, output: Path) -> Path:
    panels = sorted(summary[panel_by].unique())
    colors = _shades(summary[curve_by].unique(), "Blues" if curve_by == "amplitude_v" else "Purples")
    figure, axes = _panels(len(panels))
    for axis, key in zip(axes, panels):
        for _, row in summary[summary[panel_by] == key].sort_values(curve_by).iterrows():
            loop = pd.read_csv(folder / row["loop_file"])
            label = f"{row['amplitude_v']:g} V" if curve_by == "amplitude_v" else _frequency_label(row["frequency_hz"])
            axis.plot(loop["voltage_v"], loop["p_centred_c_per_m2"], color=colors[row[curve_by]], linewidth=1.5,
                      label=label)
        axis.axhline(0, color="0.6", linewidth=0.6)
        axis.axvline(0, color="0.6", linewidth=0.6)
        title = _frequency_label(key) if panel_by == "frequency_hz" else f"{key:g} V"
        axis.set(title=title, xlabel="V (device) (V)", ylabel="P = ∫I dt / area, centred (C/m²)")
        axis.grid(True, alpha=0.3)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside right center",
                          title="Amplitude" if curve_by == "amplitude_v" else "Frequency")
    figure.suptitle("Hysteresis loops at the closing offset (all current as polarization)")
    figure.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output


def _offset_search_figure(log: pd.DataFrame, summary: pd.DataFrame, output: Path) -> Path:
    frequencies = sorted(summary["frequency_hz"].unique())
    colors = _shades(log["amplitude_v"].unique(), "Blues")
    figure, axes = _panels(len(frequencies))
    for axis, frequency in zip(axes, frequencies):
        rows = log[np.isclose(log["frequency_hz"], frequency)]
        for amplitude, group in rows.groupby("amplitude_v"):
            group = group.sort_values("offset_v")
            axis.plot(group["offset_v"] * 1e3, 100 * group["closure_rel"], color=colors[amplitude], marker="o",
                      markersize=4, linewidth=1.2, label=f"{amplitude:g} V")
            best = summary[np.isclose(summary["frequency_hz"], frequency) & (summary["amplitude_v"] == amplitude)]
            axis.plot(best["best_offset_v"] * 1e3, 100 * best["closure_rel"], linestyle="none", marker="o",
                      markersize=9, markerfacecolor="none", markeredgecolor="black", markeredgewidth=1.2)
        axis.axhline(0, color="0.4", linewidth=0.8)
        axis.set(title=_frequency_label(frequency), xlabel="Offset (mV)", ylabel="Closure / loop height (%)")
        axis.grid(True, alpha=0.3)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside right center", title="Amplitude\n(ring: chosen)")
    figure.suptitle("Offset search: P(end) − P(start) over one period")
    figure.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output


def _summary_figure(summary: pd.DataFrame, output: Path) -> Path:
    colors = _shades(summary["frequency_hz"].unique(), "Purples")
    figure, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    panels = [(axes[0, 0], [("best_offset_v", "-", 1e3)], "Closing offset (mV)"),
              (axes[0, 1], [("closure_rel", "-", 100)], "Closure left / loop height (%)"),
              (axes[1, 0], [("pr_plus_c_per_m2", "-", 1), ("pr_minus_c_per_m2", "--", -1)],
               "Pr+ (solid), −Pr− (dashed) (C/m²)"),
              (axes[1, 1], [("vc_plus_v", "-", 1), ("vc_minus_v", "--", -1)], "Vc+ (solid), −Vc− (dashed) (V)")]
    for axis, series, ylabel in panels:
        for frequency, group in summary.groupby("frequency_hz"):
            group = group.sort_values("amplitude_v")
            for column, style, factor in series:
                axis.plot(group["amplitude_v"], factor * group[column], linestyle=style, marker="o", markersize=5,
                          linewidth=1.5, color=colors[frequency],
                          label=_frequency_label(frequency) if style == "-" else None)
        axis.set(xlabel="Amplitude (V)", ylabel=ylabel)
        axis.grid(True, alpha=0.3)
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside right center", title="Frequency")
    figure.suptitle("Hysteresis loop metrics at the closing offset")
    figure.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output


def plot_all(summary_path: Path) -> None:
    summary = pd.read_csv(summary_path)
    summary = summary[summary["status"] == "ok"] if "status" in summary else summary
    if summary.empty:
        print("No finished combination to plot.")
        return
    folder = summary_path.parent
    log = pd.read_csv(summary_path.with_name(summary_path.name.replace("hysteresis_summary_", "hysteresis_log_")))
    for path in (_loops_figure(summary, folder, "frequency_hz", "amplitude_v",
                               folder / "hysteresis_loops_by_frequency.png"),
                 _loops_figure(summary, folder, "amplitude_v", "frequency_hz",
                               folder / "hysteresis_loops_by_amplitude.png"),
                 _offset_search_figure(log, summary, folder / "hysteresis_offset_search.png"),
                 _summary_figure(summary, folder / "hysteresis_summary.png")):
        print(f"Plot: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replot", type=Path, help="existing hysteresis_summary_*.csv to plot (no measurement)")
    args = parser.parse_args()
    if args.replot:
        plot_all(args.replot)
        return
    cfg = load_config()
    cfg = dataclasses.replace(cfg, data_mother_path=cfg.data_mother_path / TEST_NAME, sweep_tag="hysteresis")
    summary_path = run_hysteresis(cfg)
    if summary_path.exists():
        plot_all(summary_path)


if __name__ == "__main__":
    main()
