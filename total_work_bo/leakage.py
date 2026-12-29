"""Leakage current I_leak(V), and the work without it.

With waveform.leakage_curve_file set ("pu" only), the optimized Work is

    Work = integral(V * (I_P - I_leak(V)) dt)  over P's rise,

switching + capacitive, with the leakage taken as a function of the
momentary voltage alone. Work_total (nothing subtracted) and Work_leak =
integral(V * I_leak(V) dt) are recorded next to it; Work = Work_total - Work_leak.

The curve comes from a relaxation test (run_relaxation_test.py): the current
at the end of the 2 us flat tops, once the switching is over. Positive
voltages: mean of P's and U's flat tops, used as measured. Negative voltages:
the reset's flat top (at most ~2 uA, comparable to the scope's zero error), as
a power law through the points.

    python -m total_work_bo.leakage <relaxation run folder> <output folder>

writes leakage_curve.csv (voltage_v, current_a: the file for
waveform.leakage_curve_file), leakage_points.csv (every reading) and
leakage_curve.png.

Between the points the curve is a monotone interpolation on log-log axes;
beyond them it is a power law with the slope of the outer END_POINTS points,
so values above the highest measured voltage (2.0 V) are an extrapolation.
"""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from .config import data_path

END_POINTS = 3  # outer points behind the power law beyond the measured range
CURVE_NAME = "leakage_curve.csv"
# Read-out window before the end of a flat top, and the gaps used (long enough
# that nothing of the previous pulse is left, short enough to load quickly).
READ_WINDOW_S = (0.30e-6, 0.05e-6)
READ_GAPS_S = (1.27e-6, 14.38e-6)


class _Side:
    """|I|(|V|) of one polarity."""

    def __init__(self, volts: np.ndarray, amps: np.ndarray):
        order = np.argsort(volts)
        self.x, self.y = np.log(volts[order]), np.log(amps[order])
        self.inside = PchipInterpolator(self.x, self.y)
        n = min(END_POINTS, self.x.size) - 1
        self.low = (self.y[n] - self.y[0]) / (self.x[n] - self.x[0])
        self.high = (self.y[-1] - self.y[-1 - n]) / (self.x[-1] - self.x[-1 - n])

    def __call__(self, volts: np.ndarray) -> np.ndarray:
        x = np.log(volts)
        y = self.inside(np.clip(x, self.x[0], self.x[-1]))
        y = y + self.low * np.minimum(x - self.x[0], 0.0) + self.high * np.maximum(x - self.x[-1], 0.0)
        return np.exp(y)


class LeakageCurve:
    """I_leak(V) in A from (V, I) points; a polarity without points: 0."""

    def __init__(self, voltage_v, current_a):
        v, i = np.asarray(voltage_v, dtype=float), np.asarray(current_a, dtype=float)
        if v.shape != i.shape or v.ndim != 1 or np.any(v == 0) or np.any(v * i <= 0):
            raise ValueError("Leakage points need V != 0 and a current of the same sign")
        self.sides = {}
        for sign in (1, -1):
            use = np.sign(v) == sign
            if use.sum() == 1:
                raise ValueError("Leakage curve: at least 2 points per polarity")
            if use.any():
                self.sides[sign] = _Side(np.abs(v[use]), np.abs(i[use]))

    def __call__(self, voltage_v) -> np.ndarray:
        v = np.asarray(voltage_v, dtype=float)
        out = np.zeros_like(v)
        for sign, side in self.sides.items():
            use = np.sign(v) == sign
            out[use] = sign * side(np.abs(v[use]))
        return out


@lru_cache(maxsize=8)
def load_curve(path: str) -> LeakageCurve:
    """The curve in a leakage_curve.csv (a lab-PC path also works on a copy of the data, config.data_path)."""
    table = pd.read_csv(data_path(path))
    return LeakageCurve(table["voltage_v"], table["current_a"])


def flat_top_currents(folder: Path) -> pd.DataFrame:
    """Voltage and current at the end of the reset's, P's and U's flat tops, per measurement."""
    import json
    waveform = json.loads(next(folder.glob("run_config_*.json")).read_text())["waveform"]
    log = pd.read_csv(next(folder.glob("relaxation_log_*.csv")))
    rows = []
    for _, m in log.iterrows():
        if not np.isclose(m["gap_s"], READ_GAPS_S, rtol=1e-6).any():
            continue
        t, i, v = pd.read_csv(folder / m["trace_file"], usecols=["time_s", "current_a", "voltage_v"]).to_numpy().T
        edge, gap = waveform["other_ramp_time_s"], m["gap_s"]
        reset_end = waveform["pre_baseline_s"] + edge + waveform["reset_pulse_width_s"]
        p_end = reset_end + edge + gap + waveform["rise_time_s"] + waveform["p_flat_top_s"]
        u_end = p_end + edge + gap + waveform["u_rise_time_s"] + waveform["pulse_width_s"]
        for pulse, end in (("reset", reset_end), ("P", p_end), ("U", u_end)):
            use = (t >= end - READ_WINDOW_S[0]) & (t < end - READ_WINDOW_S[1])
            rows.append({"amplitude_v": m["amplitude_v"], "round": int(m["round"]), "gap_s": gap, "pulse": pulse,
                         "voltage_v": v[use].mean(), "current_a": i[use].mean()})
    return pd.DataFrame(rows)


def curve_points(readings: pd.DataFrame) -> pd.DataFrame:
    """leakage_curve.csv's rows, from the most negative voltage up."""
    positive = readings[readings["pulse"] != "reset"].groupby("amplitude_v")[["voltage_v", "current_a"]].mean()
    reset = readings[readings["pulse"] == "reset"].groupby("amplitude_v")[["voltage_v", "current_a"]].mean()
    volts, amps = -reset["voltage_v"].to_numpy(), -reset["current_a"].to_numpy()
    exponents = np.linspace(1.0, 10.0, 181)
    fits = [(volts / volts.max()) ** n for n in exponents]
    scales = [float(f @ amps / (f @ f)) for f in fits]
    best = int(np.argmin([np.sum((amps - s * f) ** 2) for s, f in zip(scales, fits)]))
    negative = pd.DataFrame({"voltage_v": -volts, "current_a": -scales[best] * fits[best]})
    return pd.concat([negative.sort_values("voltage_v"), positive.sort_values("voltage_v")], ignore_index=True)


def plot_curve(readings: pd.DataFrame, points: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    curve = LeakageCurve(points["voltage_v"], points["current_a"])
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    v = np.linspace(-2.0, 2.4, 881)
    known = v <= points["voltage_v"].max()
    for ax in axes:
        ax.plot(v[known], curve(v[known]) * 1e6, color="0.15", lw=1.5, label="I_leak(V) used")
        ax.plot(v[~known], curve(v[~known]) * 1e6, color="0.15", lw=1.5, ls="--", label="extrapolated")
        for pulse, color, marker in (("reset", "tab:gray", "v"), ("P", "tab:orange", "o"), ("U", "tab:blue", "s")):
            r = readings[readings["pulse"] == pulse]
            ax.plot(r["voltage_v"], r["current_a"] * 1e6, marker, color=color, ms=4, mfc="none",
                    label=f"end of {pulse}'s flat top")
        ax.set(xlabel="Voltage (V)", ylabel="Leakage current (µA)")
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].set(yscale="log", xlim=(0.8, 2.45), ylim=(0.5, 300))
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Leakage curve I_leak(V) from a relaxation test.")
    parser.add_argument("relaxation_run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    readings = flat_top_currents(args.relaxation_run)
    points = curve_points(readings)
    args.output.mkdir(parents=True, exist_ok=True)
    readings.to_csv(args.output / "leakage_points.csv", index=False)
    points.to_csv(args.output / CURVE_NAME, index=False)
    plot_curve(readings, points, args.output / "leakage_curve.png")
    curve = LeakageCurve(points["voltage_v"], points["current_a"])
    print(points.assign(current_ua=points["current_a"] * 1e6).round(4).to_string(index=False))
    print("Extrapolated (uA):", {u: round(float(curve(np.array([u]))[0]) * 1e6, 1) for u in (2.1, 2.2, 2.3, 2.4)})


if __name__ == "__main__":
    main()
