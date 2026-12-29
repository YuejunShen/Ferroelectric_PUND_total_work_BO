"""MP4/GIF of one run, one frame per measurement, from its saved CSV files.
Panels: P rise voltage, I_P over P's rise, cumulative work integral(V*I dt)
("pu": over Work's window -- P's rise, or through gap2; "cycle": over one period from P's start), the Work and
constraint-charge histories, and the current the constraint integrates
("pu": U's rise; "cycle": the reset pulse)."""

import json
from pathlib import Path

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from ..analysis import window_cumulative, work_window_s
from ..config import PUNDWaveformConfig
from ..leakage import load_curve
from ..schemes import scheme_of
from ..waveform import pund_timing, rise_voltage

# Marker = phase, color = feasibility.
_PHASE_MARKERS = {"linear rise": "s", "linear reference": "s", "random initial": "x", "BO optimization": "o",
                  "confirmation reference": "s", "confirmation": "D"}
_FEASIBLE_COLORS = {True: "tab:green", False: "tab:red"}
_LEGEND_HANDLES = [
    Line2D([0], [0], marker="s", linestyle="None", markerfacecolor="none", markeredgecolor="k", label="linear rise"),
    Line2D([0], [0], marker="x", linestyle="None", color="k", label="random initial"),
    Line2D([0], [0], marker="o", linestyle="None", markerfacecolor="none", markeredgecolor="k", label="BO optimization"),
    Line2D([0], [0], marker="D", linestyle="None", markerfacecolor="none", markeredgecolor="k", label="confirmation"),
    Line2D([0], [0], marker="o", linestyle="None", color=_FEASIBLE_COLORS[True], label="feasible"),
    Line2D([0], [0], marker="o", linestyle="None", color=_FEASIBLE_COLORS[False], label="infeasible"),
    Line2D([0], [0], color="k", linestyle="--", linewidth=1, label="linear rise work"),
]


def default_output_path(history_path: Path) -> Path:
    return history_path.with_name(history_path.stem.replace("bo_history_", "bo_evolution_", 1) + ".mp4")


def latest_history(folder: Path) -> Path:
    """Newest bo_history_*.csv in folder or anywhere below it."""
    files = list(Path(folder).rglob("bo_history_*.csv"))
    if not files:
        raise FileNotFoundError(f"No bo_history_*.csv under {folder}")
    return max(files, key=lambda path: path.stat().st_mtime)


def load_waveform_config(history_path: Path) -> PUNDWaveformConfig:
    """The waveform settings saved next to the history (run_config_<timestamp>.json)."""
    timestamp = history_path.stem.removeprefix("bo_history_")
    saved = json.loads((history_path.parent / f"run_config_{timestamp}.json").read_text())
    return PUNDWaveformConfig.from_saved(saved["waveform"])


def _padded_bounds(values, pad_frac=0.05):
    values = np.asarray(values, dtype=float)
    low, high = float(values.min()), float(values.max())
    pad = pad_frac * (high - low) if not np.isclose(low, high) else pad_frac * max(abs(low), 1.0)
    return low - pad, high + pad


def _scatter_by_phase(axis, past, values):
    for phase, marker in _PHASE_MARKERS.items():
        subset = past[past["phase"] == phase]
        if not subset.empty:
            axis.scatter(subset["evaluation"], values.loc[subset.index], s=32 if marker == "x" else 22,
                         alpha=0.85, c=subset["feasible"].map(_FEASIBLE_COLORS), marker=marker)


def make_video(history_path: Path, output_path: Path, waveform_cfg: PUNDWaveformConfig, fps: int = 6) -> Path:
    history = pd.read_csv(history_path).sort_values("evaluation").reset_index(drop=True)
    history["feasible"] = history["feasible"].astype(str).str.lower().eq("true")
    controls_columns = sorted((name for name in history if name.startswith("V") and name[1:].isdigit()),
                              key=lambda name: int(name[1:]))
    rises = [pd.read_csv(history_path.parent / name) for name in history["rise_file"]]
    traces = [pd.read_csv(history_path.parent / name) for name in history["trace_file"]]
    timing = pund_timing(waveform_cfg)
    scheme = scheme_of(waveform_cfg)
    cycle = waveform_cfg.scheme == "cycle"
    leakage = load_curve(waveform_cfg.leakage_curve_file) if waveform_cfg.leakage_curve_file else None
    basis = waveform_cfg.rise_basis
    control_label = "Bernstein coefficients" if basis == "bernstein" else "BO control knots"

    rise_time = rises[0]["rise_time_s"].to_numpy(float)
    time_us = rise_time * 1e6
    rise_v = [r["rise_voltage_v"].to_numpy(float) for r in rises]
    rise_i = [r["rise_current_a"].to_numpy(float) for r in rises]
    whole = [(t["time_s"].to_numpy(float), t["voltage_v"].to_numpy(float), t["current_a"].to_numpy(float))
             for t in traces]
    if cycle:
        # Cumulative work over one period from P's start; the reset's current
        # in the second captured period (the first starts at the trace's edge).
        work_time, work_duration = np.linspace(0.0, timing.period_duration_s, 2000), timing.period_duration_s
        charge_time = np.linspace(0.0, timing.reset_window_s, 2000)
        charge_start = timing.period_duration_s + timing.reset_start_s
    else:
        # Work's window; past P's rise, 50 more display points over the short
        # fall + gap2 so the energy given back there shows.
        work_duration = work_window_s(timing, waveform_cfg.work_to_gap2_end)
        work_time = (np.union1d(rise_time, np.linspace(timing.rise_time_s, work_duration, 50))
                     if waveform_cfg.work_to_gap2_end else rise_time)
        charge_time, charge_start = np.linspace(0.0, timing.u_rise_time_s, 2000), timing.u_rise_start_s
    # Running work integrated on the scope's samples (as Work itself), then
    # shown on the display grid: integrating on the display grid misses spikes.
    work_t = []
    for t, v, i in whole:
        i_work = i - leakage(v) if leakage is not None else i
        fine_t, running = window_cumulative(t, v * i_work, timing.p_rise_start_s, work_duration, timing)
        work_t.append(np.interp(work_time, fine_t, running))
    charge_i = [np.interp(charge_start + charge_time, t, i) for t, _, i in whole]
    work_us, charge_us = work_time * 1e6, charge_time * 1e6
    ref = int(np.flatnonzero(history["phase"].isin(["linear rise", "linear reference"]).to_numpy())[0])
    excess_work = history["Work"] / history["WORK_SCALE"] - 1.0
    # Fixed axis limits for the whole video. The constraint axis zooms on the
    # limit: protocols far beyond it sit on the edge instead.
    bounds = {"v": _padded_bounds(np.concatenate(rise_v)), "i": _padded_bounds(np.concatenate(rise_i) * 1e3),
              "w": _padded_bounds(np.concatenate(work_t) * 1e12), "ci": _padded_bounds(np.concatenate(charge_i) * 1e3),
              "excess": _padded_bounds(excess_work)}
    charge, target, limit = history[scheme.constraint], history[scheme.target], history[scheme.limit]
    band = (limit - target).abs()
    if scheme.upper:
        low, high = min(charge.min(), target.min()), (limit + 4.0 * band).max()
        bounds["c"] = (low - 0.05 * (high - low), high)
    else:
        low, high = (limit - 4.0 * band).min(), max(charge.max(), target.max())
        bounds["c"] = (low, high + 0.05 * (high - low))
    charge_shown = charge.clip(*bounds["c"])
    evaluations = history["evaluation"].to_numpy(float)

    # The control panel may have put pyplot in interactive mode; this figure
    # only renders to a file, so no window should pop up.
    was_interactive = plt.isinteractive()
    plt.ioff()
    figure, axes = plt.subplots(2, 3, figsize=(17, 8))
    (ax_v, ax_i, ax_w), (ax_work, ax_c, ax_ci) = axes

    def update(frame):
        row = history.iloc[frame]
        past = history.iloc[: frame + 1]
        for axis in axes.ravel():
            axis.clear()
        controls = row[controls_columns].to_numpy(float)
        ax_v.plot(time_us, rise_v[ref], "k--", linewidth=1.2, label="linear rise V(t)")
        ax_v.plot(time_us, rise_v[frame], color="tab:blue", linewidth=2, label="measured V(t)")
        ax_v.plot(time_us, rise_voltage(controls, rise_time / rise_time[-1], basis), color="tab:cyan",
                  linestyle=":", linewidth=1.5, label=f"commanded V(t) ({basis})")
        ax_v.scatter(np.linspace(0.0, time_us[-1], controls.size), controls, color="tab:blue", s=24,
                     zorder=4, label=control_label)
        ax_v.set(title="P rise voltage", xlabel="Rise time (us)", ylabel="Voltage (V)", ylim=bounds["v"])
        ax_i.plot(time_us, rise_i[ref] * 1e3, "k--", linewidth=1.2, label="linear rise I_P(t)")
        ax_i.plot(time_us, rise_i[frame] * 1e3, color="tab:orange", linewidth=1.8, label="measured I_P(t)")
        ax_i.set(title="P rise current (nothing subtracted)", xlabel="Rise time (us)", ylabel="Current (mA)",
                 ylim=bounds["i"])
        ax_w.plot(work_us, work_t[ref] * 1e12, "k--", linewidth=1.2, label="linear rise")
        ax_w.plot(work_us, work_t[frame] * 1e12, color="tab:blue", linewidth=2, label="measured")
        ax_w.set(title="Work so far = Integral V*I dt, one period from P's start" if cycle
                 else "Work so far = Integral V*I_P dt" + (", P rise + fall + gap2" if waveform_cfg.work_to_gap2_end
                                                            else ", P rise"), xlabel="Time (us)", ylabel="Work (pJ)",
                 xlim=(work_us[0], work_us[-1]), ylim=bounds["w"])
        ax_ci.plot(charge_us, charge_i[ref] * 1e3, "k--", linewidth=1.2, label="after linear P")
        ax_ci.plot(charge_us, charge_i[frame] * 1e3, color="tab:purple", linewidth=1.8, label="measured")
        ax_ci.set(title="Reset pulse current (less switching = P left unswitched)" if cycle
                  else "U rise current (linear U; extra = P left switching)", xlabel="Time (us)",
                  ylabel="Current (mA)", xlim=(charge_us[0], charge_us[-1]), ylim=bounds["ci"])
        for axis in (ax_v, ax_i):
            axis.set_xlim(time_us[0], time_us[-1])
        for axis in (ax_v, ax_i, ax_w, ax_ci):
            axis.legend(loc="upper left", fontsize=8)

        _scatter_by_phase(ax_work, past, excess_work)
        ax_work.axhline(0.0, color="k", linestyle="--", linewidth=1)
        ax_work.set(title="Work without leakage vs. linear rise" if leakage is not None else "Total work vs. linear rise", xlabel="Evaluation", ylabel="Work / linear rise Work - 1",
                    xlim=(-1, len(history)), ylim=bounds["excess"])
        ax_work.legend(handles=_LEGEND_HANDLES, loc="upper right", fontsize=8, ncol=2)
        _scatter_by_phase(ax_c, past, charge_shown)
        ax_c.plot(evaluations, target, color="k", linestyle="--", linewidth=1.2,
                  label="full-switch reference" if cycle else "linear-rise U charge")
        ax_c.plot(evaluations, limit, color="tab:red", linestyle=":", linewidth=1.6, label="limit (feasibility boundary)")
        ax_c.set(title=f"{scheme.constraint} (beyond the axis: on its edge)", xlabel="Evaluation",
                 ylabel=scheme.constraint_label, xlim=(-1, len(history)), ylim=bounds["c"])
        ax_c.legend(loc="best", fontsize=8)
        for axis in axes.ravel():
            axis.grid(True, alpha=0.3)
        figure.suptitle(f"Evaluation {int(row['evaluation'])} | {row['phase']} | "
                        f"Work={row['Work'] * 1e12:.1f} pJ | {scheme.constraint}={row[scheme.constraint]:.4g} C/m^2 "
                        f"(limit {row[scheme.limit]:.4g}) | feasible={bool(row['feasible'])}", fontsize=13)
        figure.tight_layout(pad=2.0)
        return []

    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()
    if suffix not in (".mp4", ".gif"):
        raise ValueError(f"Unsupported video extension {suffix!r}; use .mp4 or .gif.")
    writer = animation.FFMpegWriter(fps=fps) if suffix == ".mp4" else animation.PillowWriter(fps=fps)
    animation.FuncAnimation(figure, update, frames=len(history), interval=1000 / fps, blit=False).save(
        output_path, writer=writer)
    plt.close(figure)
    if was_interactive:
        plt.ion()
    return output_path
