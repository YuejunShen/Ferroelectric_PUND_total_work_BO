"""SI figure: measured voltage and current over one whole PUND period (reset,
P, U) for the linear rise (top) and the BO optimum (bottom), at one rise time.

The run is the best run (highest confirmed Work reduction, meeting the charge
limit) at the rise time closest to the one asked for in a "pu" rise-time
sweep. Each panel is the mean of that run's confirmation traces: the winning
shape's repeats (bottom) and the linear confirmation references (top).

  si_protocol_traces_tau<tau>us.png/.pdf, ..._data.csv  in the output folder

python -m total_work_bo.plots.si_traces <sweep folder> <tau in us> <output folder>
"""

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..config import PUNDWaveformConfig, data_path
from ..waveform import pund_timing
from .style import BLUE, INK, INK2, STYLE, WIDTH_IN, letter, save

V_COLOR, I_COLOR = INK, BLUE
WINDOW = "#e9eef5"  # P rise (Work) and U rise (U charge) windows


def mean_trace(files: str, grid: np.ndarray):
    """V and I of the trace_* files of these rise files, averaged on grid."""
    v, i = [], []
    for rise in (data_path(p) for p in files.split(";") if p):
        trace = pd.read_csv(rise.with_name("trace_" + rise.name.removeprefix("rise_")))
        v.append(np.interp(grid, trace.time_s, trace.voltage_v))
        i.append(np.interp(grid, trace.time_s, trace.current_a))
    return np.mean(v, axis=0), np.mean(i, axis=0), len(v)


def draw(sweep: Path, tau_us: float, out: Path):
    runs = pd.read_csv(sweep / "sweep_all_runs.csv")
    runs["tau_us"] = runs.rise_time_s * 1e6
    tau_pick = runs.tau_us.iloc[(runs.tau_us - tau_us).abs().argmin()]
    at = runs[np.isclose(runs.tau_us, tau_pick)].sort_values(["meets_target", "work_reduction_pct"],
                                                            ascending=[False, False])
    r = at.iloc[0]
    cfg = json.loads((sweep / r.run_folder / r.run_config).read_text())
    timing = pund_timing(PUNDWaveformConfig.from_saved(cfg["waveform"]))
    period = timing.period_duration_s
    grid = np.arange(0.0, period, 0.25e-9)
    lin_v, lin_i, n_lin = mean_trace(r.linear_rise_files, grid)
    bo_v, bo_i, n_bo = mean_trace(r.rise_files, grid)

    out.mkdir(parents=True, exist_ok=True)
    name = f"si_protocol_traces_tau{tau_pick:.3g}us"
    pd.DataFrame({"time_us": grid * 1e6, "V_linear_v": lin_v, "I_linear_mA": lin_i * 1e3,
                  "V_bo_v": bo_v, "I_bo_mA": bo_i * 1e3}).to_csv(out / f"{name}_data.csv", index=False)

    t = grid * 1e6
    p0, p1 = timing.p_rise_start_s * 1e6, (timing.p_rise_start_s + timing.rise_time_s) * 1e6
    u0, u1 = timing.u_rise_start_s * 1e6, (timing.u_rise_start_s + timing.u_rise_time_s) * 1e6
    i_max = 1.08 * max(np.abs(lin_i).max(), np.abs(bo_i).max()) * 1e3  # symmetric: I = 0 level with V = 0
    v_max = 2.6
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 1, figsize=(WIDTH_IN * 0.62, 3.9), sharex=True)
        fig.subplots_adjust(left=0.11, right=0.87, top=0.885, bottom=0.11, hspace=0.1)
        rows = (("Linear rise", lin_v, lin_i, n_lin, r.linear_work_j, r.linear_charge, None),
                ("BO optimum", bo_v, bo_i, n_bo, r.work_j, r.charge, r))
        for ax, (title, v, i, n, work, charge, best) in zip(axes, rows):
            for a, b in ((p0, p1), (u0, u1)):
                ax.axvspan(a, b, color=WINDOW, lw=0, zorder=0)
            ax.axhline(0, color=INK2, lw=0.4, zorder=1)
            ax.plot(t, v, color=V_COLOR, lw=0.9, zorder=3)
            ax.set_ylim(-v_max, v_max)
            ax.set_ylabel("Voltage (V)", color=V_COLOR)
            ia = ax.twinx()
            ia.plot(t, i * 1e3, color=I_COLOR, lw=0.7, zorder=2)
            ia.set_ylim(-i_max, i_max)
            ia.set_ylabel("Current (mA)", color=I_COLOR)
            ia.tick_params(axis="y", colors=I_COLOR, which="both", right=True)
            ia.spines["right"].set_color(I_COLOR)
            ax.tick_params(axis="y", right=False, which="both")
            ax.text(0.012, 0.965, f"{title}\n(mean of {n} traces)", transform=ax.transAxes, ha="left",
                    va="top", fontsize=6.5, color=INK, zorder=5)
            text = (f"$W$ = {work * 1e12:.1f} pJ\n$Q_U$ = {charge * 1e2:.2f} µC cm$^{{-2}}$")
            if best is not None:
                text += (f"\n{best.work_reduction_pct:.1f} % less work,\n"
                         f"$Q_U/Q_{{U,\\mathrm{{lin}}}}$ = {best.charge_NORM:.3f}")
            ax.text(0.995, 0.04, text, transform=ax.transAxes, ha="right", va="bottom", fontsize=5.8,
                    color=INK, zorder=5, bbox=dict(boxstyle="square,pad=0.25", fc="white", ec="none", alpha=0.85))
        top = axes[0]
        for x, label in ((0.5 * (timing.reset_start_s + timing.reset_window_s) * 1e6, "reset"),
                         (0.5 * (p0 + p1), "P rise\n($W=\\int VI\\,\\mathrm{d}t$)"),
                         (0.5 * (u0 + u1), "U rise\n($Q_U=\\int I\\,\\mathrm{d}t/A$)")):
            top.text(x, 1.02, label, transform=top.get_xaxis_transform(), ha="center", va="bottom",
                     fontsize=5.8, color=INK2)
        axes[-1].set_xlim(0, period * 1e6)
        axes[-1].set_xlabel("Time (µs)")
        letter(axes[0], "a", -0.1)
        letter(axes[1], "b", -0.1)
        fig.text(0.49, 0.995, f"One PUND period, rise time τ = {tau_pick:.3g} µs "
                 f"({cfg['waveform']['rise_basis'].capitalize()}, {cfg['bo']['rise_points']} points)",
                 ha="center", va="top", fontsize=7)
        save(fig, name, out)
        plt.close(fig)
    print(f"run: {r.run_folder}  W {r.work_j * 1e12:.2f} vs {r.linear_work_j * 1e12:.2f} pJ  "
          f"Q_U {r.charge:.4f} vs {r.linear_charge:.4f} C/m2  traces {n_bo}/{n_lin}")


if __name__ == "__main__":
    draw(Path(sys.argv[1]), float(sys.argv[2]), Path(sys.argv[3]))
