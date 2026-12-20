"""Publication figure of the measurement scheme ("pu"), from one BO run's data.

  a  setup and closed loop (AWG -> capacitor -> scope -> optimizer -> AWG)
  b  one measured PUND period, V and I/A, linear and optimized P rise
  c  the two quantities: Work = integral(V I_P dt) over P's rise (power, its area)
     and the U charge Q_U = integral(I_U dt)/A over U's linear rise (running
     integral), with the feasibility limit Q_U <= (1 + tol) Q_U,lin
  d  the Bernstein rise parametrization, linear and optimized coefficients
  e  the run measurement by measurement (W / W_lin), aligned with its blocks
Linear = mean of the run's confirmation-reference traces; optimized = mean of
the confirmed optimum's repeats (confirm_summary rank 1).

  Fig_measurement_scheme.pdf/.svg/.png in the output folder

python -m total_work_bo.plots.measurement_scheme <run folder> <output folder>
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.ticker import NullFormatter

from ..analysis import window_cumulative
from ..config import PUNDWaveformConfig
from ..waveform import pund_timing, rise_voltage

MM = 1 / 25.4
INK, MUTED = "#222222", "#9a9a9a"
RANDOM, BO, BEST = "#eb6834", "#2a78d6", "#2f9e6e"
BOX_FILL = "#f3f3f3"
LINEAR = ("linear rise", "linear reference", "confirmation reference")
STYLE = {"font.family": "Arial", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6,
         "ytick.labelsize": 6, "legend.fontsize": 6, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
         "ytick.major.width": 0.6, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
         "lines.linewidth": 1.0, "legend.frameon": False, "legend.handlelength": 1.6,
         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none"}


def _controls(row) -> np.ndarray:
    return np.array([row[c] for c in row.index if c.startswith("V") and c[1:].isdigit()], dtype=float)


def _mean_trace(run_dir: Path, rows: pd.DataFrame) -> pd.DataFrame:
    """Mean of full scope traces (time from the AWG period start), on the first trace's grid."""
    traces = [pd.read_csv(run_dir / name) for name in rows["trace_file"]]
    t = traces[0]["time_s"].to_numpy()
    mean = {c: np.mean([np.interp(t, tr["time_s"], tr[c]) for tr in traces], axis=0)
            for c in ("current_a", "voltage_v")}
    return pd.DataFrame({"time_s": t, **mean})


def _box(axis, x, y, width, height, text, fontsize=6.5, text_y=None):
    axis.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0,rounding_size=1.2",
                                  facecolor=BOX_FILL, edgecolor=INK, linewidth=0.6))
    axis.text(x + width / 2, y + height / 2 if text_y is None else text_y, text, ha="center",
              va="center" if text_y is None else "top", fontsize=fontsize, linespacing=1.3)


def _arrow(axis, start, end, connection="arc3"):
    axis.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=6, color=INK, linewidth=0.7,
                                   connectionstyle=connection, shrinkA=0, shrinkB=0))


def panel_setup(axis, config, tolerance):
    axis.set_xlim(0, 88)
    axis.set_ylim(0, 50)
    axis.axis("off")
    side_um = math.sqrt(config["device"]["electrode_area_m2"]) * 1e6
    _box(axis, 19, 39, 50, 10, "Computer: Bayesian optimization\n(Xopt, constrained expected improvement)",
         fontsize=6)
    _box(axis, 1, 8, 21, 22, "AWG\n100 MSa s$^{-1}$", text_y=28.5)
    _box(axis, 63, 5, 24, 30, f"Oscilloscope\n{config['instruments']['average_count']} averages", text_y=33.5)
    wire = dict(color=INK, linewidth=0.7, solid_capstyle="butt")
    axis.plot([22, 38.5], [24, 24], **wire)
    axis.plot([42.5, 63], [24, 24], **wire)
    axis.plot([31, 31, 63], [24, 18, 18], **wire)
    axis.plot([22, 63], [12, 12], **wire)
    axis.plot(31, 24, "o", color=INK, markersize=2.2)
    for y, text in ((24, "CH1, 50 Ω"), (18, "CH2"), (12, "CH3")):
        axis.text(63.8, y, text, ha="left", va="center", fontsize=5.5)
    axis.text(22.6, 24.5, "Out", ha="left", va="bottom", fontsize=5.5)
    axis.text(22.6, 12.5, "Sync", ha="left", va="bottom", fontsize=5.5)
    axis.add_patch(Rectangle((38.5, 19), 0.9, 10, facecolor=INK, linewidth=0))
    axis.add_patch(Rectangle((39.4, 19), 2.2, 10, facecolor=BO, alpha=0.35, linewidth=0))
    axis.add_patch(Rectangle((41.6, 19), 0.9, 10, facecolor=INK, linewidth=0))
    axis.text(40.5, 30, f"BTO capacitor\n{side_um:g} × {side_um:g} µm$^2$", ha="center", va="bottom", fontsize=5.5)
    axis.text(52.5, 23.2, "$I = V_{\\mathrm{CH1}}\\,/\\,50\\,\\Omega$", ha="center", va="top", fontsize=5.5)
    axis.text(47, 17.2, "$V = V_{\\mathrm{CH2}} - 50\\,\\Omega \\cdot I$", ha="center", va="top", fontsize=5.5)
    axis.text(42.5, 11.2, "trigger, $t = 0$", ha="center", va="top", fontsize=5.5)
    _arrow(axis, (19, 44), (11.5, 30), connection="arc3,rad=0.3")
    axis.text(8.5, 40.5, f"{config['bo']['rise_points']} rise\ncoefficients $c_k$", ha="right", va="center",
              fontsize=5.5)
    _arrow(axis, (78, 35), (69, 44), connection="arc3,rad=0.3")
    axis.text(80, 41.5, "$V(t),\\,I(t)$\n→ $W$, $Q_U$", ha="left", va="center", fontsize=5.5)
    u_us = config["waveform"]["u_rise_time_s"] * 1e6
    axis.text(44, 1.5, f"PUND: reset → P → U; P rise shaped over $\\tau$, U rise linear ({u_us:g} µs)",
              ha="center", va="bottom", fontsize=5.5, color=MUTED)


def panel_period(ax_v, ax_i, linear, optimum, timing, waveform, area_m2):
    p0, tau = timing.p_rise_start_s * 1e6, timing.rise_time_s * 1e6
    u0, tu = timing.u_rise_start_s * 1e6, timing.u_rise_time_s * 1e6
    for axis in (ax_v, ax_i):
        axis.axvspan(p0, p0 + tau, color=BEST, alpha=0.15, linewidth=0)
        axis.axvspan(u0, u0 + tu, color=MUTED, alpha=0.18, linewidth=0)
    tops = []
    for data, colour, style, width, label in ((optimum, BEST, "-", 1.0, "Optimized rise"),
                                              (linear, INK, "--", 0.7, "Linear rise")):
        t = data["time_s"].to_numpy() * 1e6
        ax_v.plot(t, data["voltage_v"], color=colour, linestyle=style, linewidth=width, label=label)
        current = data["current_a"].to_numpy() / area_m2
        ax_i.plot(t, current, color=colour, linestyle=style, linewidth=width * 0.75)
        tops.append(np.abs(current[t > p0 - 0.02]).max())
    handles, labels = ax_v.get_legend_handles_labels()
    ax_v.legend(handles[::-1], labels[::-1], loc="upper left", borderaxespad=0.2)
    amp = waveform.amplitude_v
    ax_v.text((timing.reset_start_s + 0.5 * timing.reset_window_s) * 1e6, -amp + 0.15, "Reset", ha="center",
              va="bottom")
    for x, name in ((p0 + 0.5 * tau, "P"), (u0 + tu + waveform.pulse_width_s * 0.5e6, "U")):
        ax_v.text(x, amp + 0.07, name, ha="center", va="bottom", fontweight="bold")
    ax_i.text(p0 + tau / 2, 1.0, "$\\tau$ ($W$)", transform=ax_i.get_xaxis_transform(), ha="center",
              va="bottom", color=BEST)
    ax_i.text(u0 + tu / 2, 1.0, f"{tu:g} µs ($Q_U$)", transform=ax_i.get_xaxis_transform(), ha="center",
              va="bottom", color=INK)
    ax_v.set_ylim(-amp - 0.3, amp + 0.5)
    ax_v.set_ylabel("$V$ (V)")
    ax_v.tick_params(labelbottom=False)
    top = 1.15 * max(tops)
    ax_i.set_ylim(-top, top)
    ax_i.set(xlabel="Time (µs)", ylabel="$I/A$ (A m$^{-2}$)")
    ax_i.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
    end = linear["time_s"].iloc[-1] * 1e6
    ax_v.set_xlim(0, end)
    ax_i.set_xlim(0, end)


def panel_quantities(ax_w, ax_q, linear, optimum, timing, area_m2, tolerance):
    """P rise: power V I_P (its area is W). U rise: running U charge, with the limit."""
    out = {}
    for data, colour, style, name in ((linear, INK, "--", "Linear"), (optimum, BEST, "-", "Optimized")):
        t, v, i = data["time_s"].to_numpy(), data["voltage_v"].to_numpy(), data["current_a"].to_numpy()
        s = np.linspace(0, timing.rise_time_s, 1500)
        power = np.interp(timing.p_rise_start_s + s, t, v * i)
        _, work = window_cumulative(t, v * i, timing.p_rise_start_s, timing.rise_time_s, timing)
        tu, charge = window_cumulative(t, i, timing.u_rise_start_s, timing.u_rise_time_s, timing)
        q = charge / area_m2 * 1e2  # µC cm^-2
        if name == "Optimized":
            ax_w.fill_between(s * 1e9, power * 1e3, color=BEST, alpha=0.25, linewidth=0)
        ax_w.plot(s * 1e9, power * 1e3, color=colour, linestyle=style, linewidth=0.9,
                  label=f"{name}: $W$ = {work[-1] * 1e12:.1f} pJ")
        ax_q.plot(tu * 1e9, q, color=colour, linestyle=style, linewidth=0.9,
                  label=f"{name}: $Q_U$ = {q[-1]:.2f} µC cm$^{{-2}}$")
        out[name] = (work[-1], q[-1])
    ax_w.set(xlabel="Time in P rise (ns)", ylabel="Power $V I_P$ (mW)", xlim=(0, timing.rise_time_s * 1e9))
    lo, hi = ax_w.get_ylim()
    ax_w.set_ylim(lo, lo + 1.55 * (hi - lo))
    ax_w.legend(loc="upper left", borderaxespad=0.2)
    ax_w.text(0.98, 0.8, "Over the P rise $\\tau$:\n$W = \\int V\\, I_P\\, dt$", transform=ax_w.transAxes,
              ha="right", va="top", fontsize=6, linespacing=1.5)
    lin_q = out["Linear"][1]
    end = timing.u_rise_time_s * 1e9
    ax_q.axhspan(lin_q * (1 + tolerance), lin_q * 1.2, xmin=0.9, xmax=1.0, color=RANDOM, alpha=0.12, lw=0)
    ax_q.plot([0.9 * end, end], [lin_q * (1 + tolerance)] * 2, color=RANDOM, lw=0.8)
    ax_q.text(0.88 * end, lin_q * (1 + tolerance) + 0.35, f"limit (+{tolerance * 100:g} %)", ha="right",
              va="bottom", fontsize=5.5, color=RANDOM)
    ax_q.set(xlabel="Time in U rise (ns)", ylabel="$\\int I_U\\, dt\\,/A$ (µC cm$^{-2}$)", xlim=(0, end))
    ax_q.set_ylim(min(0, ax_q.get_ylim()[0]), lin_q * 1.62)
    ax_q.legend(loc="upper left", borderaxespad=0.2)
    ax_q.text(0.98, 0.03, "Over the U rise:\n$Q_U = \\int I_U\\, dt\\,/A$\nfeasible: "
              f"$Q_U \\leq {1 + tolerance:g}\\,Q_{{U,\\mathrm{{lin}}}}$", transform=ax_q.transAxes, ha="right",
              va="bottom", fontsize=6, linespacing=1.5)
    return out


def panel_bernstein(axes, protocols, rise_time_s, v_lo, v_hi):
    """Each protocol's rise: its weighted Bernstein terms c_k b_k(s) (thin, one colour per k),
    their sum V(s) (thick), and the coefficients c_k at s = k/n (the control polygon)."""
    degree = protocols[0][1].size - 1
    s = np.linspace(0.0, 1.0, 400)
    t_ns = s * rise_time_s * 1e9
    knots = np.linspace(0.0, rise_time_s * 1e9, degree + 1)
    colours = plt.cm.Blues(np.linspace(0.3, 0.95, degree + 1))
    for axis, (name, controls, colour, style) in zip(axes, protocols):
        for k, c in enumerate(controls):
            axis.plot(t_ns, c * math.comb(degree, k) * s ** k * (1 - s) ** (degree - k), color=colours[k],
                      linewidth=0.6)
        axis.axhline(0, color=MUTED, linewidth=0.4)
        axis.plot(t_ns, rise_voltage(controls, s, "bernstein"), color=colour, linestyle=style, linewidth=1.4)
        axis.plot(knots, controls, color=INK, linestyle=":", linewidth=0.5, zorder=4)
        axis.scatter(knots, controls, s=12, c=colours, edgecolors=INK, linewidths=0.5, zorder=5, clip_on=False)
        for k, (x, c) in enumerate(zip(knots, controls)):
            if k in (0, degree) or k % 2 == 0:
                axis.text(x, c + 0.12, f"$c_{{{k}}}$", ha="center", va="bottom", fontsize=5.2)
        axis.text(0.03, 0.97, name, transform=axis.transAxes, ha="left", va="top", fontweight="bold")
        axis.set(xlabel="Time in rise (ns)", xlim=(0, t_ns[-1]), ylim=(v_lo - 0.2, v_hi + 0.45))
        axis.set_xticks([0, round(t_ns[-1] / 2), round(t_ns[-1])])
    axes[0].set_ylabel("$V$ (V)")
    axes[1].tick_params(labelleft=False)
    axes[0].text(0.97, 0.04, f"$V(s) = \\Sigma_{{k=0}}^{{{degree}}}\\, c_k\\,b_{{k,{degree}}}(s)$\n"
                 f"$b_{{k,{degree}}}(s) = \\binom{{{degree}}}{{k}}\\,s^k (1-s)^{{{degree}-k}}$\n"
                 f"$s = t/\\tau$, $c_k \\in [{v_lo:g}, {v_hi:g}]$ V",
                 transform=axes[0].transAxes, ha="right", va="bottom", fontsize=5.5, linespacing=1.6)


def panel_sequence(ax_run, ax_bar, history, tolerance):
    phase = history["phase"].to_numpy()
    position = np.arange(len(history))
    first_bo = int(np.flatnonzero(phase == "BO optimization")[0])
    first_confirm = int(np.flatnonzero(np.isin(phase, ("confirmation", "confirmation reference")))[0])
    end = len(history)
    work = history["Work_NORM"].to_numpy()
    ok = (history["U_charge_NORM"] <= 1 + tolerance).to_numpy()
    linear, random = np.isin(phase, LINEAR), phase == "random initial"
    bo, confirmation = phase == "BO optimization", phase == "confirmation"
    lim = f"{1 + tolerance:g}"
    groups = [(linear, dict(marker="s", s=9, color=INK), "Linear"),
              (random, dict(marker="o", s=9, color=RANDOM), "Random"),
              (bo & ~ok, dict(marker="o", s=8, facecolors="white", edgecolors=BO, linewidths=0.6, alpha=0.55,
                              zorder=2), f"BO, $Q_U > {lim}\\,Q_{{U,\\mathrm{{lin}}}}$"),
              (bo & ok, dict(marker="o", s=9, color=BO), f"BO, $Q_U \\leq {lim}\\,Q_{{U,\\mathrm{{lin}}}}$"),
              (confirmation, dict(marker="D", s=9, color=BEST), "Confirmation")]
    for mask, kwargs, label in groups:
        ax_run.scatter(position[mask], np.clip(work[mask], 0.012, 8), label=label,
                       **{"linewidths": 0, "zorder": 3, **kwargs})
    ax_run.axhline(1.0, color=INK, linewidth=0.5, linestyle=":")
    ticks = (0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5)
    ax_run.set_yscale("log")
    ax_run.set_ylim(0.011, 9)
    ax_run.set_yticks(ticks)
    ax_run.set_yticklabels([f"{t:g}" for t in ticks])
    ax_run.yaxis.set_minor_formatter(NullFormatter())
    ax_run.set_ylabel("$W\\,/\\,W_{\\mathrm{lin}}$")
    ax_run.tick_params(labelbottom=False)
    handles, labels = ax_run.get_legend_handles_labels()
    order = [0, 1, 3, 2, 4]
    ax_run.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower right", ncol=3,
                  columnspacing=1.2, handletextpad=0.2, borderaxespad=0.2)
    for mask, colour in ((linear, INK), (random, RANDOM), (bo, BO), (confirmation, BEST)):
        ax_bar.bar(position[mask], 1, width=1.0, color=colour, linewidth=0)
    for boundary in (first_bo, first_confirm):
        for axis in (ax_run, ax_bar):
            axis.axvline(boundary - 0.5, color=MUTED, linewidth=0.5, zorder=0)
    n = {p: int((phase == p).sum()) for p in ("random initial", "linear rise", "BO optimization",
                                               "linear reference", "confirmation", "confirmation reference")}
    top = ax_run.get_xaxis_transform()
    for start, stop, text in (
            (0, first_bo, f"Initial\n{n['linear rise']} linear + {n['random initial']} random"),
            (first_bo, first_confirm,
             f"Bayesian optimization\n{n['BO optimization']} steps + {n['linear reference']} linear references "
             "(moving reference)"),
            (first_confirm, end, f"Confirmation\n{n['confirmation']} + {n['confirmation reference']} linear")):
        x, ha = (start, "left") if start == 0 else (stop, "right") if stop == end else ((start + stop) / 2, "center")
        ax_run.text(x, 1.07, text, transform=top, ha=ha, va="bottom", fontsize=6, linespacing=1.2)
        ax_run.plot([start + 0.5, stop - 0.5], [1.03, 1.03], transform=top, color=INK, linewidth=0.5,
                    clip_on=False)
    ax_run.set_xlim(-0.5, end - 0.5)
    ax_bar.set_ylim(0, 1)
    ax_bar.set_yticks([])
    ax_bar.spines["left"].set_visible(False)
    ax_bar.set_xlabel("Measurement number")


def plot_measurement_scheme(run_dir: Path, output_dir: Path) -> list[Path]:
    config_file = next(run_dir.glob("run_config_*.json"))
    stamp = config_file.stem.removeprefix("run_config_")
    config = json.loads(config_file.read_text())
    history = pd.read_csv(run_dir / f"bo_history_{stamp}.csv")
    summary = pd.read_csv(run_dir / f"confirm_summary_{stamp}.csv").sort_values("rank")
    waveform = PUNDWaveformConfig.from_saved(config["waveform"])
    timing = pund_timing(waveform)
    area = config["device"]["electrode_area_m2"]
    tolerance = config["bo"]["charge_relative_tolerance"]
    best = summary.iloc[0]["candidate"]
    optimum_rows = history[(history["phase"] == "confirmation") & (history["candidate"] == best)]
    linear_rows = history[history["phase"] == "confirmation reference"]
    linear, optimum = _mean_trace(run_dir, linear_rows), _mean_trace(run_dir, optimum_rows)
    with plt.rc_context(STYLE):
        figure = plt.figure(figsize=(180 * MM, 175 * MM))
        grid = figure.add_gridspec(3, 6, height_ratios=[1.15, 1.0, 1.05], hspace=0.45, wspace=1.1,
                                   left=0.06, right=0.985, top=0.96, bottom=0.05)
        top_right = grid[0, 3:].subgridspec(2, 1, hspace=0.22)
        middle_left = grid[1, :3].subgridspec(1, 2, wspace=0.42)
        bernstein = grid[1, 3:].subgridspec(1, 2, wspace=0.16)
        bottom = grid[2, :].subgridspec(3, 1, hspace=0.06, height_ratios=[0.2, 1, 0.16])
        axes = {"a": figure.add_subplot(grid[0, :3]), "b": figure.add_subplot(top_right[0]),
                "c": figure.add_subplot(middle_left[0]), "d": figure.add_subplot(bernstein[0]),
                "e": figure.add_subplot(bottom[1])}
        ax_current = figure.add_subplot(top_right[1], sharex=axes["b"])
        ax_charge = figure.add_subplot(middle_left[1])
        ax_bar = figure.add_subplot(bottom[2], sharex=axes["e"])
        panel_setup(axes["a"], config, tolerance)
        panel_period(axes["b"], ax_current, linear, optimum, timing, waveform, area)
        values = panel_quantities(axes["c"], ax_charge, linear, optimum, timing, area, tolerance)
        linear_controls = _controls(history[history["phase"] == "linear rise"].iloc[0])
        best_controls = _controls(history[history["candidate"] == best].iloc[0])
        ax_arbitrary = figure.add_subplot(bernstein[1], sharey=axes["d"])
        panel_bernstein((axes["d"], ax_arbitrary), (("Linear rise", linear_controls, INK, "--"),
                                                    ("Optimized rise", best_controls, BEST, "-")),
                        waveform.rise_time_s, waveform.minimum_voltage_v, waveform.maximum_voltage_v)
        panel_sequence(axes["e"], ax_bar, history, tolerance)
        for letter, axis in axes.items():
            box = axis.get_position()
            x = 0.008 if letter in "ace" else box.x0 - 0.05
            figure.text(x, box.y1 + (0.045 if letter == "e" else 0.01), letter, fontsize=8, fontweight="bold",
                        va="bottom", ha="left")
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = [output_dir / f"Fig_measurement_scheme.{suffix}" for suffix in ("pdf", "svg", "png")]
        for path in paths:
            for attempt in range(5):
                try:
                    figure.savefig(path, dpi=600)
                    break
                except OSError:
                    if attempt == 4:
                        raise
                    time.sleep(1.0)
        plt.close(figure)
    print({k: (f"W {w * 1e12:.2f} pJ", f"Q_U {q:.3f} uC/cm2") for k, (w, q) in values.items()})
    return paths


if __name__ == "__main__":
    for p in plot_measurement_scheme(Path(sys.argv[1]), Path(sys.argv[2])):
        print(p)
