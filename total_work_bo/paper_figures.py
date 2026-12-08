"""Paper-style figures (Nature layout, 183 mm wide) for one rise-time sweep
("pu" scheme, Work over P's rise).

    python -m total_work_bo.paper_figures <sweep folder>

Also run automatically after each run of a sweep (post_sweep.py).

Writes into the sweep folder:
  paper_fig1_summary.png/.pdf  (a) best optimal rise shape per tau; sharing the
                               tau axis: (b) Work, (c) Work reduction, (d) U charge
  paper_fig2_traces.png/.pdf   BO optimum (left) and linear rise (right), sharing
                               the t/tau axis: voltage, current, running Work, charge
  paper_fig1_data.csv, paper_fig2_traces_data.csv   the numbers plotted

Figure 1 uses sweep_all_runs.csv (made by the sweep summary): per run, the
confirmed Work = mean of 5 confirmation measurements of the run's top candidate
that meets the U-charge limit. A run where no confirmed candidate meets the
limit has no valid result and is left out of every panel (listed when the
script runs; still in paper_fig1_data.csv with meets_target = False).
Hollow markers: each run; filled: mean over runs, error bars: their sd.

Figure 2: at each tau, the run with the lowest confirmed Work; its 5
confirmation traces (BO) and its linear confirmation references. Work and
charge are integrated on every scope sample over P's rise (same code as the
experiment), averaged over the traces, then thinned for drawing only.
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, LogLocator, MaxNLocator, NullFormatter

from .analysis import window_cumulative
from .config import PUNDWaveformConfig
from .waveform import pund_timing, rise_voltage

PLOT_POINTS = 3000  # per trace in figure 2 (drawing only; integrals use every scope sample)
# Figure 2 draws I + I_SHIFT_UA on a log axis. Inside the rise the current never goes below
# about -1.5 uA (BO, long tau); only the first/last ~1 % of t/tau (edge transients of the
# 20 ns ramps) dip lower and are left undrawn. The grey line marks I = 0.
I_SHIFT_UA = 2.0
WIDTH_IN = 183 / 25.4  # Nature double-column width
INK, INK2 = "#191919", "#666666"
BLUE, ORANGE = "#257de0", "#f47230"
STYLE = ({  # applied only while make() draws (plt.rc_context)
    "font.family": "Arial", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "legend.fontsize": 6, "axes.linewidth": 0.5, "axes.labelpad": 2,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.4,
    "ytick.minor.size": 1.4, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "pdf.fonttype": 42})
POINT = dict(ls="none", ms=2.8, mfc="none", mew=0.5, alpha=0.7)  # one run
MEAN = dict(lw=0.9, mec="white", mew=0.4, capsize=1.3, elinewidth=0.6)  # mean over runs


def tau_colors(taus):
    """viridis, reversed: short tau light (stopped before the pale yellow end), long tau dark."""
    return dict(zip(taus, matplotlib.colormaps["viridis"](np.linspace(0.88, 0, len(taus)))))


def log_ticks(axis, lo, hi):
    majors = [10.0 ** k for k in range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1)]
    axis.set_major_locator(FixedLocator(majors))
    axis.set_major_formatter(FixedFormatter([f"{m:g}" for m in majors]))
    axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
    axis.set_minor_formatter(NullFormatter())


def letter(ax, text, x):
    ax.text(x, 1.0, text, transform=ax.transAxes, fontsize=8, fontweight="bold", va="top", ha="right")


def save(fig, name, folder):
    fig.align_ylabels()
    for ext, kw in ((".png", {"dpi": 300}), (".pdf", {})):
        fig.savefig(folder / f"{name}{ext}", **kw)
    print(folder / f"{name}.png")


def load_runs(folder):
    d = pd.read_csv(folder / "sweep_all_runs.csv")
    d["rep"] = d.sweep_tag.str.extract(r"rep(\d+)").astype(int)
    d["tau_us"] = d.rise_time_s * 1e6
    d["W_pJ"] = d.work_j * 1e12
    d["W_linear_pJ"] = d.linear_work_j * 1e12
    d["reduction_pct"] = 100 * (1 - d.work_j / d.linear_work_j)
    d["Q_U_C_m2"] = d.charge  # C/m^2
    d["Q_U_linear_C_m2"] = d.linear_charge
    return d.sort_values(["tau_us", "rep"])


def figure1(d, folder):
    for _, r in d[~d.meets_target].iterrows():
        print(f"Left out: tau = {r.tau_us:.3g} us rep {r.rep} -- no confirmed candidate meets the charge limit "
              f"(best {r.charge_NORM:.3f} x target)")
    cols = ["tau_us", "rep", "meets_target", "charge_NORM", "W_pJ", "W_linear_pJ", "reduction_pct",
            "Q_U_C_m2", "Q_U_linear_C_m2", "run_folder"]
    d[cols].to_csv(folder / "paper_fig1_data.csv", index=False)  # every run, incl. those left out
    d = d[d.meets_target]  # only runs with a valid result from here on
    M = d.groupby("tau_us").agg(W=("W_pJ", "mean"), Wsd=("W_pJ", "std"), red=("reduction_pct", "mean"),
                                redsd=("reduction_pct", "std"), U=("Q_U_C_m2", "mean"),
                                Usd=("Q_U_C_m2", "std"), Wl=("W_linear_pJ", "mean"),
                                Wlsd=("W_linear_pJ", "std"), Ul=("Q_U_linear_C_m2", "mean"),
                                Ulsd=("Q_U_linear_C_m2", "std"), n=("W_pJ", "size"))
    print(M.round(2).to_string())

    fig = plt.figure(figsize=(WIDTH_IN, 3.6))
    gs = fig.add_gridspec(3, 2, width_ratios=[1, 1.25], hspace=0, wspace=0.3,
                          left=0.07, right=0.985, bottom=0.1, top=0.98)
    a = fig.add_subplot(gs[:, 0])
    b = fig.add_subplot(gs[0, 1])
    c = fig.add_subplot(gs[1, 1], sharex=b)
    e = fig.add_subplot(gs[2, 1], sharex=b)
    taus = sorted(d.tau_us.unique())
    color = tau_colors(taus)

    # (a) best confirmed shape per tau
    s = np.linspace(0, 1, 400)
    amp = d.amplitude_v.iloc[0]
    a.plot(s, amp * s, color=INK2, lw=0.8, ls=(0, (3, 2)), label="Linear")
    lows = []
    for tau in taus:
        r = d[d.tau_us == tau].sort_values("W_pJ").iloc[0]
        v = rise_voltage(r[[f"V{i}" for i in range(int(r.rise_points))]].to_numpy(float), s, r.rise_basis)
        a.plot(s, v, color=color[tau], lw=1.0, label=f"{tau:.3g}")
        lows.append(v.min())
    a.set(xlabel=r"Normalized time $t/\tau$", ylabel=r"Applied voltage $V_{\mathrm{P}}$ (V)", xlim=(0, 1),
          ylim=(min(lows) - 0.12, amp + 0.08))
    a.legend(title=r"Rise time $\tau$ (µs)", title_fontsize=6, frameon=False, loc="lower right", ncol=3,
             handlelength=1.2, labelspacing=0.2, columnspacing=0.8, borderaxespad=0.3)
    letter(a, "a", -0.13)

    # (b) Work
    b.plot(d.tau_us, d.W_linear_pJ, marker="s", mec=ORANGE, **POINT)
    b.errorbar(M.index, M.Wl, yerr=M.Wlsd, color=ORANGE, marker="s", ms=3.4, label="Linear rise", **MEAN)
    b.plot(d.tau_us, d.W_pJ, marker="o", mec=BLUE, **POINT)
    b.errorbar(M.index, M.W, yerr=M.Wsd, color=BLUE, marker="o", ms=3.6, label="BO optimum", **MEAN)
    lo, hi = d.W_pJ.min() * 0.6, d.W_linear_pJ.max() * 1.8
    b.set(yscale="log", ylim=(lo, hi), ylabel=r"Work $W$ (pJ)")
    log_ticks(b.yaxis, lo, hi)
    b.legend(frameon=False, loc="upper left", ncol=2, handlelength=1.6, borderaxespad=0.3)

    # (c) Work reduction
    c.plot(d.tau_us, d.reduction_pct, marker="o", mec=BLUE, **POINT)
    c.errorbar(M.index, M.red, yerr=M.redsd, color=BLUE, marker="o", ms=3.6, **MEAN)
    c.set(ylim=(0, 100), ylabel=r"$1 - W_{\mathrm{BO}}/W_{\mathrm{lin}}$ (%)")
    c.yaxis.set_major_locator(FixedLocator([25, 50, 75]))

    # (d) U charge vs its target (the linear rise measured in the same run)
    e.plot(d.tau_us, d.Q_U_linear_C_m2, marker="s", mec=ORANGE, **POINT)
    e.errorbar(M.index, M.Ul, yerr=M.Ulsd, color=ORANGE, marker="s", ms=3.4, label="Linear rise (target)", **MEAN)
    e.plot(d.tau_us, d.Q_U_C_m2, marker="o", mec=BLUE, **POINT)
    e.errorbar(M.index, M.U, yerr=M.Usd, color=BLUE, marker="o", ms=3.6,
               label=r"BO optimum ($\leq 1.02\times$ target)", **MEAN)
    lo, hi = d[["Q_U_C_m2", "Q_U_linear_C_m2"]].min().min(), d[["Q_U_C_m2", "Q_U_linear_C_m2"]].max().max()
    e.set(ylim=(lo - 0.25 * (hi - lo), hi + 0.6 * (hi - lo)), ylabel=r"$\int I_{\mathrm{U}}\,\mathrm{d}t\,/A$ (C m$^{-2}$)",
          xlabel=r"Rise time $\tau$ (µs)")
    e.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5], prune="both"))
    e.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.3f"))
    e.legend(frameon=False, loc="upper right", ncol=2, handlelength=1.6, borderaxespad=0.3)

    xlo, xhi = d.tau_us.min() * 0.7, d.tau_us.max() * 1.5
    b.set_xscale("log")
    b.set_xlim(xlo, xhi)
    log_ticks(b.xaxis, xlo, xhi)
    for ax, text in ((b, "b"), (c, "c"), (e, "d")):
        letter(ax, text, -0.125)
    for ax in (b, c):
        ax.tick_params(labelbottom=False)
    save(fig, "paper_fig1_summary", folder)


def averaged_traces(folder, d):
    """Per tau and kind ("bo"/"linear"): V, I, W(t), Q(t) on PLOT_POINTS of t/tau."""
    grid = np.linspace(0, 1, PLOT_POINTS)
    out = []
    for tau, g in d[d.meets_target].groupby("tau_us"):
        r = g.sort_values("W_pJ").iloc[0]
        run = folder / r.run_folder
        cfg = json.loads((run / r.run_config).read_text())
        timing = pund_timing(PUNDWaveformConfig.from_saved(cfg["waveform"]))
        area = cfg["device"]["electrode_area_m2"]
        h = pd.read_csv(glob.glob(str(run / "bo_history_*.csv"))[0])
        sets = {"bo": h[(h.phase == "confirmation") & (h.candidate == r.candidate)],
                "linear": h[h.phase == "confirmation reference"]}
        for kind, rows in sets.items():
            acc = []
            for trace_file in rows.trace_file:
                tr = pd.read_csv(run / trace_file, usecols=["time_s", "current_a", "voltage_v"])
                t, i, v = tr.time_s.to_numpy(), tr.current_a.to_numpy(), tr.voltage_v.to_numpy()
                rel, W = window_cumulative(t, v * i, timing.p_rise_start_s, timing.rise_time_s, timing)
                _, Q = window_cumulative(t, i, timing.p_rise_start_s, timing.rise_time_s, timing)
                ts = timing.p_rise_start_s + rel
                acc.append(np.stack([np.interp(ts, t, v), np.interp(ts, t, i), W, Q / area]))
            m = np.mean(acc, axis=0)
            s = rel / timing.rise_time_s
            edges = np.searchsorted(s, np.linspace(0, 1, PLOT_POINTS + 1))
            binned = [np.array([row[a:max(b, a + 1)].mean() for a, b in zip(edges[:-1], edges[1:])]) for row in m[:2]]
            out.append(dict(tau_us=tau, kind=kind, n_traces=len(acc), s=grid, V=binned[0], I=binned[1],
                            W=np.interp(grid, s, m[2]), Q=np.interp(grid, s, m[3])))
            print(f"  tau {tau:8.3g} us {kind:6s} n={len(acc)}  W(tau) = {m[2][-1] * 1e12:7.2f} pJ "
                  f"(logged {rows.Work.mean() * 1e12:7.2f})")
    return out


def figure2(T, folder):
    pd.concat([pd.DataFrame({"tau_us": r["tau_us"], "kind": r["kind"], "n_traces": r["n_traces"], "t_over_tau": r["s"],
                             "V_v": r["V"], "I_uA": r["I"] * 1e6, "W_pJ": r["W"] * 1e12, "Q_C_m2": r["Q"]})
               for r in T]).to_csv(folder / "paper_fig2_traces_data.csv", index=False)
    taus = sorted({r["tau_us"] for r in T})
    color = tau_colors(taus)
    fig = plt.figure(figsize=(WIDTH_IN, 4.6))
    gs = fig.add_gridspec(4, 2, hspace=0, wspace=0.22, left=0.075, right=0.985, bottom=0.08, top=0.9)
    axes = np.empty((4, 2), dtype=object)
    for col in range(2):
        for row in range(4):
            share = {"sharex": axes[0, col]} if row else {}
            if col and row != 2:  # Work scales differ (BO vs linear); the other rows share y
                share["sharey"] = axes[row, 0]
            axes[row, col] = fig.add_subplot(gs[row, col], **share)
    k = PLOT_POINTS // 600  # current drawn as 600 bin means: smoother than the raw grid
    for r in T:
        col, c = (0 if r["kind"] == "bo" else 1), color[r["tau_us"]]
        ax = axes[:, col]
        ax[0].plot(r["s"], r["V"], color=c, lw=0.8)
        shifted = r["I"].reshape(-1, k).mean(axis=1) * 1e6 + I_SHIFT_UA
        ax[1].plot(r["s"].reshape(-1, k).mean(axis=1), np.where(shifted > 0, shifted, np.nan), color=c, lw=0.8)
        ax[2].plot(r["s"], r["W"] * 1e12, color=c, lw=0.8)
        ax[3].plot(r["s"], r["Q"], color=c, lw=0.8)

    imax = max(r["I"].max() for r in T) * 1e6 + I_SHIFT_UA
    qmax = max(r["Q"].max() for r in T)
    vmin, vmax = min(r["V"].min() for r in T), max(r["V"].max() for r in T)
    axes[0, 0].set_ylim(vmin - 0.15, vmax + 0.15)
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_ylim(0.25 * I_SHIFT_UA, 1.6 * imax)
    axes[3, 0].set_ylim(-0.08 * qmax, 1.08 * qmax)
    for col, kind in enumerate(("bo", "linear")):
        w = np.concatenate([r["W"] for r in T if r["kind"] == kind]) * 1e12
        span = w.max() - min(w.min(), 0)
        axes[2, col].set_ylim(min(w.min(), 0) - 0.08 * span, w.max() + 0.08 * span)
    labels = [r"$V_{\mathrm{P}}$ (V)", rf"$I_{{\mathrm{{P}}}}$ + {I_SHIFT_UA:g} µA (µA)", r"$W(t)$ (pJ)",
              r"$\int I_{\mathrm{P}}\,\mathrm{d}t\,/A$ (C m$^{-2}$)"]
    for col, title in enumerate(("BO optimum", "Linear rise")):
        axes[0, col].set_title(title, fontsize=7, fontweight="bold", pad=3)
        for row in range(4):
            ax = axes[row, col]
            ax.set_ylabel(labels[row]) if (col == 0 or row == 2) else ax.tick_params(labelleft=False)
            if row == 1:
                log_ticks(ax.yaxis, *axes[1, 0].get_ylim())
                ax.axhline(I_SHIFT_UA, color=INK2, lw=0.4, zorder=0)  # I = 0
            else:
                ax.yaxis.set_major_locator(MaxNLocator(4, prune="both"))
            if row == 0:
                ax.axhline(0, color=INK2, lw=0.4, zorder=0)
            if row < 3:
                ax.tick_params(labelbottom=False)
            # left of the tick labels where there are any, else just left of the axis
            letter(ax, "abcdefgh"[col * 4 + row], -0.12 if (col == 0 or row == 2) else -0.02)
        axes[0, col].set_xlim(0, 1)
        axes[3, col].set_xlabel(r"Normalized time $t/\tau$")
    handles = [Line2D([], [], color=color[t], lw=1.2, label=f"{t:.3g}") for t in taus]
    fig.legend(handles=handles, title=r"Rise time $\tau$ (µs)", title_fontsize=6, frameon=False, loc="upper center",
               ncol=len(taus), handlelength=1.6, columnspacing=1.2, bbox_to_anchor=(0.53, 1.0))
    save(fig, "paper_fig2_traces", folder)


def make(folder):
    """Draws in this module's paper style only (matplotlib's global style is left as it was)."""
    with plt.rc_context(STYLE):
        return _make(folder)


def _make(folder):
    """Both figures for one rise-time sweep ("pu" scheme; needs sweep_all_runs.csv)."""
    folder = Path(folder)
    runs = load_runs(folder)
    fixed = ["scheme", "rise_basis", "rise_points", "amplitude_v"]
    if (runs.scheme != "pu").any() or (runs[fixed].nunique() > 1).any():
        print("paper figures: skipped -- need a 'pu' sweep over rise time only")
        return
    if not runs.meets_target.any():
        print("paper figures: skipped -- no run has met the charge limit yet")
        return
    figure1(runs, folder)
    print("Reading confirmation traces ...")
    figure2(averaged_traces(folder, runs), folder)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Paper-style figures for one rise-time sweep.")
    parser.add_argument("sweep_folder", type=Path)
    make(parser.parse_args().sweep_folder)
