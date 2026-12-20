"""SI figure: choice of rise basis, number of rise points and BO budget, from a
sweep over bo.rise_points x waveform.rise_basis at one rise time (each setting
repeated; "pu" scheme).

  si_rise_points_convergence.png/.pdf
    a  confirmed Work reduction vs number of rise points (every run + mean ± s.e.m.)
    b  confirmed U charge / linear-rise U charge, with the feasibility limit
    c  best feasible measured Work reduction vs BO step (mean ± s.e.m. of runs),
       ticks: the BO step that proposed each run's confirmed winner
    d, e  each setting's best confirmed rise shape, Bernstein (d) and points (e)
  si_rise_points_convergence_runs.csv     one row per run
  si_rise_points_convergence_steps.csv    panel c, per setting and BO step

python -m total_work_bo.plots.si_convergence <sweep folder>
"""

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from ..waveform import rise_voltage
from .style import BLUE, INK, INK2, ORANGE, STYLE, WIDTH_IN, letter, save
from .sweep_summary import load_runs

NAME = "si_rise_points_convergence"
LIMIT = 1.02  # feasible: U charge <= (1 + 2 %) x linear rise
BASES = {"bernstein": ("Bernstein", BLUE, "o"), "points": ("Piecewise linear", ORANGE, "s")}
RAMPS = {"bernstein": ["#a9cdf5", "#6aa6ea", "#257de0", "#11458a"],  # light -> dark with n
         "points": ["#f9c2a2", "#f69a66", "#f47230", "#a8420f"]}
STEPS_SHOWN = (("bernstein", 8), ("bernstein", 12), ("bernstein", 16), ("points", 8))


def best_so_far(history: pd.DataFrame, limit: float = LIMIT) -> np.ndarray:
    """Best feasible measured Work reduction (%) after 0..N BO steps (random start included)."""
    start = history[history.phase == "random initial"]
    bo = history[history.phase == "BO optimization"]
    w = np.where(start.U_charge_NORM <= limit, start.Work_NORM, np.inf).min()
    out = [w]
    for wn, un in zip(bo.Work_NORM, bo.U_charge_NORM):
        if un <= limit:
            w = min(w, wn)
        out.append(w)
    return 100 * (1 - np.array(out))


def collect(folder: Path):
    runs = load_runs(folder)
    runs["rep"] = runs.sweep_tag.str.extract(r"rep(\d+)", expand=False).astype(int)
    curves, winner = {}, []
    for _, r in runs.iterrows():
        h = pd.read_csv(glob.glob(str(folder / r.run_folder / "bo_history_*.csv"))[0])
        curves[r.run_folder] = best_so_far(h)
        bo = h[h.phase == "BO optimization"].reset_index(drop=True)
        hit = bo.index[bo.evaluation == int(r.source_evaluation)]
        winner.append(int(hit[0]) + 1 if len(hit) else np.nan)
    runs["winner_bo_step"] = winner
    return runs, curves


def draw(folder: Path):
    runs, curves = collect(folder)
    counts = sorted(runs.rise_points.unique())
    stats = runs.groupby(["rise_basis", "rise_points"]).agg(
        mean=("work_reduction_pct", "mean"), sd=("work_reduction_pct", "std"), n=("work_reduction_pct", "size"),
        u=("charge_NORM", "mean"), u_sd=("charge_NORM", "std"), ok=("meets_target", "sum")).reset_index()
    stats["sem"], stats["u_sem"] = stats.sd / np.sqrt(stats.n), stats.u_sd / np.sqrt(stats.n)
    stats["feasible"] = stats.ok == stats.n
    tau = runs.rise_time_s.iloc[0]

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(WIDTH_IN, 4.5))
        gs = fig.add_gridspec(2, 6, left=0.07, right=0.985, top=0.965, bottom=0.09, hspace=0.42, wspace=1.6)
        a, b, c = fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[0, 4:6])
        d, e = fig.add_subplot(gs[1, 0:3]), fig.add_subplot(gs[1, 3:6], sharey=None)

        # a, b: every run (hollow) and mean ± s.e.m. (filled); infeasible settings in grey
        for ax, col, mcol, ecol in ((a, "work_reduction_pct", "mean", "sem"), (b, "charge_NORM", "u", "u_sem")):
            for basis, (label, color, marker) in BASES.items():
                sub, st = runs[runs.rise_basis == basis], stats[stats.rise_basis == basis]
                x = sub.rise_points
                ax.scatter(x, sub[col], s=9, marker=marker, facecolors="none",
                           edgecolors=[color if ok else INK2 for ok in sub.meets_target], linewidths=0.5,
                           alpha=0.75, zorder=2)
                ok = st[st.feasible]
                ax.plot(ok.rise_points, ok[mcol], color=color, lw=1.0, zorder=3)
                for _, s in st.iterrows():
                    ax.errorbar(s.rise_points, s[mcol], yerr=s[ecol], marker=marker, ms=4.2,
                                color=color if s.feasible else INK2, mfc=color if s.feasible else "white",
                                mew=0.8, capsize=1.8, elinewidth=0.8, lw=0, zorder=4)
            ax.set_xticks(counts)
            ax.set_xlim(counts[0] - 1.6, counts[-1] + 1.6)
            ax.set_xlabel("Number of rise points (basis functions)")
        a.set_ylabel("Confirmed work reduction (%)")
        b.set_ylabel(r"Confirmed $Q_U\,/\,Q_{U,\mathrm{lin}}$")
        b.axhspan(LIMIT, 1.06, color="#ececec", zorder=0, lw=0)
        b.axhline(LIMIT, color=INK2, lw=0.6, ls="--", zorder=1)
        b.text(counts[-1] + 1.4, LIMIT + 0.0007, "charge limit (+2 %)", ha="right", va="bottom", fontsize=6,
               color=INK2)
        b.set_ylim(0.998, max(1.04, runs.charge_NORM.max() + 0.003))
        for _, s in stats[~stats.feasible].iterrows():
            top = s.rise_basis == "bernstein"
            a.annotate(f"{int(s.ok)}/{int(s.n)} runs meet the charge limit" if top else f"{int(s.ok)}/{int(s.n)} runs meet it",
                       (s.rise_points + 0.35, s["mean"]),
                       xytext=(s.rise_points + 1.1, s["mean"] + (0.95 if top else -0.7)),
                       fontsize=5.6, color=INK2, va="center",
                       arrowprops=dict(arrowstyle="-", lw=0.4, color=INK2, shrinkA=0, shrinkB=2))
        a.set_ylim(top=max(a.get_ylim()[1], runs.work_reduction_pct.max() + 1.6))
        handles = [Line2D([], [], color=col, marker=m, ms=4, lw=1, label=lab) for lab, col, m in BASES.values()]
        handles += [Line2D([], [], color=INK2, marker="o", ms=4, mfc="white", lw=0,
                           label="not every run meets the limit"),
                    Line2D([], [], color=INK2, marker="o", ms=3, mfc="none", lw=0, mew=0.5, alpha=0.75,
                           label="single run")]
        a.legend(handles=handles, loc="lower left", frameon=False, handlelength=1.6, borderaxespad=0.3)

        # c: best feasible measured reduction vs BO step
        steps_rows = []
        for basis, n in STEPS_SHOWN:
            sub = runs[(runs.rise_basis == basis) & (runs.rise_points == n)]
            mat = np.vstack([curves[f] for f in sub.run_folder])
            mean, sem = mat.mean(0), mat.std(0, ddof=1) / np.sqrt(len(mat))
            k = np.arange(mat.shape[1])
            color = RAMPS[basis][counts.index(n)] if basis == "bernstein" else ORANGE
            ls = "-" if basis == "bernstein" else (0, (3, 1.5))
            c.fill_between(k, mean - sem, mean + sem, color=color, alpha=0.13, lw=0)
            c.plot(k, mean, color=color, lw=1.1, ls=ls, label=f"{BASES[basis][0]}, n = {n}")
            ws = sub.winner_bo_step.dropna()
            c.plot(ws, np.full(len(ws), 70.7 + 0.85 * STEPS_SHOWN.index((basis, n))), "|", color=color, ms=4,
                   mew=0.9)
            steps_rows += [dict(rise_basis=basis, rise_points=n, bo_step=int(i), mean_pct=m, sem_pct=s)
                           for i, m, s in zip(k, mean, sem)]
        c.set_xlim(0, 410)
        c.set_xticks([0, 100, 200, 300, 400])
        c.set_ylim(70, 88)
        c.set_xlabel("BO step")
        c.set_ylabel("Best feasible measured reduction (%)")
        lines, _ = c.get_legend_handles_labels()
        lines.append(Line2D([], [], color=INK2, marker="|", ms=4, mew=0.9, lw=0,
                            label="BO step that found a run's\nconfirmed winner"))
        c.legend(handles=lines, loc="lower right", bbox_to_anchor=(1.0, 0.18), frameon=False, handlelength=1.8,
                 borderaxespad=0.3, labelspacing=0.25, fontsize=5.6)

        # d, e: each setting's best confirmed shape vs t/tau
        s_grid = np.linspace(0, 1, 400)
        best = (runs.sort_values(["meets_target", "work_reduction_pct"], ascending=[False, False])
                .groupby(["rise_basis", "rise_points"]).head(1))
        for ax, basis in ((d, "bernstein"), (e, "points")):
            ax.plot(s_grid, s_grid * 2.0, color=INK2, lw=0.8, ls="--")
            for _, r in best[best.rise_basis == basis].sort_values("rise_points").iterrows():
                n = int(r.rise_points)
                controls = r[[f"V{i}" for i in range(n)]].to_numpy(float)
                v = rise_voltage(controls, s_grid, basis)
                color = RAMPS[basis][counts.index(n)]
                lab = f"n = {n}: {r.work_reduction_pct:.1f} %" + ("" if r.meets_target else " (fails limit)")
                ax.plot(s_grid, v, color=color, lw=1.1, ls="-" if r.meets_target else (0, (1, 1)), label=lab)
                if basis == "points":
                    ax.plot(np.linspace(0, 1, n), controls, "o", color=color, ms=2.2, mew=0)
            ax.set_xlim(0, 1)
            ax.set_xlabel(r"Normalized time in P rise $t/\tau$")
            ax.set_title(f"{BASES[basis][0]} basis, best run per n", fontsize=7, pad=3)
            ax.legend(loc="upper left", frameon=False, handlelength=1.8, borderaxespad=0.3, labelspacing=0.25)
            ax.text(0.98, 0.04, "dashed: linear rise", transform=ax.transAxes, ha="right", fontsize=5.8,
                    color=INK2)
        lo = min(d.get_ylim()[0], e.get_ylim()[0])
        hi = max(d.get_ylim()[1], e.get_ylim()[1]) + 0.9
        for ax in (d, e):
            ax.set_ylim(lo, hi)
        d.set_ylabel("Applied voltage (V)")

        for ax in (a, b, c, d, e):
            ax.grid(True, lw=0.3, color="#e3e3e3")
            ax.set_axisbelow(True)
        for ax, t in zip((a, b, c), "abc"):
            letter(ax, t, -0.24)
        letter(d, "d", -0.105)
        letter(e, "e", -0.06)
        save(fig, NAME, folder)
        plt.close(fig)

    cols = ["rise_basis", "rise_points", "rep", "work_reduction_pct", "work_reduction_sem_pct", "charge_NORM",
            "meets_target", "winner_bo_step", "work_j", "linear_work_j", "charge", "linear_charge", "run_folder"]
    runs.sort_values(["rise_basis", "rise_points", "rep"])[cols].to_csv(folder / f"{NAME}_runs.csv", index=False)
    pd.DataFrame(steps_rows).to_csv(folder / f"{NAME}_steps.csv", index=False)
    print(f"tau = {tau * 1e6:g} us")
    print(stats.round(4).to_string(index=False))


if __name__ == "__main__":
    draw(Path(sys.argv[1]))
