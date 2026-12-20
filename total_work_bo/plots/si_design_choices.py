"""SI figure: why the search uses a Bernstein rise with 8 points and ~700 BO steps ("pu" scheme,
one rise time). Four panels, one per conclusion; every point at its true x.

  a  confirmed work reduction vs number of rise points, both bases (mean +/- s.e.m. of runs)
  b  confirmed U charge ratio vs number of rise points, with the +2 % limit
  c  confirmed work reduction vs BO time per run, every setting (labels: number of rise points)
  d  best work reduction found vs BO step, long Bernstein 8-point runs (mean of runs; only shapes
     the all-data GP puts within the U-charge limit, see si_bo_budget.py)

  si_design_choices.png/.pdf, si_design_choices_settings.csv (one row per basis and number of points)

python -m total_work_bo.plots.si_design_choices <basis x rise-points sweep> <long-run sweep> [<output folder>]
(output folder: DATA_ROOT/<today>)
"""

import glob
import os
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from ..config import DATA_ROOT
from ..slim_data import trace_times
from .si_bo_budget import analyse as budget_analyse
from .si_convergence import BASES, LIMIT, collect
from .style import BLUE, INK, INK2, STYLE, WIDTH_IN, letter, save

NAME = "si_design_choices"
CHOSEN_N = 8
CHOSEN_STEPS = 700
GRID = dict(lw=0.3, color="#e3e3e3")
NOTE = dict(fontsize=5.8, color=INK2)


def bo_hours(folder: Path, run_folder: str) -> float:
    run = folder / run_folder
    h = pd.read_csv(glob.glob(str(run / "bo_history_*.csv"))[0])
    bo = h[h.phase == "BO optimization"].trace_file
    t = trace_times(run, [bo.iloc[0], bo.iloc[-1]])
    return (t[1] - t[0]) / 3600


def settings_table(folder, runs):
    runs = runs.assign(bo_hours=[bo_hours(folder, f) for f in runs.run_folder])
    st = runs.groupby(["rise_basis", "rise_points"]).agg(
        pct=("work_reduction_pct", "mean"), pct_sd=("work_reduction_pct", "std"), n_runs=("work_reduction_pct", "size"),
        u=("charge_NORM", "mean"), u_sd=("charge_NORM", "std"), ok=("meets_target", "sum"),
        hours=("bo_hours", "mean"), hours_sd=("bo_hours", "std")).reset_index()
    root = np.sqrt(st.n_runs)
    st["pct_sem"], st["u_sem"], st["hours_sem"] = st.pct_sd / root, st.u_sd / root, st.hours_sd / root
    st["feasible"] = st.ok == st.n_runs
    return st


def means_vs_n(ax, st, col, ecol):
    for basis, (label, color, marker) in BASES.items():
        s = st[st.rise_basis == basis]
        ax.plot(s.rise_points, s[col], color=color, lw=0.9, zorder=2)
        for _, r in s.iterrows():
            ax.errorbar(r.rise_points, r[col], yerr=r[ecol], marker=marker, ms=4, color=color,
                        mfc=color if r.feasible else "white", mew=0.8, capsize=1.6, elinewidth=0.8, lw=0, zorder=3)


def draw(scan: Path, long: Path, out: Path):
    runs, _ = collect(scan)
    st = settings_table(scan, runs)
    counts = sorted(st.rise_points.unique())

    budget = long / "si_bo_budget_steps.csv"
    steps = pd.read_csv(budget) if budget.exists() else None
    if steps is None or "found_judge_W" not in steps:
        steps = budget_analyse(long)[0]
    m = steps.groupby("bo_step").agg(found=("found_judge_W", lambda w: 100 * (1 - w.mean())),
                                     hours=("hours", "mean"))
    k, kmax = m.index.to_numpy(), int(m.index.max())
    star = 100 * (1 - float(steps.w_star.iloc[0]))
    h_at = lambda s: float(np.interp(s, k, m.hours))

    with plt.rc_context(STYLE):
        fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(WIDTH_IN * 0.72, 4.2),
                                             gridspec_kw=dict(left=0.12, right=0.98, top=0.93, bottom=0.09,
                                                              wspace=0.36, hspace=0.55))

        # a: basis
        means_vs_n(a, st, "pct", "pct_sem")
        a.set_title("Bernstein beats piecewise linear", fontsize=7, pad=4)
        a.set_ylabel("Confirmed work reduction (%)")
        a.legend(handles=[Line2D([], [], color=col, marker=mk, ms=4, lw=0.9, label=lab)
                          for lab, col, mk in BASES.values()]
                 + [Line2D([], [], color=INK2, marker="o", ms=4, mfc="white", lw=0, label="fails Q$_U$ limit")],
                 loc="lower left", frameon=False, fontsize=5.8, handlelength=1.5, labelspacing=0.3)
        a.set_ylim(74, 90)

        # b: charge limit
        means_vs_n(b, st, "u", "u_sem")
        b.axhspan(LIMIT, 1.04, color="#ececec", zorder=0, lw=0)
        b.axhline(LIMIT, color=INK2, lw=0.6, ls="--", zorder=1)
        b.text(counts[-1] + 1.3, LIMIT + 0.0008, "Q$_U$ limit", ha="right", va="bottom", **NOTE)
        b.set_title("4 points break the Q$_U$ limit", fontsize=7, pad=4)
        b.set_ylabel(r"Confirmed $Q_U/Q_{U,\mathrm{lin}}$")
        b.set_ylim(1.0, 1.036)
        for ax in (a, b):
            ax.set_xticks(counts)
            ax.set_xlim(counts[0] - 1.5, counts[-1] + 1.5)
            ax.set_xlabel("Number of rise points")

        # c: performance vs cost
        for basis, (label, color, marker) in BASES.items():
            s = st[st.rise_basis == basis]
            c.plot(s.hours, s.pct, color=color, lw=0.6, alpha=0.6, zorder=2)
            for _, r in s.iterrows():
                c.errorbar(r.hours, r.pct, xerr=r.hours_sem, yerr=r.pct_sem, marker=marker, ms=4, color=color,
                           mfc=color if r.feasible else "white", mew=0.8, capsize=1.4, elinewidth=0.7, lw=0,
                           zorder=3)
                c.annotate(f"{int(r.rise_points)}", (r.hours, r.pct), xytext=(4, 2), textcoords="offset points",
                           fontsize=5.8, color=color)
        pick = st[(st.rise_basis == "bernstein") & (st.rise_points == CHOSEN_N)].iloc[0]
        c.plot(pick.hours, pick.pct, "o", ms=9, mfc="none", mec=INK, mew=0.7, zorder=4)
        c.set_title(f"{CHOSEN_N} points: best result per hour", fontsize=7, pad=4)
        c.set_xlabel(f"BO time per run, {int(runs.bo_steps.iloc[0]) if 'bo_steps' in runs else 400} steps (h)")
        c.set_ylabel("Confirmed work reduction (%)")
        c.set_ylim(74, 90)
        c.text(0.97, 0.04, "labels: number of rise points", transform=c.transAxes, ha="right", **NOTE)

        # d: BO budget
        d.plot(k, m.found, color=BLUE, lw=1.3, drawstyle="steps-post")
        d.axhline(star, color=INK2, lw=0.6, ls="--")
        d.axvline(CHOSEN_STEPS, color=INK, lw=0.6)
        d.text(CHOSEN_STEPS + 25, 8, f"{CHOSEN_STEPS} steps\n{h_at(CHOSEN_STEPS):.1f} h", fontsize=5.8, color=INK)
        d.text(kmax - 25, 8, f"{kmax} steps\n{h_at(kmax):.1f} h", ha="right", **NOTE)
        d.text(kmax - 25, star - 3, f"best {star:.1f} %", ha="right", va="top", **NOTE)
        d.set_title(f"~{CHOSEN_STEPS} BO steps suffice", fontsize=7, pad=4)
        d.set_xlim(0, kmax)
        d.set_ylim(0, 95)
        d.set_xlabel("BO step")
        d.set_ylabel("Best work reduction found (%)")

        for ax in (a, b, c, d):
            ax.grid(True, **GRID)
            ax.set_axisbelow(True)
        for ax, t in zip((a, b, c, d), "abcd"):
            letter(ax, t, -0.27)
        out.mkdir(parents=True, exist_ok=True)
        save(fig, NAME, out)
        plt.close(fig)

    st.to_csv(out / f"{NAME}_settings.csv", index=False)
    print(st[["rise_basis", "rise_points", "pct", "pct_sem", "u", "ok", "n_runs", "hours"]].round(3).to_string(index=False))
    print(m.loc[[s for s in (400, 500, CHOSEN_STEPS, 1000, kmax) if s in m.index]].round(3))


if __name__ == "__main__":
    args = [Path(x) for x in sys.argv[1:]]
    out = args[2] if len(args) > 2 else DATA_ROOT / date.today().strftime("%Y%m%d")
    draw(args[0], args[1], out)
