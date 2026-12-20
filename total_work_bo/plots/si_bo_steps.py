"""SI figure: how many BO steps the search needs, from a sweep over bo.rise_points at
one rise time with a long BO budget (each setting repeated; "pu" scheme). Only
finished runs (with a confirmation phase) are used.

  si_bo_steps_convergence.png/.pdf
    a  best feasible measured Work reduction vs BO step (thin: each run, thick:
       mean ± s.e.m.); right: the confirmed reduction of each run's winner
    b  the same mean curves vs measurement time (h), dots every 100 BO steps:
       later steps cost more, as the GP grows with every measurement
    c  shortfall from each run's own end-of-budget best, mean ± s.e.m.;
       ticks: the step at which each run came within 1 point of it
  si_bo_steps_convergence_runs.csv    one row per run (steps, hours, reductions)
  si_bo_steps_convergence_steps.csv   mean curves per number of rise points and BO step

python -m total_work_bo.plots.si_bo_steps <sweep folder>
"""

import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from ..slim_data import trace_times
from .si_convergence import best_so_far
from .style import BLUE, INK2, ORANGE, STYLE, WIDTH_IN, letter, save

NAME = "si_bo_steps_convergence"
COLORS = [BLUE, ORANGE, "#2f9e6e", "#8a5cc9"]  # one per number of rise points, in increasing order
WITHIN = 1.0  # percentage points
MARKS = (100, 200, 300, 400, 500, 600, 700)


def collect(folder: Path):
    runs, curves, hours = [], {}, {}
    for f in sorted(glob.glob(str(folder / "BO_*" / "bo_history_*.csv"))):
        h = pd.read_csv(f)
        if not (h.phase == "confirmation").any():
            continue
        run = Path(f).parent
        cfg = json.load(open(glob.glob(str(run / "run_config_*.json"))[0]))
        n = int(cfg["bo"]["rise_points"])
        rep = int(re.search(r"rep(\d+)", run.name).group(1))
        t = trace_times(run, h.trace_file)
        t = (t - t[0]) / 3600
        ib = np.flatnonzero(h.phase == "BO optimization")
        hrs = np.concatenate([[t[ib[0] - 1]], t[ib]])  # elapsed time after BO step 0..N
        c = best_so_far(h)
        final = c[-1]
        row = dict(rise_points=n, rep=rep, run_folder=run.name, bo_steps=len(c) - 1, final_pct=final,
                   step_within_1pt=int(np.argmax(c >= final - 1.0)),
                   step_within_0p5pt=int(np.argmax(c >= final - 0.5)),
                   step_last_improvement=int(np.argmax(c >= final)), run_hours=t[-1])
        for k in MARKS:
            if k < len(c):
                row[f"pct_at_{k}"], row[f"hours_at_{k}"] = c[k], hrs[k]
        runs.append(row)
        curves[run.name], hours[run.name] = c, hrs
    runs = pd.DataFrame(runs)
    table = folder / "sweep_all_runs.csv"  # confirmed reduction of each run's winner
    if table.exists():
        a = pd.read_csv(table)
        conf = (a[a.result == "confirmed"].sort_values(["meets_target", "work_reduction_pct"],
                                                       ascending=[False, False]).groupby("run_folder").head(1))
        runs = runs.merge(conf[["run_folder", "work_reduction_pct", "meets_target"]].rename(
            columns={"work_reduction_pct": "confirmed_pct"}), on="run_folder", how="left")
    return runs.sort_values(["rise_points", "rep"]).reset_index(drop=True), curves, hours


def draw(folder: Path):
    runs, curves, hours = collect(folder)
    counts = sorted(runs.rise_points.unique())
    color = dict(zip(counts, COLORS))
    nstep = min(len(c) for c in curves.values())
    k = np.arange(nstep)
    tau = json.load(open(glob.glob(str(folder / runs.run_folder[0] / "run_config_*.json"))[0]))["waveform"]["rise_time_s"]

    with plt.rc_context(STYLE):
        fig, (a, b, c) = plt.subplots(1, 3, figsize=(WIDTH_IN, 2.35),
                                      gridspec_kw=dict(left=0.07, right=0.985, top=0.93, bottom=0.17, wspace=0.42))
        rows = []
        for n in counts:
            sub = runs[runs.rise_points == n]
            mat = np.vstack([curves[f][:nstep] for f in sub.run_folder])
            hrs = np.vstack([hours[f][:nstep] for f in sub.run_folder]).mean(0)
            gap = mat[:, -1:] - mat
            mean, sem = mat.mean(0), mat.std(0, ddof=1) / np.sqrt(len(mat))
            gmean, gsem = gap.mean(0), gap.std(0, ddof=1) / np.sqrt(len(gap))
            col, lab = color[n], f"{n} rise points ({len(sub)} runs)"

            for row in mat:
                a.plot(k, row, color=col, lw=0.4, alpha=0.45, drawstyle="steps-post")
            a.fill_between(k, mean - sem, mean + sem, color=col, alpha=0.15, lw=0, step="post")
            a.plot(k, mean, color=col, lw=1.2, drawstyle="steps-post", label=lab)
            x = nstep + 25 + 12 * counts.index(n)
            a.errorbar(x, sub.confirmed_pct.mean(), yerr=sub.confirmed_pct.std(ddof=1) / np.sqrt(len(sub)),
                       marker="o", ms=3.5, color=col, capsize=1.5, elinewidth=0.8, lw=0)

            b.fill_between(hrs, mean - sem, mean + sem, color=col, alpha=0.15, lw=0, step="post")
            b.plot(hrs, mean, color=col, lw=1.2, drawstyle="steps-post")
            idx = [m for m in MARKS if m < nstep]
            b.plot(hrs[idx], mean[idx], "o", color=col, ms=2.8, mew=0)
            if n == counts[0]:
                for m in idx[1:]:
                    b.annotate(str(m), (hrs[m], mean[m]), xytext=(0, 4), textcoords="offset points",
                               ha="center", fontsize=5.4, color=INK2)

            c.fill_between(k, gmean - gsem, gmean + gsem, color=col, alpha=0.15, lw=0, step="post")
            c.plot(k, gmean, color=col, lw=1.2, drawstyle="steps-post")
            c.plot(sub.step_within_1pt, np.full(len(sub), 7.6 - 0.45 * counts.index(n)), "|", color=col,
                   ms=4.5, mew=1.0)
            rows += [dict(rise_points=n, bo_step=int(i), hours=hh, mean_pct=m, sem_pct=s, shortfall_pct=g,
                          shortfall_sem_pct=gs)
                     for i, hh, m, s, g, gs in zip(k, hrs, mean, sem, gmean, gsem)]

        a.set_xlim(0, nstep + 25 + 12 * len(counts))
        a.set_xticks([0, 100, 200, 300, 400, 500, 600, 700][: (nstep - 1) // 100 + 1])
        a.axvline(nstep - 1 + 10, color=INK2, lw=0.4)
        a.text(nstep + 25 + 6 * (len(counts) - 1), 75.4, "confirmed", rotation=90, ha="center", va="bottom",
               fontsize=5.4, color=INK2)
        a.set_ylim(75, 89.5)
        a.set_xlabel("BO step")
        a.set_ylabel("Best feasible work reduction (%)")
        a.legend(loc="lower right", bbox_to_anchor=(0.86, 0.0), frameon=False, handlelength=1.6,
                 borderaxespad=0.3, labelspacing=0.25)

        b.set_ylim(75, 89.5)
        b.set_xlim(0, None)
        b.set_xlabel("Measurement time (h)")
        b.set_ylabel("Mean best work reduction (%)")
        b.text(0.97, 0.05, "dots: every 100 BO steps", transform=b.transAxes, ha="right", fontsize=5.6,
               color=INK2)

        c.axhline(WITHIN, color=INK2, lw=0.6, ls="--")
        c.text(nstep - 10, WITHIN + 0.12, f"{WITHIN:g} point", ha="right", va="bottom", fontsize=5.6,
               color=INK2)
        c.set_xlim(0, nstep - 1)
        c.set_xticks(a.get_xticks())
        c.set_ylim(0, 8)
        c.set_xlabel("BO step")
        c.set_ylabel(f"Shortfall from step-{nstep - 1} best (points)")
        c.legend(handles=[Line2D([], [], color=INK2, marker="|", ms=4.5, mew=1.0, lw=0,
                                 label=f"step a run came within\n{WITHIN:g} point of its step-{nstep - 1} best")],
                 loc="upper right", bbox_to_anchor=(1.0, 0.79), frameon=False, borderaxespad=0.3, fontsize=5.6)

        for ax in (a, b, c):
            ax.grid(True, lw=0.3, color="#e3e3e3")
            ax.set_axisbelow(True)
        for ax, t in zip((a, b, c), "abc"):
            letter(ax, t, -0.2)
        save(fig, NAME, folder)
        plt.close(fig)

    runs.to_csv(folder / f"{NAME}_runs.csv", index=False)
    pd.DataFrame(rows).to_csv(folder / f"{NAME}_steps.csv", index=False)
    print(f"tau = {tau * 1e6:g} us")
    cols = ["rise_points", "rep", "final_pct", "confirmed_pct", "step_within_1pt", "step_within_0p5pt",
            "step_last_improvement", "pct_at_300", "pct_at_400", "pct_at_500", "hours_at_400", "hours_at_500",
            "run_hours"]
    print(runs[[c for c in cols if c in runs]].round(2).to_string(index=False))


if __name__ == "__main__":
    draw(Path(sys.argv[1]))
