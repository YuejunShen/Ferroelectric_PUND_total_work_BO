"""SI figure: how many BO steps are worth their measurement time, from long runs at one setting
("pu" scheme, one basis, one number of rise points, one rise time). Only finished runs (with a
confirmation phase) are used.

The measured best-so-far overstates late progress: with many steps, BO finds shapes that pass the
U-charge limit by measurement noise alone, and their confirmation fails. So each step is judged here
by what you would recommend if you stopped there:

  recommendation at step k   a GP fitted to the run's own data up to step k (hyperparameters of
                             the judge, kept fixed) picks, among the shapes measured so far, the
                             lowest predicted W/W_lin with predicted U ratio <= 1.02
  judge                      a GP fitted to every search measurement of every run (confirmations
                             left out, as in the step-k GPs); its prediction at the
                             recommendation is the score
  W*                         the judge's lowest W/W_lin among measured shapes it predicts feasible

  si_bo_budget.png/.pdf   only shapes the judge puts within the U-charge limit are drawn
    a  best judged work reduction among the shapes a run has measured by step k (thin: each run,
       thick: mean); dashed: the best of all runs (W*)
    b  measurement time vs BO step; the BO's own GP is refitted at every step, so later steps cost more
    c  panel a vs measurement time, dots at BO steps
    d  best judged work reduction among all measured shapes at U ratio <= x, up to the limit
  si_bo_budget_steps.csv   one row per run and checkpoint
  si_bo_budget/judge.pkl   the judge fits (cached)
  si_bo_budget/front.csv   the W-U front

python -m total_work_bo.plots.si_bo_budget <sweep folder> [--every 25] [--refit]
"""

import argparse
import glob
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..slim_data import trace_times
from .protocol_entropy import FastGP, basis_matrix, fit_gp, load
from .style import BLUE, INK2, ORANGE, STYLE, WIDTH_IN, letter, save

NAME = "si_bo_budget"
LIMIT = 1.02
W_SHIFT = 0.1  # GPs are fitted to log(W/W_lin + W_SHIFT) and log U ratio, as everywhere else
HYPER_N = 1500  # judge hyperparameters are fitted on this many random shapes, then kept fixed for all
TOL = (1.0, 0.5)  # shortfall thresholds reported (percentage points of work reduction)
MARKS = (100, 200, 300, 500, 750, 1000, 1500)
GREY = "#9a9a9a"
CONFIRM = ("confirmation", "confirmation reference")


def judge(folder: Path, data: pd.DataFrame, B, refit=False):
    out = folder / NAME
    out.mkdir(exist_ok=True)
    cache = out / "judge.pkl"
    key = (tuple(sorted(data.run.unique())), len(data))
    if cache.exists() and not refit:
        old = pickle.loads(cache.read_bytes())
        if old["key"] == key:
            return old["gw"], old["gu"]
    X = np.vstack(data.C) @ B.T
    yw, yu = np.log(data.W.to_numpy() + W_SHIFT), np.log(data.U.to_numpy())
    pick = np.random.default_rng(0).permutation(len(X))[:HYPER_N]
    print(f"judge: hyperparameters on {len(pick)} of {len(X)} shapes", flush=True)
    kw, ku = fit_gp(X[pick], yw[pick]).kernel_, fit_gp(X[pick], yu[pick]).kernel_
    print(f"  W kernel: {kw}\n  U kernel: {ku}", flush=True)
    gw, gu = fit_gp(X, yw, kw), fit_gp(X, yu, ku)
    cache.write_bytes(pickle.dumps(dict(key=key, gw=gw, gu=gu)))
    return gw, gu


def hours_of(run: Path, h: pd.DataFrame) -> np.ndarray:
    t = trace_times(run, h.trace_file)
    return (t - t[0]) / 3600


def run_curve(run: Path, B, jw, ju, every):
    h = pd.read_csv(glob.glob(str(run / "bo_history_*.csv"))[0]).sort_values("evaluation")
    hrs = hours_of(run, h)
    h = h.assign(hours=hrs)
    search = h[~h.phase.isin(CONFIRM)].reset_index(drop=True)
    n = B.shape[0]
    X = search[[f"V{k}" for k in range(n)]].to_numpy(float) @ B.T
    yw, yu = np.log(search.Work_NORM.to_numpy() + W_SHIFT), np.log(search.U_charge_NORM.to_numpy())
    ib = np.flatnonzero(search.phase == "BO optimization")
    end = np.concatenate([[ib[0] - 1], ib])  # last search row after BO step 0..N
    jW, jU = np.exp(jw.mean(X)) - W_SHIFT, np.exp(ju.mean(X))
    rows = []
    for k in sorted(set(range(0, len(ib) + 1, every)) | {len(ib)}):
        m = end[k] + 1
        gw = FastGP(fit_gp(X[:m], yw[:m], jw_kernel))
        gu = FastGP(fit_gp(X[:m], yu[:m], ju_kernel))
        pw, pu = np.exp(gw.mean(X[:m])) - W_SHIFT, np.exp(gu.mean(X[:m]))
        ok = pu <= LIMIT
        r = int(np.flatnonzero(ok)[np.argmin(pw[ok])]) if ok.any() else int(np.argmin(pu))
        raw = (search.U_charge_NORM[:m] <= LIMIT).to_numpy()
        q = int(np.flatnonzero(raw)[np.argmin(search.Work_NORM[:m][raw])])
        feas = jU[:m] <= LIMIT  # best shape found so far that the judge puts within the limit
        f = int(np.flatnonzero(feas)[np.argmin(jW[:m][feas])])
        rows.append(dict(run_folder=run.name, bo_step=k, hours=search.hours[end[k]], n_shapes=m,
                         rec_eval=int(search.evaluation[r]), rec_pred_W=pw[r], rec_pred_U=pu[r],
                         rec_judge_W=jW[r], rec_judge_U=jU[r],
                         raw_eval=int(search.evaluation[q]), raw_W=search.Work_NORM[q],
                         raw_U=search.U_charge_NORM[q], raw_judge_W=jW[q], raw_judge_U=jU[q],
                         found_eval=int(search.evaluation[f]), found_judge_W=jW[f], found_judge_U=jU[f]))
    conf = h[h.phase == "confirmation"]
    return pd.DataFrame(rows), conf


def analyse(folder: Path, every=25, refit=False):
    global jw_kernel, ju_kernel
    data = load(folder)
    data = data[~data.phase.isin(CONFIRM)].reset_index(drop=True)  # search data only, like the step-k GPs
    (basis, n), = data.groupby(["basis", "n"]).groups.keys()
    B = basis_matrix(basis, n)
    gw, gu = judge(folder, data, B, refit)
    jw_kernel, ju_kernel = gw.kernel_, gu.kernel_
    jw, ju = FastGP(gw), FastGP(gu)
    Xall = np.vstack(data.C) @ B.T
    w_all, u_all = np.exp(jw.mean(Xall)) - W_SHIFT, np.exp(ju.mean(Xall))
    o = np.argsort(u_all)
    front = pd.DataFrame({"U": u_all[o], "W": np.minimum.accumulate(w_all[o])})  # best judged W at U <= U
    front = front[front.W.diff().fillna(-1) < 0].reset_index(drop=True)
    front.to_csv(folder / NAME / "front.csv", index=False)
    u_noise = float(np.sqrt(ju.white) * ju.std0)  # single-measurement sd of log U ~ relative sd of U
    w_star = front_at(front, LIMIT)
    print(f"W* = {w_star:.4f} at U <= {LIMIT}; single-measurement sd of U ratio ~ {u_noise:.4f}", flush=True)
    curves, confs = [], {}
    for run in sorted(data.run.unique()):
        print(f"{run}: checkpoints every {every} steps", flush=True)
        c, conf = run_curve(folder / run, B, jw, ju, every)
        curves.append(c)
        confs[run] = conf
    steps = pd.concat(curves, ignore_index=True)
    steps["w_star"] = w_star
    steps["front_W"] = front_at(front, steps.rec_judge_U.to_numpy())
    steps["shortfall_pts"] = 100 * (steps.rec_judge_W - steps.front_W)  # distance from the W-U front
    steps["shortfall_limit_pts"] = 100 * (steps.rec_judge_W - w_star)
    steps["found_shortfall_pts"] = 100 * (steps.found_judge_W - w_star)
    steps.to_csv(folder / f"{NAME}_steps.csv", index=False)
    return steps, confs, front, u_noise


def front_at(front, u):
    i = np.searchsorted(front.U.to_numpy(), u, side="right") - 1
    return front.W.to_numpy()[np.maximum(i, 0)]


def draw(folder: Path, steps, confs, front, u_noise):
    """Only shapes within the U-charge limit (by the judge) are drawn."""
    runs = sorted(steps.run_folder.unique())
    piv = lambda col: steps.pivot(index="bo_step", columns="run_folder", values=col)[runs]
    k = piv("hours").index.to_numpy()
    found = 100 * (1 - piv("found_judge_W"))
    hrs = piv("hours")
    kmax = int(k[-1])
    w_star = float(steps.w_star.iloc[0])
    star = 100 * (1 - w_star)

    with plt.rc_context(STYLE):
        fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(WIDTH_IN * 0.78, 4.3),
                                             gridspec_kw=dict(left=0.09, right=0.98, top=0.96, bottom=0.09,
                                                              wspace=0.32, hspace=0.42))
        hm, fm = hrs.mean(axis=1), found.mean(axis=1)
        for run in runs:
            a.plot(k, found[run], color=BLUE, lw=0.5, alpha=0.6, drawstyle="steps-post")
            b.plot(k, hrs[run], color=BLUE, lw=0.5, alpha=0.6)
            c.plot(hrs[run], found[run], color=BLUE, lw=0.5, alpha=0.6, drawstyle="steps-post")
        for ax, x in ((a, k), (c, hm)):
            ax.plot(x, fm, color=BLUE, lw=1.3, drawstyle="steps-post")
            ax.axhline(star, color=INK2, lw=0.6, ls="--")
            ax.set_ylim(80, 88.5)
        a.text(kmax - 20, star + 0.12, f"best of both runs ({star:.1f} %)", fontsize=5.6, color=INK2,
               ha="right", va="bottom")
        a.set_xlim(0, kmax)
        a.set_xlabel("BO step")
        a.set_ylabel("Best work reduction found (%)")
        a.legend(handles=[Line2D([], [], color=BLUE, lw=1.3, label="mean of runs"),
                          Line2D([], [], color=BLUE, lw=0.5, alpha=0.6, label="each run")],
                 loc="lower right", frameon=False, fontsize=5.6, handlelength=1.6, labelspacing=0.25)

        b.plot(k, hm, color=BLUE, lw=1.3)
        for m in (100, 500, 1000, 1500):
            if 50 <= m <= kmax:
                i = np.searchsorted(k, m)
                rate = 3600 * (hm.iloc[i] - hm.iloc[i - 2]) / (k[i] - k[i - 2])
                b.annotate(f"{rate:.0f} s/step", (m, hm.iloc[i]), xytext=(-4, 2), textcoords="offset points",
                           ha="right", va="bottom", fontsize=5.4, color=INK2)
        b.set_xlim(0, kmax)
        b.set_ylim(0, 1.08 * hm.iloc[-1])
        b.set_xlabel("BO step")
        b.set_ylabel("Measurement time (h)")

        idx = [np.searchsorted(k, m) for m in MARKS if 200 <= m <= kmax]
        c.plot(hm.iloc[idx], fm.iloc[idx], "o", color=BLUE, ms=2.8, mew=0)
        for i in idx:
            end = i == idx[-1]
            c.annotate(str(k[i]), (hm.iloc[i], fm.iloc[i]), xytext=(-2 if end else 4, -3),
                       textcoords="offset points", ha="right" if end else "left", va="top", fontsize=5.4,
                       color=INK2)
        c.set_xlim(0, None)
        c.set_xlabel("Measurement time (h)")
        c.set_ylabel("Best work reduction found (%)")
        c.text(0.97, 0.05, "dots: BO step (mean of runs)", transform=c.transAxes, ha="right", va="bottom",
               fontsize=5.6, color=INK2)

        lo = 1.005
        keep = front.U.to_numpy() <= LIMIT
        fu = np.concatenate([front.U.to_numpy()[keep], [LIMIT]])
        fw = np.concatenate([front.W.to_numpy()[keep], [front.W.to_numpy()[keep][-1]]])
        d.plot(fu, 100 * (1 - fw), color=INK2, lw=1.0, drawstyle="steps-post")
        last = steps[steps.bo_step == kmax]
        d.plot(last.found_judge_U, 100 * (1 - last.found_judge_W), "o", color=BLUE, ms=3.2, mew=0)
        d.axvline(LIMIT, color=INK2, lw=0.6, ls="--")
        d.annotate("", xy=(LIMIT, 81.0), xytext=(LIMIT - u_noise, 81.0),
                   arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.6, shrinkA=0, shrinkB=0))
        d.text(LIMIT - u_noise / 2, 81.25, "1 sd of one\nU measurement", ha="center", va="bottom", fontsize=5.4,
               color=INK2)
        d.set_xlim(lo, LIMIT + 0.001)
        d.set_xticks([1.005, 1.010, 1.015, 1.020])
        d.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.3f"))
        d.set_ylim(80, 88.5)
        d.set_xlabel("U charge ratio Q$_U$/Q$_{U,lin}$")
        d.set_ylabel("Best work reduction at U ≤ x (%)")
        d.legend(handles=[Line2D([], [], color=INK2, lw=1.0, label="best of both runs"),
                          Line2D([], [], color=BLUE, marker="o", ms=3.2, lw=0, label=f"each run's best")],
                 loc="upper left", frameon=False, fontsize=5.6, handlelength=1.6, labelspacing=0.25)

        for ax in (a, b, c, d):
            ax.grid(True, lw=0.3, color="#e3e3e3")
            ax.set_axisbelow(True)
        for ax, t in zip((a, b, c, d), "abcd"):
            letter(ax, t, -0.2)
        save(fig, NAME, folder)
        plt.close(fig)


def report(steps):
    m = steps.groupby("bo_step").agg(hours=("hours", "mean"), shortfall=("shortfall_pts", "mean"),
                                     worst=("shortfall_pts", "max"), judged_W=("rec_judge_W", "mean"),
                                     judged_U=("rec_judge_U", "mean"), found=("found_shortfall_pts", "mean"),
                                     found_worst=("found_shortfall_pts", "max"),
                                     found_pct=("found_judge_W", lambda w: 100 * (1 - w.mean())))
    show = [s for s in m.index if s in (0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 600, 700, 800, 1000,
                                        1200, 1500) or s == m.index[-1]]
    print(m.loc[show].round(4).to_string())
    for t in TOL:
        stay = (m.found_worst <= t)[::-1].cumprod()[::-1].astype(bool)  # within t from here to the end, in every run
        if stay.any():
            s = int(stay.idxmax())
            print(f"best feasible found within {t:g} point of the best of both runs, in every run, from step {s} on ({m.hours[s]:.1f} h of "
                  f"{m.hours.iloc[-1]:.1f} h)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--every", type=int, default=25)
    p.add_argument("--refit", action="store_true")
    a = p.parse_args()
    steps, confs, front, u_noise = analyse(a.folder, a.every, a.refit)
    draw(a.folder, steps, confs, front, u_noise)
    report(steps)


if __name__ == "__main__":
    main()
