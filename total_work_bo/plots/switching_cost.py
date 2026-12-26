"""Lowest Work against the polarization switched, at every rise time of a "pu" sweep.

    python -m total_work_bo.plots.switching_cost <BO sweep folder> --u0 <u0_summary.csv>
        [--more <folder with runs> ...] [--out <folder>]

Every measured shape (initial and BO rows of the sweep; the shapes of the
--more folders: run_exploration.py, run_landscape.py, run_switching_cost.py) at
the same rise times is placed by

    switched = (U0 - U) / (U0 - U_linear)

U0 = the U charge with P held at the reset voltage (measure_u0.py), so this is
the polarization still switched when U arrives, relative to the linear rise's.

Writes into --out (default: the sweep folder):
  switching_cost.png/.pdf     per rise time: W/W_lin of every shape and the lowest Work found
                              for at least that much switched (steps; an upper limit for the true
                              bound), up to the sweep's U limit; diamond: P held at 0 V, which
                              switches part by itself; last panel: every bound in pJ
  switching_cost_shapes.csv   every shape: rise_time_us, V0.., Work_NORM, U_charge_NORM, switched, source
  switching_cost_bound.csv    the bound's steps, with the shape behind each
  switching_cost_summary.csv  per rise time: number of partly switched shapes, bound at a few levels
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .style import BLUE, INK, INK2, ORANGE, STYLE, WIDTH_IN, letter, save, tau_colors

U_LIMIT = 1.02
LEVELS = (50, 60, 75, 90, 95, 99)
FEW = 150  # partly switched (5-95 %) shapes below which the panel says so


def load_shapes(folder: Path, taus) -> pd.DataFrame:
    """Every measured shape (no linear or held-voltage rows) of the finished and unfinished runs in folder."""
    parts = []
    for run in sorted(p for p in folder.iterdir() if p.is_dir()):
        config, history = next(run.glob("run_config_*.json"), None), next(run.glob("bo_history_*.csv"), None)
        if config is None or history is None:
            continue
        tau = json.loads(config.read_text())["waveform"]["rise_time_s"] * 1e6
        match = [t for t in taus if np.isclose(t, tau, rtol=1e-3)]
        if not match:
            continue
        d = pd.read_csv(history)
        d = d[d["phase"].isin(["random initial", "BO optimization", "exploration", "confirmation"])]
        names = [c for c in d if c.startswith("V") and c[1:].isdigit()]
        d = d.assign(repeat=d["phase"] == "confirmation").groupby(names + ["repeat"], as_index=False, sort=False).agg(
            Work_NORM=("Work_NORM", "mean"), U_charge_NORM=("U_charge_NORM", "mean"), n=("Work_NORM", "size"))
        # A confirmed shape counts once, with the mean of its repeats.
        d = d.sort_values("repeat", ascending=False).drop_duplicates(names)
        parts.append(d.assign(rise_time_us=match[0], run=f"{folder.name}/{run.name}"))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def bound(d: pd.DataFrame) -> pd.DataFrame:
    """Shapes no other shape beats: less Work with at least as much switched."""
    d = d[d["U_charge_NORM"] >= U_LIMIT].sort_values("switched", ascending=False)
    return d[d["Work_NORM"] < d["Work_NORM"].cummin().shift(fill_value=np.inf)].sort_values("switched")


def figure(shapes, bounds, u0, linear_pj, out: Path):
    taus = sorted(bounds)
    colors = tau_colors(taus)
    columns, rows = 4, int(np.ceil((len(taus) + 1) / 4))
    fig, axes = plt.subplots(rows, columns, figsize=(WIDTH_IN, 2.15 * rows + 0.25), squeeze=False)
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.2 / rows, top=1 - 0.17 / rows, wspace=0.34, hspace=0.42)
    for i, (ax, tau) in enumerate(zip(axes.flat, taus)):
        d, b, ref = shapes[shapes["rise_time_us"] == tau], bounds[tau], u0.loc[tau]
        ax.scatter(100 * d["switched"], d["Work_NORM"], s=2.5, c=BLUE, lw=0, alpha=0.35, rasterized=True,
                   label="Measured shape")
        ax.step(100 * b["switched"], b["Work_NORM"], where="pre", color=INK, lw=1, zorder=4, label="Lowest work found")
        ax.plot(100, 1, "s", color=ORANGE, ms=4, mec="white", mew=0.4, zorder=5, label="Linear rise")
        ax.plot(100 * ref["self_switched_fraction"], 0, "D", color="white", mec=INK, mew=0.8, ms=3.4, zorder=6,
                label="P held at 0 V")
        partly = int(d["switched"].between(0.05, 0.95).sum())
        ax.set_title(f"τ = {tau:.3g} µs" + (f"  (only {partly} partly\nswitched shapes)" if partly < FEW else ""),
                     fontsize=6.5, pad=3, linespacing=1.1)
        ax.set(xlim=(0, 105), ylim=(-0.06, 1.25))
        letter(ax, "abcdefgh"[i], -0.2)
        if i % columns == 0:
            ax.set_ylabel(r"$W/W_{\mathrm{lin}}$")
        if i >= len(taus) + 1 - columns:
            ax.set_xlabel("Switched (% of linear)")
    axes.flat[0].legend(frameon=False, loc="upper left", fontsize=5.5, handlelength=1.2, borderaxespad=0.2,
                        handletextpad=0.4, labelspacing=0.3)
    ax = axes.flat[len(taus)]
    for tau in taus:
        b = bounds[tau][bounds[tau]["switched"] > u0.loc[tau, "self_switched_fraction"]]
        ax.step(100 * b["switched"], b["Work_NORM"] * linear_pj[tau], where="pre", color=colors[tau], lw=0.9,
                label=f"{tau:.3g}")
    ax.set(xlim=(0, 105), ylim=(0, None), xlabel="Switched (% of linear)", ylabel="Lowest work found (pJ)")
    ax.set_title("All rise times", fontsize=6.5, pad=3)
    ax.legend(title="τ (µs)", title_fontsize=5.5, fontsize=5.5, frameon=False, loc="upper left", handlelength=1,
              borderaxespad=0.2, labelspacing=0.2)
    letter(ax, "abcdefgh"[len(taus)], -0.24)
    for ax in axes.flat[len(taus) + 1:]:
        ax.axis("off")
    save(fig, "switching_cost", out)


def make(sweep: Path, u0_file: Path, more: list[Path] = (), out: Path | None = None):
    sweep, out = Path(sweep), Path(out or sweep)
    out.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(sweep / "sweep_all_runs.csv")
    taus = sorted(round(t * 1e6, 2) for t in runs["rise_time_s"].unique())
    linear_pj = {t: g["linear_work_j"].mean() * 1e12 for t, g in runs.groupby((runs["rise_time_s"] * 1e6).round(2))}
    u0 = pd.read_csv(u0_file)
    u0.index = u0["rise_time_us"].round(2)
    if missing := [t for t in taus if t not in u0.index]:
        raise SystemExit(f"No U0 for {missing} us in {u0_file}")
    shapes = pd.concat([load_shapes(Path(folder), taus) for folder in (sweep, *more)], ignore_index=True)
    ratio = shapes["rise_time_us"].map(u0["U0_over_linear"])
    shapes["switched"] = (ratio - shapes["U_charge_NORM"]) / (ratio - 1.0)
    bounds = {t: bound(shapes[shapes["rise_time_us"] == t]) for t in taus}
    rows = []
    for tau in taus:
        d = shapes[(shapes["rise_time_us"] == tau) & (shapes["U_charge_NORM"] >= U_LIMIT)]
        rows.append({"rise_time_us": tau, "shapes": int((shapes["rise_time_us"] == tau).sum()),
                     "partly_switched_5_95": int(d["switched"].between(0.05, 0.95).sum()),
                     "self_switched_pct_at_0V": 100 * u0.loc[tau, "self_switched_fraction"], "linear_work_pJ": linear_pj[tau],
                     **{f"W_over_lin_{p}pct": d.loc[d["switched"] >= p / 100, "Work_NORM"].min() for p in LEVELS}})
    summary = pd.DataFrame(rows)
    shapes.to_csv(out / "switching_cost_shapes.csv", index=False)
    pd.concat(bounds.values()).to_csv(out / "switching_cost_bound.csv", index=False)
    summary.to_csv(out / "switching_cost_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))
    with plt.rc_context(STYLE):
        figure(shapes, bounds, u0, linear_pj, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lowest Work against the polarization switched, per rise time.")
    parser.add_argument("sweep", type=Path)
    parser.add_argument("--u0", type=Path, required=True)
    parser.add_argument("--more", type=Path, nargs="*", default=[])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    make(args.sweep, args.u0, args.more, args.out)
