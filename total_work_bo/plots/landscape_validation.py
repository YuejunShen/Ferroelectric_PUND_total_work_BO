"""Blind validation of the protocol landscape (voltage-point GPs, landscape.py)
with an exploration (run_exploration.py): shapes the BO never measured, whose
Work and U charge were predicted and saved (plan_*.csv) before they were measured.

    python -m total_work_bo.plots.landscape_validation <exploration folder> <BO sweep folder>

Reads saved files only; nothing is fitted. The best shapes of the BO's own runs,
re-measured in the exploration, are left out: the landscape had already seen them.
Baseline: each new shape gets the values of the closest shape the BO measured
(rms difference of the voltages at the landscape's n times).

Writes into the exploration folder:
  landscape_validation.png/.pdf   per rise time: predicted vs measured Work and
      U charge, and Work along the straight line linear rise -> best shape
  landscape_validation.csv        errors of the landscape and of the baseline
  landscape_validation_data.csv   every point drawn
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..waveform import rise_voltage
from .style import BLUE, INK, INK2, ORANGE, STYLE, WIDTH_IN, letter, save

W_SHIFT, U_LIMIT = 0.1, 1.02  # as in landscape.py: GPs of log(W/W_lin + 0.1) and log(U ratio)
GROUPS = {"global": ("o", BLUE, "whole range"), "near": ("s", ORANGE, "around the best shape"),
          "line": ("^", "#2f9e6e", "on connecting lines")}


def nodes(controls: np.ndarray) -> np.ndarray:
    s = np.linspace(0.0, 1.0, controls.shape[1])
    return np.array([rise_voltage(c, s, "bernstein") for c in controls])


def load(exploration: Path, sweep: Path) -> pd.DataFrame:
    """The new shapes with their predictions, measurements and closest BO shape."""
    data = pd.read_csv(exploration / "exploration_results.csv", keep_default_na=False, na_values=[""])
    data = data[~data["line"].fillna("").str.startswith("best shape") & ~data["clipped"].astype(bool)].copy()
    names = [c for c in data.columns if c[0] == "V" and c[1:].isdigit()]
    runs = pd.read_csv(sweep / "sweep_all_runs.csv")
    for tau, new in data.groupby("rise_time_s"):
        folders = runs.loc[np.isclose(runs["rise_time_s"], tau, rtol=1e-6), "run_folder"]
        old = pd.concat([pd.read_csv(next((sweep / f).glob("bo_history_*.csv"))) for f in folders], ignore_index=True)
        measured, asked = nodes(old[names].to_numpy(float)), nodes(new[names].to_numpy(float))
        distance = np.sqrt(((asked[:, None] - measured[None]) ** 2).mean(axis=2))
        closest = distance.argmin(axis=1)
        data.loc[new.index, "closest_bo_shape_v"] = distance.min(axis=1)
        data.loc[new.index, "W_pred_closest"] = old["Work_NORM"].to_numpy()[closest]
        data.loc[new.index, "U_pred_closest"] = old["U_charge_NORM"].to_numpy()[closest]
    return data


def scores(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tau, at_tau in data.groupby("rise_time_s"):
        for group in (*GROUPS, "all"):
            g = at_tau if group == "all" else at_tau[at_tau["group"] == group]
            for source, label in (("nodes", "landscape"), ("closest", "closest BO shape")):
                row = {"rise_time_us": round(tau * 1e6, 4), "group": group, "prediction": label, "n": len(g),
                       "median_distance_to_bo_shape_v": g["closest_bo_shape_v"].median()}
                for q, column, shift in (("W", "Work_NORM", W_SHIFT), ("U", "U_charge_NORM", 0.0)):
                    measured, predicted = g[column], g[f"{q}_pred_{source}"]
                    error = measured - predicted
                    # floor: a slightly negative W (zero-offset error) must not reach log(0)
                    log_m, log_p = (np.log(np.maximum(v + shift, 1e-3)) for v in (measured, predicted))
                    row |= {f"{q}_median_abs_error": error.abs().median(), f"{q}_mean_error": error.mean(),
                            f"{q}_R2_log": 1 - ((log_m - log_p) ** 2).sum() / ((log_m - log_m.mean()) ** 2).sum(),
                            f"{q}_rank_correlation": measured.corr(predicted, method="spearman")}
                    if source == "nodes":
                        row[f"{q}_within_95pct"] = ((log_m - log_p).abs() < 1.96 * g[f"{q}_sd_log_nodes"]).mean()
                row["limit_called_right"] = ((g["U_charge_NORM"] <= U_LIMIT) == (g[f"U_pred_{source}"] <= U_LIMIT)).mean()
                rows.append(row)
    return pd.DataFrame(rows)


def parity(ax, g, q, column, shift, label, table, legend):
    predicted, measured = g[f"{q}_pred_nodes"] + shift, g[column] + shift
    ends = (min(predicted.min(), measured.min()) / 1.12, max(predicted.max(), measured.max()) * 1.12)
    ax.set(xscale="log", yscale="log", xlim=ends, ylim=ends, xlabel=f"Predicted {label}", ylabel=f"Measured {label}")
    if q == "U":  # less than two decades: plain numbers
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(matplotlib.ticker.FixedLocator([1, 2, 5, 10]))
            axis.set_major_formatter(matplotlib.ticker.FixedFormatter(["1", "2", "5", "10"]))
            axis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.plot(ends, ends, color=INK2, lw=0.6, zorder=1)
    for group, (marker, color, name) in GROUPS.items():
        use = g["group"] == group
        ax.plot(predicted[use], measured[use], marker, color=color, ms=3, mew=0.4, mec="white", label=name, zorder=2)
    ax.text(0.96, 0.05, f"$n$ = {len(g)}\nmedian error {table[f'{q}_median_abs_error']:.3f}\n"
            f"$R^2$ (log) = {table[f'{q}_R2_log']:.3f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=6)
    if legend:
        ax.legend(frameon=False, loc="upper left", handletextpad=0.2, borderaxespad=0.2)


def cross_section(ax, g, legend):
    line = g[g["line"].fillna("").str.startswith("linear ->")].sort_values("position")
    t, mean, sd = line["position"], np.log(line["W_pred_nodes"] + W_SHIFT), line["W_sd_log_nodes"]
    ax.fill_between(t, np.exp(mean - 1.96 * sd) - W_SHIFT, np.exp(mean + 1.96 * sd) - W_SHIFT,
                    color="#cfcfcf", lw=0, label="its 95 % range")
    ax.plot(t, line["W_pred_nodes"], color=INK, lw=0.9, label="landscape (before measuring)")
    ax.plot(t, line["Work_NORM"], "^", color=GROUPS["line"][1], ms=3.2, mew=0.4, mec="white", label="measured")
    ax.set(xlim=(0, 1), ylim=(0, 1.05), xlabel="Position: linear rise (0) to best shape (1)",
           ylabel=r"$W/W_{\mathrm{lin}}$")
    if legend:
        ax.legend(frameon=False, loc="lower left")


def make(exploration: Path, sweep: Path) -> None:
    data = load(exploration, sweep)
    data.to_csv(exploration / "landscape_validation_data.csv", index=False)
    table = scores(data)
    table.to_csv(exploration / "landscape_validation.csv", index=False)
    print(table.round(3).T.to_string(header=False))
    overall = table[(table["group"] == "all") & (table["prediction"] == "landscape")]
    taus = sorted(data["rise_time_s"].unique())
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(taus), 3, figsize=(WIDTH_IN, 2.35 * len(taus)), squeeze=False)
        for i, tau in enumerate(taus):
            g, row = data[data["rise_time_s"] == tau], overall.iloc[i]
            parity(axes[i, 0], g, "W", "Work_NORM", W_SHIFT, r"$W/W_{\mathrm{lin}}$ + 0.1", row, i == 0)
            parity(axes[i, 1], g, "U", "U_charge_NORM", 0.0, "U charge / linear", row, False)
            cross_section(axes[i, 2], g, i == 0)
            for j in range(3):
                axes[i, j].set_title(rf"$\tau$ = {tau * 1e6:g} µs", fontsize=7)
                letter(axes[i, j], "abcdefghijkl"[3 * i + j], -0.17)
        fig.tight_layout()
        save(fig, "landscape_validation", exploration)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Blind validation of the protocol landscape.")
    parser.add_argument("exploration", type=Path)
    parser.add_argument("sweep", type=Path, help="the BO sweep the landscape was fitted to")
    args = parser.parse_args()
    make(args.exploration, args.sweep)
