"""The confirmed candidates of a "pu" rise-time sweep: their shapes, and how
close their Work and U charge are, in one figure.

    python -m total_work_bo.plots.candidates <sweep folder>

Also run automatically after each run of a sweep (post_sweep.py).

Every run ends by re-measuring its top candidates (BOConfig.confirm_top, 5)
confirm_repeats times each (5). At one tau that gives confirm_top x repeats
candidates (5 x 3 = 15), each with the mean and sd of its 5 measurements of
Work W (over P's rise) and U charge (integral(I_U dt)/A), and its shape: the
device voltage V_P(s) over P's rise (s = t/tau; scope voltage minus the sense
resistor drop, as in W), averaged over its 5 measurements.

"Best" (optimal) at a tau = lowest W among the candidates meeting the U limit
(mean <= 1.02 x linear), over all repeats. "Near-optimal" = meets the limit
and W within NEAR_PCT of the best. At a tau where none meets it, a candidate chosen
by hand (selected_protocols.csv, see picks.py) is the "best"; its panel title says so.

Writes into the sweep folder:
  candidates.png/.pdf
    (a) one panel per tau: V_P(s) of the best (black), the near-optimal
        candidates (colour of that tau), the other candidates meeting the
        limit (grey) and the linear rise (dashed)
    (b) every candidate of every run: U charge / the linear rise's (same run,
        same tau) vs W / the best W at its tau, all repeats together, every
        candidate alike; colour = tau; one typical error bar (sd of 5
        measurements); the U limit and the near-optimal band marked
  candidates_data.csv    one row per candidate: performance and shape differences to the best
  candidates_curves.csv  the V_P(s) curves drawn (measured and commanded)
Unfinished runs (no confirm_summary yet) are left out.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from ..picks import hand_picks, used_runs
from ..waveform import rise_voltage
from .style import INK, INK2, STYLE, WIDTH_IN, letter, save, tau_colors

COLUMNS = 5  # tau panels per row
NEAR_PCT = 10.0  # near-optimal: meets the U limit and W within this % of the best
S = np.linspace(0, 1, 201)  # s = t/tau where shapes are compared and drawn
OTHER_GREY, NEAR_FILL = "#c4c4c4", "#ececec"


# ---------------------------------------------------------------- data

def _rise_mean(run_dir: Path, files, tau_s: float) -> tuple[np.ndarray, float]:
    """Mean device voltage V_P(S) of these rise files, and its repeatability
    (RMS over s and files of a file's deviation from the mean)."""
    traces = []
    for name in files:
        r = pd.read_csv(run_dir / name, usecols=["rise_time_s", "rise_voltage_v"])
        traces.append(np.interp(S, r.rise_time_s.to_numpy() / tau_s, r.rise_voltage_v.to_numpy()))
    traces = np.array(traces)
    mean = traces.mean(axis=0)
    return mean, float(np.sqrt(((traces - mean) ** 2).mean()))


def load_candidates(folder: Path) -> tuple[pd.DataFrame, dict]:
    """One row per confirmed candidate of every finished run, and the shapes:
    {"measured": {row: V_P(S)}, "commanded": {row: V(S)}, "linear": {tau_us: V_P(S)}}."""
    rows, measured, commanded, linear = [], [], [], {}
    picks = hand_picks(folder)
    for run_dir in sorted(p for p in folder.iterdir() if p.is_dir()):
        configs = list(run_dir.glob("run_config_*.json"))
        if not configs:
            continue
        stamp = configs[0].stem.removeprefix("run_config_")
        summary_path, history_path = run_dir / f"confirm_summary_{stamp}.csv", run_dir / f"bo_history_{stamp}.csv"
        if not (summary_path.exists() and history_path.exists()):
            continue
        cfg = json.loads(configs[0].read_text())
        summary, history = pd.read_csv(summary_path), pd.read_csv(history_path)
        waveform, n = cfg["waveform"], int(cfg["bo"]["rise_points"])
        tau_s = float(waveform["rise_time_s"])
        tag = cfg.get("sweep_tag", "")
        rep = int(tag.rsplit("rep", 1)[1]) if "rep" in tag else 1
        confirm = history[history["phase"] == "confirmation"]
        reference = history[history["phase"] == "confirmation reference"]
        linear.setdefault(round(tau_s * 1e6, 6), []).append(_rise_mean(run_dir, reference.rise_file, tau_s)[0])
        for _, c in summary.iterrows():
            m = confirm[confirm["candidate"] == c["candidate"]]
            shape, repeatability = _rise_mean(run_dir, m.rise_file, tau_s)
            measured.append(shape)
            commanded.append(rise_voltage(c[[f"V{i}" for i in range(n)]].to_numpy(float), S, waveform["rise_basis"]))
            rows.append({
                "tau_us": round(tau_s * 1e6, 6), "rep": rep, "run_folder": run_dir.name,
                "scheme": waveform.get("scheme", "pu"), "rise_basis": waveform["rise_basis"], "rise_points": n,
                "amplitude_v": float(waveform["amplitude_v"]),
                "candidate": int(c["candidate"]), "rank": int(c["rank"]), "n": len(m),
                "meets_target": bool(c["meets_target"]),
                "hand_picked": picks.get(run_dir.name) == int(c["candidate"]),
                "W_pJ": m["Work"].mean() * 1e12, "W_sd_pJ": m["Work"].std() * 1e12,
                "Q_U_mC_m2": m["U_charge"].mean() * 1e3, "Q_U_sd_mC_m2": m["U_charge"].std() * 1e3,
                "U_limit_mC_m2": m["U_limit"].mean() * 1e3,
                "W_over_linear": float(c["Work_NORM_mean"]), "U_over_linear": float(c["U_charge_NORM_mean"]),
                "U_over_linear_sd": float(c["U_charge_NORM_std"]),
                "U_limit_over_linear": float(c["U_charge_NORM_limit"]), "shape_repeatability_v": repeatability,
            })
    d = pd.DataFrame(rows)
    shapes = {"measured": dict(enumerate(measured)), "commanded": dict(enumerate(commanded)),
              "linear": {tau: np.mean(v, axis=0) for tau, v in linear.items()}}
    if not d.empty:
        _compare(d, shapes)
    return d, shapes


def _rms(a, b) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _compare(d: pd.DataFrame, shapes: dict) -> None:
    """Adds to d: W relative to the best at its tau, near-optimal, and the shape differences to the best."""
    best = d[used_runs(d, "tau_us")].groupby("tau_us").W_pJ.idxmin()
    d["is_best"] = d.index.isin(best.values)
    best_w = d.tau_us.map(d.loc[best.values].set_index("tau_us").W_pJ)
    d["W_over_best"] = d.W_pJ / best_w
    d["W_over_best_sd"] = d.W_sd_pJ / best_w
    d["near_optimal"] = d.meets_target & (d.W_over_best <= 1 + NEAR_PCT / 100)
    measured, commanded = shapes["measured"], shapes["commanded"]
    ref = d.tau_us.map(best)  # row of the best at each candidate's tau (NaN: none meets the limit there)
    for column, curves, metric in (("shape_rms_v", measured, _rms),
                                   ("shape_max_v", measured, lambda a, b: float(np.max(np.abs(a - b)))),
                                   ("commanded_rms_v", commanded, _rms)):
        d[column] = [metric(curves[i], curves[int(b)]) if pd.notna(b) else np.nan for i, b in ref.items()]
    d["best_to_linear_rms_v"] = [_rms(measured[int(b)], shapes["linear"][t]) if pd.notna(b) else np.nan
                                 for t, b in zip(d.tau_us, ref)]


# ---------------------------------------------------------------- figure

def _shape_panel(ax, g, shapes, tau, color):
    measured = shapes["measured"]
    ax.plot(S, shapes["linear"][tau], color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=1)
    for i in g[g.meets_target & ~g.near_optimal].index:
        ax.plot(S, measured[i], color=OTHER_GREY, lw=0.5, zorder=2)
    near = g[g.near_optimal & ~g.is_best]
    for i in near.index:
        ax.plot(S, measured[i], color=color, lw=0.9, zorder=3)
    for i in g[g.is_best].index:
        ax.plot(S, measured[i], color=INK, lw=1.3, zorder=4)
    over = g[g.is_best & ~g.meets_target]
    if len(over):
        text = f"picked: U {over.U_over_linear.iloc[0]:.3f} × linear"
    elif near.empty:
        text = f"none other within {NEAR_PCT:g} %"
    else:
        lo, hi = near.shape_rms_v.min(), near.shape_rms_v.max()
        text = f"{len(near)} within {NEAR_PCT:g} %: ΔV " + (f"{lo:.2f} V" if len(near) == 1 else f"{lo:.2f}–{hi:.2f} V")
    ax.set_title(f"τ = {tau:.3g} µs\n{text}", fontsize=6, pad=2, linespacing=1.15)
    ax.set_xlim(0, 1)
    ax.yaxis.set_major_locator(MaxNLocator(4))


def _scatter(ax, d, colors):
    limit = d.U_limit_over_linear.iloc[0]
    lo_x = min(d.U_over_linear.min(), 1.0)
    ax.fill_between([lo_x - 1, limit], 1, 1 + NEAR_PCT / 100, color=NEAR_FILL, lw=0, zorder=0)
    ax.axvline(limit, color=INK, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.axhline(1, color=INK2, lw=0.5, zorder=1)
    for tau, s in d.groupby("tau_us"):
        ax.scatter(s.U_over_linear, s.W_over_best, marker="o", s=14, c=[colors[tau]], edgecolors="white",
                   linewidths=0.3, zorder=3)
    ax.set_xlim(lo_x - 0.002, max(d.U_over_linear.max(), limit) + 0.004)
    top = d.W_over_best.max()
    ax.set_ylim(min(d.W_over_best.min(), 1) - 0.03, top + 0.05)
    # one typical error bar (median sd of a candidate's 5 measurements) instead of one per point
    x0 = lo_x - 0.001 + d.U_over_linear_sd.median()  # left end of the bar just inside the axis
    ax.errorbar(x0, top - 0.06, xerr=d.U_over_linear_sd.median(), yerr=d.W_over_best_sd.median(), fmt="none",
                ecolor=INK2, elinewidth=0.7, capsize=1.5)
    ax.text(x0, top - 0.035, "typical ±1 sd\n(5 measurements)", ha="center", va="bottom", fontsize=5.5, color=INK2)
    ax.text(limit, 0.985, f" U limit {limit:g}", transform=ax.get_xaxis_transform(), ha="left", va="top",
            fontsize=5.5, color=INK)
    ax.set_xlabel(r"U charge / linear rise's (same run and $\tau$):  $Q_{\mathrm{U}}/Q_{\mathrm{U,lin}}$")
    ax.set_ylabel(r"Work / optimal Work at that $\tau$:  $W/W_{\mathrm{best}}$")


def _line_key(ax):
    """Key of the shape panels (a), in the empty slot of their grid."""
    ax.legend(handles=[Line2D([], [], color=INK, lw=1.3, label="Best: lowest W\nmeeting the U limit"),
                       Line2D([], [], color=INK2, lw=0.9, label=f"Near-optimal: meets\nthe limit, W ≤ best + {NEAR_PCT:g} %\n"
                                                             "(colour of its τ)"),
                       Line2D([], [], color=OTHER_GREY, lw=0.8, label="Other candidates\nmeeting the limit"),
                       Line2D([], [], color=INK2, lw=0.7, ls=(0, (3, 2)), label="Linear rise (measured)")],
              loc="center left", frameon=False, fontsize=5.5, handlelength=1.6, borderaxespad=0,
              handletextpad=0.4, labelspacing=0.6)


def _scatter_key(ax, d, taus, colors):
    """Key of the scatter (b), to its right."""
    limit = d.U_limit_over_linear.iloc[0]
    first = ax.legend(handles=[Line2D([], [], ls="none", marker="o", ms=3.5, mfc=INK2, mec=INK2,
                                      label=f"Candidate ({d.rep.nunique()} repeats together)"),
                               Patch(fc=NEAR_FILL, ec="none", label=f"Near-optimal region\n(W ≤ best + {NEAR_PCT:g} %)"),
                         Line2D([], [], color=INK, lw=0.6, ls=(0, (3, 2)), label=f"U limit ({limit:g} × linear)")],
                      loc="upper left", frameon=False, fontsize=5.5, borderaxespad=0, handletextpad=0.4,
                      labelspacing=0.5)
    ax.add_artist(first)
    ax.legend(handles=[Line2D([], [], ls="none", marker="o", ms=3.5, mfc=colors[t], mec=colors[t], label=f"{t:.3g}")
                       for t in taus], title=r"Colour: $\tau$ (µs)", title_fontsize=5.5, loc="lower left", ncol=3,
              frameon=False, fontsize=5.5, borderaxespad=0, handletextpad=0.1, columnspacing=0.5)


def figure(d, shapes, folder):
    taus = sorted(d.tau_us.unique())
    colors = tau_colors(taus)
    rows = int(np.ceil((len(taus) + 1) / COLUMNS))  # + 1: a slot for the key
    height = 1.55 * rows + 2.9
    fig = plt.figure(figsize=(WIDTH_IN, height))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.55 * rows, 2.5], hspace=0.28,
                             left=0.07, right=0.985, bottom=0.4 / height, top=1 - 0.32 / height)
    grid = outer[0].subgridspec(rows, COLUMNS, hspace=0.75, wspace=0.42)
    measured = list(shapes["measured"].values()) + list(shapes["linear"].values())
    lo, hi = min(v.min() for v in measured), max(v.max() for v in measured)
    pad = 0.05 * (hi - lo)
    for i, tau in enumerate(taus):
        ax = fig.add_subplot(grid[i // COLUMNS, i % COLUMNS])
        _shape_panel(ax, d[d.tau_us == tau], shapes, tau, colors[tau])
        ax.set_ylim(lo - pad, hi + pad)  # same V axis for every tau
        if i % COLUMNS == 0:
            ax.set_ylabel(r"$V_{\mathrm{P}}$ (V)")
        if i >= len(taus) - COLUMNS:
            ax.set_xlabel(r"$s = t/\tau$")
        if i == 0:
            letter(ax, "a", -0.32)
    key = fig.add_subplot(grid[len(taus) // COLUMNS, len(taus) % COLUMNS])
    key.axis("off")
    _line_key(key)

    below = outer[1].subgridspec(1, 2, width_ratios=[3.2, 1], wspace=0.06)
    b = fig.add_subplot(below[0])
    _scatter(b, d, colors)
    letter(b, "b", -0.06)
    key = fig.add_subplot(below[1])
    key.axis("off")
    _scatter_key(key, d, taus, colors)
    save(fig, "candidates", folder)
    plt.close(fig)


# ---------------------------------------------------------------- entry

def make(folder):
    """The figure and its data; draws in the paper style only."""
    with plt.rc_context(STYLE):
        return _make(Path(folder))


def _make(folder):
    d, shapes = load_candidates(folder)
    if d.empty:
        print("candidates: skipped -- no run has finished its confirmation yet")
        return
    fixed = ["scheme", "rise_basis", "rise_points", "amplitude_v"]
    if (d.scheme != "pu").any() or (d[fixed].nunique() > 1).any():
        print("candidates: skipped -- need a 'pu' sweep over rise time only")
        return
    if not d.meets_target.any():
        print("candidates: skipped -- no candidate has met the U limit yet")
        return
    d.drop(columns=fixed).to_csv(folder / "candidates_data.csv", index=False)
    pd.concat([pd.DataFrame({"tau_us": c.tau_us, "rep": c.rep, "candidate": c.candidate, "s": S,
                             "V_measured_v": shapes["measured"][i], "V_commanded_v": shapes["commanded"][i]})
               for i, c in d.iterrows()]).to_csv(folder / "candidates_curves.csv", index=False)
    near = d[d.near_optimal]
    table = near.groupby("tau_us").agg(near=("W_pJ", "size"), W_over_best_max=("W_over_best", "max"),
                                       U_over_linear_min=("U_over_linear", "min"),
                                       U_over_linear_max=("U_over_linear", "max"),
                                       shape_rms_v_max=("shape_rms_v", "max"))
    print(table.round(3).to_string())
    figure(d, shapes, folder)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Candidate shapes and their Work / U charge, per rise time.")
    parser.add_argument("sweep_folder", type=Path)
    make(parser.parse_args().sweep_folder)
