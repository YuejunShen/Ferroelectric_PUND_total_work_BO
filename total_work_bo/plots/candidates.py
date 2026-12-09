"""The confirmed candidates of a "pu" rise-time sweep: how close their
performance is and how different their shapes are, per rise time.

    python -m total_work_bo.plots.candidates <sweep folder>

Also run automatically after each run of a sweep (post_sweep.py).

Every run ends by re-measuring its top candidates (BOConfig.confirm_top, 5)
confirm_repeats times each (5). At one tau that gives confirm_top x repeats
candidates (5 x 3 = 15), each with the mean and sd of its 5 measurements of
Work W (over P's rise) and U charge (integral(I_U dt)/A), and its shape: the
device voltage V_P(s) over P's rise (s = t/tau; scope voltage minus the sense
resistor drop, as in W), averaged over its 5 measurements.

"Best" at a tau = lowest W among the candidates meeting the U limit (mean <=
1.02 x linear), over all repeats. "Near-optimal" = meets the limit and W
within NEAR_PCT of the best.

Writes into the sweep folder:
  candidates_spread.png/.pdf -- performance
    top: one panel per tau, W vs U charge of every candidate (mean +/- sd);
         colour = repeat, filled = meets the U limit, black-edged = the run's
         result (rank 1); dashed = each run's U limit
    (a) W relative to the best, (b) U charge / linear, every candidate vs
        tau; grey band = measurement noise (median sd of 5 measurements)
  candidates_shapes.png/.pdf -- shapes
    top: one panel per tau, V_P(s) of the best (black), the near-optimal ones
         (colour = repeat), the other candidates meeting the limit (light
         grey) and the linear rise (dashed)
    (a) shape difference to the best (RMS over s of the V_P difference) vs W
        difference, every candidate meeting the limit, colour = tau
    (b) the same difference vs tau, next to how far the best is from the
        linear rise (the size of what BO changed)
  candidates_spread_data.csv   one row per candidate: performance and shape differences
  candidates_shapes_curves.csv the V_P(s) curves drawn (measured and commanded)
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
from matplotlib.ticker import MaxNLocator

from ..waveform import rise_voltage
from .style import INK, INK2, STYLE, WIDTH_IN, letter, log_ticks, repeat_color, save, tau_colors

COLUMNS = 5  # tau panels per row
NEAR_PCT = 10.0  # near-optimal: meets the U limit and W within this % of the best
S = np.linspace(0, 1, 201)  # s = t/tau where shapes are compared and drawn
NOISE_GREY, OTHER_GREY = "#d9d9d9", "#c4c4c4"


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
    best = d[d.meets_target].groupby("tau_us").W_pJ.idxmin()
    d["is_best"] = d.index.isin(best.values)
    d["dW_vs_best_pct"] = 100 * (d.W_pJ / d.tau_us.map(d.loc[best.values].set_index("tau_us").W_pJ) - 1)
    d["near_optimal"] = d.meets_target & (d.dW_vs_best_pct <= NEAR_PCT)
    d["W_sd_pct"] = 100 * d.W_sd_pJ / d.W_pJ
    measured, commanded = shapes["measured"], shapes["commanded"]
    ref = d.tau_us.map(best)  # row of the best at each candidate's tau (NaN: none meets the limit there)
    for column, curves, metric in (("shape_rms_v", measured, _rms),
                                   ("shape_max_v", measured, lambda a, b: float(np.max(np.abs(a - b)))),
                                   ("commanded_rms_v", commanded, _rms)):
        d[column] = [metric(curves[i], curves[int(b)]) if pd.notna(b) else np.nan for i, b in ref.items()]
    d["best_to_linear_rms_v"] = [_rms(measured[int(b)], shapes["linear"][t]) if pd.notna(b) else np.nan
                                 for t, b in zip(d.tau_us, ref)]


# ---------------------------------------------------------------- shared drawing

def _tau_grid(fig, taus, top):
    rows = int(np.ceil(len(taus) / COLUMNS))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.55 * rows, 1.75], hspace=0.32,
                             left=0.07, right=0.985, bottom=0.075, top=top)
    grid = outer[0].subgridspec(rows, COLUMNS, hspace=0.75, wspace=0.42)
    axes = [fig.add_subplot(grid[i // COLUMNS, i % COLUMNS]) for i in range(len(taus))]
    a, b = (fig.add_subplot(spec) for spec in outer[1].subgridspec(1, 2, wspace=0.3))
    return axes, a, b


def _figure_height(taus):
    return 1.55 * int(np.ceil(len(taus) / COLUMNS)) + 2.15


def _tau_axis(ax, taus):
    lo, hi = min(taus), max(taus)
    ax.set_xscale("log")
    ax.set_xlim(lo / 1.35, hi * 1.35)
    log_ticks(ax.xaxis, lo, hi)
    ax.set_xlabel(r"Rise time $\tau$ (µs)")


def _jitter(d, jitter=0.035):
    """tau with the repeats side by side (log axis)."""
    reps = sorted(d.rep.unique())
    offset = d.rep.map({r: jitter * (i - (len(reps) - 1) / 2) for i, r in enumerate(reps)})
    return d.tau_us * 10 ** offset


def _repeat_handles(d):
    return [Line2D([], [], ls="none", marker="o", ms=3.4, mfc=repeat_color(r), mec=repeat_color(r),
                   label=f"Repeat {r}") for r in sorted(d.rep.unique())]


def _legend(fig, handles):
    fig.legend(handles=handles, loc="upper center", ncol=(len(handles) + 1) // 2, frameon=False, fontsize=6,
               handletextpad=0.3, columnspacing=1.1, bbox_to_anchor=(0.53, 1.0))


# ---------------------------------------------------------------- performance figure

def _spread_panel(ax, g, tau):
    for rep, r in g.groupby("rep"):
        color = repeat_color(rep)
        ax.axvline(r.U_limit_mC_m2.iloc[0], color=color, lw=0.5, ls=(0, (3, 2)), alpha=0.8, zorder=1)
        for _, c in r.iterrows():
            ax.errorbar(c.Q_U_mC_m2, c.W_pJ, xerr=c.Q_U_sd_mC_m2, yerr=c.W_sd_pJ, color=color, lw=0, elinewidth=0.5,
                        capsize=0, zorder=2)
            first = c["rank"] == 1
            ax.plot(c.Q_U_mC_m2, c.W_pJ, "o", ms=4.2 if first else 3, mew=0.8 if first else 0.6,
                    mec=INK if first else color, mfc=color if c.meets_target else "white", zorder=4 if first else 3)
    # range (max/min - 1) over every candidate at this tau, including those above the U limit
    spread_w = 100 * (g.W_pJ.max() - g.W_pJ.min()) / g.W_pJ.min()
    spread_u = 100 * (g.Q_U_mC_m2.max() - g.Q_U_mC_m2.min()) / g.Q_U_mC_m2.min()
    ax.set_title(f"τ = {tau:.3g} µs  ({len(g)} candidates)\nrange: W {spread_w:.1f} %, U {spread_u:.1f} %",
                 fontsize=6, pad=2, linespacing=1.15)
    ax.xaxis.set_major_locator(MaxNLocator(3))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.ticklabel_format(useOffset=False)
    ax.margins(x=0.12, y=0.12)


def _strip(ax, d, column, noise):
    """Every candidate vs tau, repeats side by side; noise = half width of the grey band per tau."""
    taus = sorted(d.tau_us.unique())
    ax.fill_between(taus, -noise, noise, color=NOISE_GREY, lw=0, zorder=0)
    x = _jitter(d)
    for rep, r in d.groupby("rep"):
        color = repeat_color(rep)
        for meets, mfc in ((True, color), (False, "white")):
            s = r[r.meets_target == meets]
            ax.plot(x[s.index], s[column], "o", ms=2.6, mew=0.5, mec=color, mfc=mfc, ls="none", zorder=3)
        top = r[r["rank"] == 1]
        ax.plot(x[top.index], top[column], "o", ms=3.4, mew=0.7, mec=INK, mfc=color, ls="none", zorder=4)
    _tau_axis(ax, taus)


def figure_spread(d, folder):
    taus = sorted(d.tau_us.unique())
    fig = plt.figure(figsize=(WIDTH_IN, _figure_height(taus)))
    axes, a, b = _tau_grid(fig, taus, top=0.9)
    for i, (ax, tau) in enumerate(zip(axes, taus)):
        _spread_panel(ax, d[d.tau_us == tau], tau)
        if i % COLUMNS == 0:
            ax.set_ylabel("W (pJ)")
        if i >= len(taus) - COLUMNS:
            ax.set_xlabel(r"$\int I_{\mathrm{U}}\,\mathrm{d}t\,/A$ (mC m$^{-2}$)")

    noise = d.groupby("tau_us")
    _strip(a, d, "dW_vs_best_pct", noise.W_sd_pct.median().reindex(taus).to_numpy())
    a.axhline(0, color=INK2, lw=0.5)
    a.set_ylabel(r"$W/W_{\mathrm{best}} - 1$ (%)")
    letter(a, "a", -0.08)

    _strip(b, d.assign(U_pct=100 * (d.U_over_linear - 1)), "U_pct",
           100 * noise.U_over_linear_sd.median().reindex(taus).to_numpy())
    limit = d.U_limit_over_linear.iloc[0]
    b.axhline(100 * (limit - 1), color=INK, lw=0.6, ls=(0, (3, 2)))
    b.axhline(0, color=INK2, lw=0.5)
    b.set_ylabel(r"$Q_{\mathrm{U}}/Q_{\mathrm{U,lin}} - 1$ (%)")
    b.yaxis.set_label_coords(-0.065, 0.5)  # fixed: save()'s align_ylabels would move it into panel a
    letter(b, "b", -0.08)

    _legend(fig, _repeat_handles(d) + [
        Line2D([], [], ls="none", marker="o", ms=3.4, mfc="white", mec=INK2, label="Above the U limit"),
        Line2D([], [], ls="none", marker="o", ms=4.2, mfc=INK2, mec=INK, mew=0.8, label="Run's result (rank 1)"),
        Line2D([], [], color=INK2, lw=0.5, ls=(0, (3, 2)), label="Run's U limit (top panels)"),
        Line2D([], [], color=INK, lw=0.6, ls=(0, (3, 2)), label=f"U limit {limit:g} × linear (b)"),
        plt.Rectangle((0, 0), 1, 1, fc=NOISE_GREY, ec="none", label="Measurement noise ±1 sd (a, b)")])
    save(fig, "candidates_spread", folder)
    plt.close(fig)


# ---------------------------------------------------------------- shape figure

def _shape_panel(ax, g, shapes, tau):
    measured = shapes["measured"]
    ax.plot(S, shapes["linear"][tau], color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=1)
    for i, c in g[g.meets_target & ~g.near_optimal].iterrows():
        ax.plot(S, measured[i], color=OTHER_GREY, lw=0.5, zorder=2)
    near = g[g.near_optimal & ~g.is_best]
    for i, c in near.iterrows():
        ax.plot(S, measured[i], color=repeat_color(c.rep), lw=0.8, zorder=3)
    for i, c in g[g.is_best].iterrows():
        ax.plot(S, measured[i], color=INK, lw=1.3, zorder=4)
    if near.empty:
        text = f"none other within {NEAR_PCT:g} %"
    else:
        lo, hi = near.shape_rms_v.min(), near.shape_rms_v.max()
        text = f"{len(near)} within {NEAR_PCT:g} %: ΔV " + (f"{lo:.2f} V" if len(near) == 1 else f"{lo:.2f}–{hi:.2f} V")
    ax.set_title(f"τ = {tau:.3g} µs\n{text}", fontsize=6, pad=2, linespacing=1.15)
    ax.set_xlim(0, 1)
    ax.yaxis.set_major_locator(MaxNLocator(4))


def figure_shapes(d, shapes, folder):
    taus = sorted(d.tau_us.unique())
    fig = plt.figure(figsize=(WIDTH_IN, _figure_height(taus)))
    axes, a, b = _tau_grid(fig, taus, top=0.9)
    lims = [min(min(v.min() for v in shapes["measured"].values()), min(v.min() for v in shapes["linear"].values())),
            max(max(v.max() for v in shapes["measured"].values()), max(v.max() for v in shapes["linear"].values()))]
    pad = 0.05 * (lims[1] - lims[0])
    for i, (ax, tau) in enumerate(zip(axes, taus)):
        _shape_panel(ax, d[d.tau_us == tau], shapes, tau)
        ax.set_ylim(lims[0] - pad, lims[1] + pad)  # same V axis for every tau
        if i % COLUMNS == 0:
            ax.set_ylabel(r"$V_{\mathrm{P}}$ (V)")
        if i >= len(taus) - COLUMNS:
            ax.set_xlabel(r"$s = t/\tau$")

    others = d[d.meets_target & ~d.is_best]
    colors = tau_colors(taus)
    for tau, g in others.groupby("tau_us"):
        for near, mfc in ((True, colors[tau]), (False, "white")):
            s = g[g.near_optimal == near]
            a.plot(s.dW_vs_best_pct, s.shape_rms_v, "o", ms=3, mew=0.6, mec=colors[tau], mfc=mfc, ls="none")
    a.axvline(NEAR_PCT, color=INK2, lw=0.5, ls=(0, (1, 1.5)))
    a.set(xlabel=r"$W/W_{\mathrm{best}} - 1$ (%)", ylabel=r"RMS$_s$ $\Delta V_{\mathrm{P}}$ to the best (V)")
    a.set_xlim(left=-1)
    a.set_ylim(0, 1.3 * others.shape_rms_v.max())  # headroom for the note at the top
    amplitude = d.amplitude_v.iloc[0]
    a.secondary_yaxis("right", functions=(lambda v: 100 * v / amplitude, lambda p: p * amplitude / 100)).set_ylabel(
        f"% of the {amplitude:g} V amplitude", fontsize=6)
    a.text(0.02, 0.97, f"Shape repeatability (5 measurements\nof one candidate): "
                       f"{1e3 * d.shape_repeatability_v.median():.1f} mV RMS",
           transform=a.transAxes, ha="left", va="top", fontsize=5.5, color=INK2)
    a.legend(handles=[Line2D([], [], ls="none", marker="o", ms=3, mfc=colors[t], mec=colors[t], label=f"{t:.3g}")
                      for t in taus], title=r"$\tau$ (µs)", title_fontsize=6, ncol=int(np.ceil(len(taus) / 2)),
             loc="lower right", frameon=False, handletextpad=0.1, columnspacing=0.6, fontsize=5.5)
    letter(a, "a", -0.08)

    x = _jitter(others)
    for rep, r in others.groupby("rep"):
        color = repeat_color(rep)
        for near, mfc in ((True, color), (False, "white")):
            s = r[r.near_optimal == near]
            b.plot(x[s.index], s.shape_rms_v, "o", ms=2.8, mew=0.6, mec=color, mfc=mfc, ls="none", zorder=3)
    lin = d[d.is_best].sort_values("tau_us")
    b.plot(lin.tau_us, lin.best_to_linear_rms_v, color=INK, lw=0.8, marker="s", ms=2.8, mfc="white", mew=0.7,
           zorder=2)
    b.set_ylim(bottom=0)
    b.set_ylabel(r"RMS$_s$ $\Delta V_{\mathrm{P}}$ (V)")
    b.yaxis.set_label_coords(-0.065, 0.5)
    _tau_axis(b, taus)
    letter(b, "b", -0.08)

    _legend(fig, _repeat_handles(d) + [
        Line2D([], [], color=INK, lw=1.3, label="Best (lowest W meeting the U limit)"),
        Line2D([], [], color=OTHER_GREY, lw=0.8, label=f"Meets the limit, W > {NEAR_PCT:g} % above the best"),
        Line2D([], [], color=INK2, lw=0.7, ls=(0, (3, 2)), label="Linear rise (measured)"),
        Line2D([], [], ls="none", marker="o", ms=3, mfc=INK2, mec=INK2,
               label=f"Near-optimal (W ≤ best + {NEAR_PCT:g} %)  (a, b)"),
        Line2D([], [], ls="none", marker="o", ms=3, mfc="white", mec=INK2, label="Further from the best (a, b)"),
        Line2D([], [], color=INK, lw=0.8, marker="s", ms=2.8, mfc="white", label="Best vs linear rise (b)")])
    save(fig, "candidates_shapes", folder)
    plt.close(fig)


# ---------------------------------------------------------------- entry

def make(folder):
    """Both figures and their data; draws in the paper style only."""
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
    d.drop(columns=fixed).to_csv(folder / "candidates_spread_data.csv", index=False)
    pd.concat([pd.DataFrame({"tau_us": c.tau_us, "rep": c.rep, "candidate": c.candidate, "s": S,
                             "V_measured_v": shapes["measured"][i], "V_commanded_v": shapes["commanded"][i]})
               for i, c in d.iterrows()]).to_csv(folder / "candidates_shapes_curves.csv", index=False)
    table = d.groupby("tau_us").agg(n=("W_pJ", "size"), meet=("meets_target", "sum"),
                                    near=("near_optimal", "sum"), W_range_pct=("dW_vs_best_pct", "max"),
                                    noise_W_pct=("W_sd_pct", "median"),
                                    near_shape_rms_v=("shape_rms_v", lambda v: v[d.loc[v.index].near_optimal
                                                                                 & ~d.loc[v.index].is_best].median()),
                                    best_to_linear_rms_v=("best_to_linear_rms_v", "first"))
    print(table.round(3).to_string())
    figure_spread(d, folder)
    figure_shapes(d, shapes, folder)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Candidate performance and shapes, per rise time.")
    parser.add_argument("sweep_folder", type=Path)
    make(parser.parse_args().sweep_folder)
