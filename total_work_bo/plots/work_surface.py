"""Smooth surface: lowest Work against the rise time and the polarization switched.

    python -m total_work_bo.plots.work_surface <folder with the switching_cost_*.csv> [--out <folder>]

Starts from the lowest Work found at every measured rise time (switching_cost_bound.csv; 0 % = P held at
0 V, no Work). The surface is one smooth fit through all rise times: sqrt(Work), which may only grow with
the amount switched, with a penalty on its curvature along both axes. Between the measured rise times it is
interpolated in log(rise time) (monotone cubic). It is a guide between measurements, not a measured bound;
the points are measured shapes.

Writes work_surface.png/.pdf, work_surface_log.png/.pdf (the amount switched on a log axis, from 5 %), work_surface.csv (long table: rise_time_us, switched_pct, Work_pJ, measured_rise_time)
and work_surface_check.csv (per rise time: distance of the fit from the points, and the error when that rise time
is left out and predicted from the others).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from scipy.interpolate import PchipInterpolator
from scipy.optimize import lsq_linear

from .style import INK, INK2, ORANGE, STYLE, WIDTH_IN, letter, save

TOP = 0.995  # most switched on the surface; about the sweep's U limit at every rise time
LOG_FROM, LOG_TICKS = 0.05, [5, 10, 20, 50, 100]  # log axis: lowest switched fraction, ticks (%)
NODES = 36
LINES = {5: 3.8, 10: 3.8, 20: 2.0, 30: 1.45, 50: 1.05, 75: 0.76, 100: 0.53}  # equal-work lines (pJ): labelled at (us)
SMOOTH_SWITCHED, SMOOTH_TAU = 5.0, 0.5  # curvature penalties
WORK = LinearSegmentedColormap.from_list("work", ["#e6f0fb", "#8dbcee", "#257de0", "#0c2f5c"])


def _warp(s):
    """Finer towards 100 %, where the Work climbs steeply."""
    return -np.log(1.03 - np.asarray(s))


def _unwarp(v):
    return 1.03 - np.exp(-np.asarray(v))


def corners(bound: pd.DataFrame, linear_pj: float):
    b = bound.sort_values("switched")
    return np.r_[0.0, b["switched"]], np.r_[0.0, (b["Work_NORM"] * linear_pj).clip(lower=0.0)]


def fit(points: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth sqrt(Work) at every given rise time: log10(tau), warped switched nodes, values [tau, node]."""
    taus = sorted(points)
    x, v = np.log10(taus), np.linspace(_warp(0.0), _warp(TOP), NODES)
    target = np.array([np.sqrt(np.interp(_unwarp(v), *points[t])) for t in taus])
    n = len(taus)
    grow = np.tril(np.ones((NODES, NODES)))[:, 1:]  # value = sum of the steps before it; 0 at 0 %
    values = np.kron(np.eye(n), grow)
    second = np.diff(np.eye(NODES), 2, axis=0)
    rows, rhs = [values, SMOOTH_SWITCHED * np.kron(np.eye(n), second) @ values], [target.ravel(), np.zeros(n * (NODES - 2))]
    if n > 2:
        bend = np.zeros((n - 2, n))
        for i in range(n - 2):  # curvature on the log(tau) axis, scaled to the sweep's spacing
            a, b = (x[i + 1] - x[i]) / 0.28, (x[i + 2] - x[i + 1]) / 0.28
            bend[i, i:i + 3] = 2 / (a * (a + b)), -2 / (a * b), 2 / (b * (a + b))
        rows.append(np.sqrt(SMOOTH_TAU) * np.kron(bend, np.eye(NODES)) @ values)
        rhs.append(np.zeros((n - 2) * NODES))
    steps = lsq_linear(np.vstack(rows), np.concatenate(rhs), bounds=(0, np.inf)).x
    return x, v, (values @ steps).reshape(n, NODES)


def evaluate(model, tau, s) -> np.ndarray:
    """Work in pJ on the grid tau x s."""
    x, v, z = model
    along_s = PchipInterpolator(v, z, axis=1)(_warp(s))
    return PchipInterpolator(x, along_s, axis=0)(np.log10(tau)) ** 2


def check(points: dict, model) -> pd.DataFrame:
    taus, s, rows = sorted(points), np.linspace(0.1, TOP, 91), []
    for i, tau in enumerate(taus):
        measured = np.interp(s, *points[tau])
        row = {"rise_time_us": tau, "fit_rms_pJ": np.sqrt(np.mean((evaluate(model, [tau], s)[0] - measured) ** 2))}
        if 0 < i < len(taus) - 1:
            other = evaluate(fit({t: p for t, p in points.items() if t != tau}), [tau], s)[0]
            row["left_out_rms_pJ"] = np.sqrt(np.mean((other - measured) ** 2))
            row["left_out_mean_pJ"] = np.mean(other - measured)
        rows.append({**row, "mean_work_pJ": measured.mean()})
    return pd.DataFrame(rows)


def figure(points, model, out: Path, log_switched: bool = False):
    taus = np.array(sorted(points))
    tau, s = np.geomspace(taus[0], taus[-1], 121), np.r_[np.linspace(0, 0.9, 91), np.linspace(0.905, TOP, 19)]
    if log_switched:
        s = np.r_[np.geomspace(LOG_FROM, 0.9, 91), np.linspace(0.905, TOP, 19)]
    place = (lambda fraction: np.log10(100 * fraction)) if log_switched else (lambda fraction: 100 * fraction)
    work = evaluate(model, tau, s)
    norm = PowerNorm(0.6, vmin=0, vmax=work.max())
    fig = plt.figure(figsize=(WIDTH_IN, 3.3))
    ax = fig.add_axes([-0.01, 0.02, 0.56, 0.98], projection="3d", computed_zorder=False)
    lx, sx = np.meshgrid(np.log10(tau), place(s), indexing="ij")
    ax.plot_surface(lx, sx, work, facecolors=WORK(norm(work)), rstride=1, cstride=1, lw=0, antialiased=False,
                    shade=False, zorder=1, rasterized=True)
    for t in taus:
        ax.plot(np.full(s.size, np.log10(t)), place(s), evaluate(model, [t], s)[0], color=INK, lw=0.6, zorder=3)
        x, w = (a[1:] for a in points[t])
        shown = (x <= TOP) & (x >= s[0])
        ax.scatter(np.full(shown.sum(), np.log10(t)), place(x[shown]), w[shown], s=4, color=ORANGE,
                   lw=0, depthshade=False, zorder=4)
    ax.set_xticks(np.log10(taus), [f"{t:.3g}" for t in taus])
    ax.set(xlabel="Rise time τ (µs)", ylabel="Net switched by P (% of linear)", zlabel="Lowest work (pJ)",
           ylim=place(np.array([s[0], 1.0])), zlim=(0, 1.02 * work.max()))
    if log_switched:
        ax.set_yticks(np.log10(LOG_TICKS), [f"{p}" for p in LOG_TICKS])
    ax.view_init(elev=24, azim=-50)
    ax.set_box_aspect((1.15, 1.15, 0.85), zoom=0.88)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 0))
        axis._axinfo["grid"].update(color="#dddddd", linewidth=0.4)
    ax.tick_params(pad=-1)

    flat = fig.add_axes([0.64, 0.15, 0.27, 0.74])
    mesh = flat.pcolormesh(tau, 100 * s, work.T, cmap=WORK, norm=norm, shading="gouraud", rasterized=True)
    lines = flat.contour(tau, 100 * s, work.T, levels=list(LINES), colors=INK, linewidths=0.6)
    flat.set_xscale("log")
    for t in taus:
        flat.axvline(t, color=INK2, lw=0.4, ls=(0, (1, 2)))
    flat.set_xticks(taus, [f"{t:.3g}" for t in taus])
    flat.minorticks_off()
    flat.set(xlabel="Rise time τ (µs)", ylabel="Net switched by P (% of linear)", ylim=(100 * s[0], 100 * TOP))
    if log_switched:
        flat.set_yscale("log")
        flat.set_yticks(LOG_TICKS[:-1], [f"{p}" for p in LOG_TICKS[:-1]])
        flat.minorticks_off()
    flat.clabel(lines, fmt="%g", fontsize=5.5, inline_spacing=2, manual=[
        (t, np.interp(level, evaluate(model, [t], s)[0], 100 * s)) for level, t in LINES.items()])
    flat.set_title("Lines of equal work (pJ)", fontsize=6.5, pad=3)
    bar = fig.colorbar(mesh, cax=fig.add_axes([0.925, 0.15, 0.013, 0.74]))
    bar.set_label("Lowest work (pJ)")
    bar.outline.set_linewidth(0.5)
    handles = [plt.Line2D([], [], color=ORANGE, marker="o", ms=2.5, lw=0, label="Measured shapes on the bound"),
               plt.Line2D([], [], color=INK, lw=0.8, label="Fit at a measured rise time")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.03, 0.93), frameon=False)
    fig.text(0.02, 0.96, "a", fontsize=8, fontweight="bold", va="top")
    letter(flat, "b", -0.2)
    save(fig, "work_surface_log" if log_switched else "work_surface", out)
    plt.close(fig)
    if log_switched:
        return
    table = pd.DataFrame({"rise_time_us": np.repeat(tau, s.size), "switched_pct": np.tile(100 * s, tau.size),
                          "Work_pJ": work.ravel(), "measured_rise_time": False})
    exact = pd.concat([pd.DataFrame({"rise_time_us": t, "switched_pct": 100 * s, "Work_pJ": evaluate(model, [t], s)[0],
                                     "measured_rise_time": True}) for t in taus])
    keep = ~table["rise_time_us"].apply(lambda t: np.isclose(t, taus, rtol=1e-6).any())
    pd.concat([exact, table[keep]]).sort_values(["rise_time_us", "switched_pct"]).round(5).to_csv(
        out / "work_surface.csv", index=False)


def make(folder: Path, out: Path | None = None):
    folder, out = Path(folder), Path(out or folder)
    bound = pd.read_csv(folder / "switching_cost_bound.csv")
    linear = pd.read_csv(folder / "switching_cost_summary.csv").set_index("rise_time_us")["linear_work_pJ"]
    points = {t: corners(b, linear[t]) for t, b in bound[bound["direction"] == "up"].groupby("rise_time_us")}
    model = fit(points)
    table = check(points, model)
    table.to_csv(out / "work_surface_check.csv", index=False)
    print(table.round(2).to_string(index=False))
    with plt.rc_context(STYLE):
        figure(points, model, out)
        figure(points, model, out, log_switched=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smooth surface of the lowest Work: rise time x amount switched.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    make(args.folder, args.out)
