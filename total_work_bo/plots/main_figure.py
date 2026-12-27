"""Main-text figure: protocol landscape, cost of switching and work surface.

    python -m total_work_bo.plots.main_figure <sweep folder> --cost <folder with the switching_cost_*.csv>
        --test <run_landscape.py folder> [--taus 0.4 10] [--out <folder>] [--package <folder>]

  a, b  GP W/W_lin (landscape.py, voltage coordinates) at the two rise times on one common plane, PC1 x PC2,
        only where every Bernstein coefficient is within the BO's bounds (beyond them the GP extrapolates)
  c, d  GP U charge / the linear rise's on the same map (1: P switched as much as the linear
        rise), linear scale up to the 1.02 limit (white), logarithmic in the excess over 1 above it
  e     the waveform at a grid of points of that map; inset: the waveforms PC1 and PC2
  f, g  the landscape's prediction against the measured U charge and Work of the --test shapes, which it was not fitted to
        (without those in the grey, unreliable part; main_figure_test.csv has all of them)
  h, i  every measured shape and the lowest Work found, against the polarization switched (switching_cost.py)
  j     smooth surface of the lowest Work over all rise times (work_surface.py), those two highlighted
PC1, PC2: PCA of the best shape at every rise time and the linear rise (without the linear rise in it, that would lie
far off the plane). Origin: their mean. Percentages: explained variance, eigenvalue / sum of all eigenvalues
(main_figure_pca.csv).
SI figure map_waveforms: panel e larger, and steps along PC1 and PC2.
Writes main_figure.png/.pdf, map_waveforms.png/.pdf and main_figure_test.csv into --out (default: the --cost folder).
--package: also the plotted data, one CSV per panel, with a script that draws the figure from them alone
(main_figure_package.py).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import FuncNorm
from matplotlib.lines import Line2D

from . import landscape as ls, main_figure_package, work_surface as ws
from .style import INK, INK2, ORANGE, STYLE, WIDTH_IN, save

TAU_COLORS = ("#8a5cc9", "#2f9e6e")  # short, long
HEIGHT_IN = 7.2
U_LOW, U_HIGH = 0.98, 5.0  # colour range of c, d


def _u_forward(u):
    """0 to 0.5: linear up to the U limit; 0.5 to 1: logarithmic in U - 1 above it (0.4 us goes up to 5)."""
    u, d = np.asarray(u, float), ls.U_LIMIT - 1
    high = np.log(np.maximum(u - 1, d) / d) / np.log((U_HIGH - 1) / d)
    return np.where(u <= ls.U_LIMIT, 0.5 * (u - U_LOW) / (ls.U_LIMIT - U_LOW), 0.5 + 0.5 * high)


def _u_inverse(x):
    x, d = np.asarray(x, float), ls.U_LIMIT - 1
    return np.where(x <= 0.5, U_LOW + 2 * x * (ls.U_LIMIT - U_LOW), 1 + d * ((U_HIGH - 1) / d) ** (2 * np.maximum(x, 0.5) - 1))


U_NORM = FuncNorm((_u_forward, _u_inverse), vmin=U_LOW, vmax=U_HIGH)  # blue within the limit, white at it, red above
STAR = dict(marker="*", ms=8, color="white", mec=INK, mew=0.6, ls="none")
LINEAR = dict(marker="s", ms=4, color=ORANGE, mec="white", mew=0.5, ls="none")


def pca_plane(shapes, linear, with_linear=True):
    """Mean, PC1 and PC2 (rows), and every component's explained variance (%) of shapes (and the linear rise)."""
    data = np.vstack([shapes, linear]) if with_linear else shapes
    mean = data.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov((data - mean).T))
    P = vectors[:, ::-1].T[:2]
    P[0] *= -np.sign((linear - mean) @ P[0])  # linear rise on the left
    P[1] *= np.sign(P[1][0])  # PC2 > 0: more voltage at the start
    return mean, P, 100 * values[::-1] / values.sum()


def draw_map(ax, gps, origin, P, linear, star, lims, box, names, q="W"):
    G1, G2 = np.meshgrid(np.linspace(*lims[0], 141), np.linspace(*lims[1], 141))
    X = origin + G1.reshape(-1, 1) * P[0] + G2.reshape(-1, 1) * P[1]
    W, sd, U = (v.reshape(G1.shape) for v in ls.predict(gps, X))
    C = ls.controls_of(X)
    outside = np.maximum(C - box[1], box[0] - C).max(axis=1).reshape(G1.shape)
    if q == "W":
        im = ax.pcolormesh(G1, G2, np.clip(W, 0, 1.2), cmap="viridis_r", norm=ls.W_NORM, shading="auto", rasterized=True)
        ax.contour(G1, G2, W, levels=[0.1, 0.2, 0.3, 0.5, 0.75, 1.0], colors="white", linewidths=0.35)
    else:
        im = ax.pcolormesh(G1, G2, U, cmap="RdBu_r", norm=U_NORM, shading="auto", rasterized=True)
        inside = outside <= 0
        print(f"U ratio on the searched part of the map: {U[inside].min():.3f} to {U[inside].max():.2f}; "
              f"{100 * (U[inside] <= ls.U_LIMIT).mean():.0f} % within the limit")
    ax.contourf(G1, G2, sd, levels=[ls.SD_UNRELIABLE, 1e9], colors="#d9d9d9", alpha=0.92)
    ax.contourf(G1, G2, outside, levels=[1e-6, 1e9], colors="white", zorder=2.2)  # no shape there was ever allowed
    ax.contour(G1, G2, outside, levels=[1e-6], colors=INK2, linewidths=0.6, zorder=4)
    ax.plot(*linear, zorder=6, **LINEAR)
    ax.plot(*star, zorder=7, **STAR)
    ax.set(xlim=lims[0], ylim=lims[1], xlabel=names[0], xticks=[-2, -1, 0, 1], yticks=[-1, -0.5, 0, 0.5, 1])
    ax.set(xlim=lims[0], ylim=lims[1])
    ax.set_axisbelow(False)
    return im


def draw_cost(ax, shapes, bound, star, color):
    d = shapes[shapes["switched"] > -0.05]
    ax.scatter(100 * d["switched"], d["Work_NORM"], s=2.5, c=color, lw=0, alpha=0.3, rasterized=True)
    b = bound[bound["direction"] == "up"].sort_values("switched")
    ax.step([0, *100 * b["switched"]], [0, *b["Work_NORM"]], where="pre", color=INK, lw=1, zorder=4)
    ax.plot(100, 1, zorder=5, **LINEAR)
    ax.plot(*star, zorder=6, **STAR)
    ax.set(xlim=(-4, 107), ylim=(-0.05, 1.25), xlabel="Net switched by P (% of linear)")


def draw_surface(ax, points, model, taus, stars):
    every = np.array(sorted(points))
    tau, s = np.geomspace(every[0], every[-1], 121), np.r_[np.linspace(0, 0.9, 91), np.linspace(0.905, ws.TOP, 19)]
    work = ws.evaluate(model, tau, s)
    norm = ws.PowerNorm(0.6, vmin=0, vmax=work.max())
    lx, sx = np.meshgrid(np.log10(tau), 100 * s, indexing="ij")
    ax.plot_surface(lx, sx, work, facecolors=ws.WORK(norm(work)), rstride=1, cstride=1, lw=0, antialiased=False,
                    shade=False, zorder=1, rasterized=True)
    for t in every:
        color = dict(zip(taus, TAU_COLORS)).get(t)
        ax.plot(np.full(s.size, np.log10(t)), 100 * s, ws.evaluate(model, [t], s)[0], zorder=3,
                color=color or INK, lw=1.6 if color else 0.45)
        x, w = (a[1:] for a in points[t])
        shown = x <= ws.TOP
        ax.scatter(np.full(shown.sum(), np.log10(t)), 100 * x[shown], w[shown], s=5 if color else 2.5,
                   color=color or INK2, lw=0, depthshade=False, zorder=4)
    ax.set_xticks(np.log10(every), [f"{t:.3g}" for t in every])
    ax.set(xlabel="Rise time τ (µs)", ylabel="Net switched by P (% of linear)", zlabel="Lowest work (pJ)",
           ylim=(0, 100), zlim=(0, 1.02 * work.max()))
    ax.view_init(elev=24, azim=-50)
    ax.set_box_aspect((1.15, 1.15, 0.9), zoom=0.86)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 0))
        axis._axinfo["grid"].update(color="#dddddd", linewidth=0.4)
    ax.tick_params(pad=-2)
    ax.xaxis.labelpad = ax.yaxis.labelpad = ax.zaxis.labelpad = -3


AXIS_LINES = (dict(color=INK, lw=1.1), dict(color="#257de0", lw=1.1, ls=(0, (4, 1.5))))  # PC1, PC2


def draw_basis(ax, P):
    """The waveforms of PC1 and PC2: the voltage added per 1 V along each axis of the map (small inset)."""
    s = np.linspace(0, 1, 201)
    for i, (line, x, y) in enumerate(zip(AXIS_LINES, (0.3, 0.3), (-0.62, 0.42))):
        ax.plot(s, ls.shape_curve(P[i], s), **line)
        ax.text(x, y, f"PC{i + 1}", fontsize=5.5, color=line["color"], ha="left", va="center")
    ax.axhline(0, color=INK2, lw=0.3)
    ax.set(xlim=(0, 1), ylim=(-0.85, 0.85), xticks=[0, 1], yticks=[-0.5, 0, 0.5])
    ax.set_xticklabels(["0", "1"])
    ax.set_yticklabels(["−0.5", "0", "0.5"])
    ax.set_xlabel(r"$t/\tau$", fontsize=5.8, labelpad=-5)
    ax.set_ylabel(r"$\Delta V_{\mathrm{P}}$ (V per 1 V)", fontsize=5.8, labelpad=0)
    ax.tick_params(labelsize=5.5, length=1.8, pad=1.5)


def draw_steps(axes, origin, P, linear):
    s = np.linspace(0, 1, 201)
    for i, (ax, steps) in enumerate(zip(axes, ((-1.6, -0.8, 0, 0.5, 1.0), (-0.7, -0.35, 0, 0.35, 0.7)))):
        ax.plot(s, ls.shape_curve(linear, s), color=ORANGE, lw=0.9)
        for step, shade in zip(steps, np.linspace(0.3, 0.95, len(steps))):
            ax.plot(s, ls.shape_curve(origin + step * P[i], s), color=matplotlib.colormaps["Blues"](shade), lw=1,
                    label=(f"{step:+g} V" if step else "0 (mean)").replace("-", "−"))
        ax.axhline(0, color=INK2, lw=0.3)
        ax.set(xlim=(0, 1), ylim=(-1.0, 2.6), xlabel=r"$t/\tau$", ylabel=r"$V_{\mathrm{P}}$ (V)")
        ax.legend(title=f"Mean + PC{i + 1}", title_fontsize=6, fontsize=5.5, frameon=False, loc="upper left",
                  handlelength=1.4, borderaxespad=0.3, labelspacing=0.15, ncol=2, columnspacing=1)


def draw_waveforms(ax, taus, origin, P, linear, linear_at, at, lims, box, names):
    """The waveform (black) at a grid of points of the searched part of the map, each with the linear rise (orange)."""
    G1, G2 = np.meshgrid(np.linspace(*lims[0], 281), np.linspace(*lims[1], 281))
    C = ls.controls_of(origin + G1.reshape(-1, 1) * P[0] + G2.reshape(-1, 1) * P[1])
    outside = np.maximum(C - box[1], box[0] - C).max(axis=1).reshape(G1.shape)
    ax.contourf(G1, G2, outside, levels=[-1e9, 1e-6], colors="#f3f3f3")
    ax.contour(G1, G2, outside, levels=[1e-6], colors=INK2, linewidths=0.6)
    s = np.linspace(0, 1, 101)
    wide, high = 0.36, 0.2  # size of one small waveform on the map (V)
    for b1 in np.arange(-2.5, 2.51, 0.5):
        for b2 in np.arange(-1.5, 1.51, 0.3):
            shape = origin + b1 * P[0] + b2 * P[1]
            c = ls.controls_of(shape[None])[0]
            if (c < box[0]).any() or (c > box[1]).any():
                continue
            x = b1 + wide * (s - 0.5)
            level = lambda v: b2 + high * (np.asarray(v) - 0.6) / 3.2  # -1.0 to 2.2 V over the height
            ax.plot(x[[0, -1]], level([0, 0]), color="#bbbbbb", lw=0.4, zorder=3)
            ax.plot(x, level(ls.shape_curve(linear, s)), color=ORANGE, lw=0.5, alpha=0.7, zorder=3)
            ax.plot(x, level(ls.shape_curve(shape, s)), color=INK, lw=0.9, zorder=4)
    ax.plot(*linear_at, zorder=6, **LINEAR)
    for tau, b, color in zip(taus, at, TAU_COLORS):
        ax.plot(*b, zorder=6, **{**STAR, "color": color})
    ax.legend(handles=[Line2D([], [], color=INK, lw=0.9, label="Waveform at that point"),
                       Line2D([], [], color=ORANGE, lw=0.8, label="Linear rise"),
                       *(Line2D([], [], label=f"Best shape, {tau:g} µs", **{**STAR, "color": color, "ms": 7})
                         for tau, color in zip(taus, TAU_COLORS))],
              frameon=False, loc="upper left", fontsize=5.8, borderaxespad=0.4, labelspacing=0.3, handlelength=1.4)
    ax.set(xlabel=names[0], ylabel=names[1], xticks=[-2, -1, 0, 1], yticks=[-1, -0.5, 0, 0.5, 1])
    ax.set(xlim=lims[0], ylim=lims[1])


def atlas(taus, origin, P, linear, linear_at, at, lims, box, names, out: Path, suffix=""):
    """SI: the waveform at a grid of points of the map, and the steps along each axis."""
    fig = plt.figure(figsize=(WIDTH_IN, 3.6))
    draw_waveforms(fig.add_axes([0.06, 0.12, 0.58, 0.83]), taus, origin, P, linear, linear_at, at, lims, box, names)
    steps = [fig.add_axes([0.715, y, 0.27, 0.35]) for y in (0.6, 0.12)]
    draw_steps(steps, origin, P, linear)
    for text, x, y in (("a", 0.012, 0.98), ("b", 0.672, 0.98), ("c", 0.672, 0.5)):
        fig.text(x, y, text, fontsize=8, fontweight="bold", va="top")
    save(fig, f"map_waveforms{suffix}", out)
    plt.close(fig)


def blind(test: Path, fits, taus) -> pd.DataFrame:
    """Predicted and measured Work and U ratio of every shape of a run_landscape.py folder at the given rise times."""
    parts = []
    for run in sorted(p for p in Path(test).iterdir() if p.is_dir()):
        config, history = next(run.glob("run_config_*.json"), None), next(run.glob("bo_history_*.csv"), None)
        if config is None or history is None:
            continue
        tau = round(json.loads(config.read_text())["waveform"]["rise_time_s"] * 1e6, 2)
        if tau not in taus:
            continue
        d = pd.read_csv(history)
        d = d[d["phase"] == "exploration"]
        W, sd, U = ls.predict(fits[tau], np.array([ls.nodes(c, ls.BASIS) for c in d[ls.VCOLS].to_numpy(float)]))
        parts.append(d[ls.VCOLS + ["Work_NORM", "U_charge_NORM"]].assign(
            rise_time_us=tau, W_predicted=W, U_predicted=U, reliable=sd <= ls.SD_UNRELIABLE))
    return pd.concat(parts, ignore_index=True)


def draw_test(ax, table, taus, q):
    """Predicted against measured U charge (q "U", log axes) or Work ("W"), over the linear rise's; the same shapes for both."""
    column, prediction = {"W": ("Work_NORM", "W_predicted"), "U": ("U_charge_NORM", "U_predicted")}[q]
    low, high = {"W": (-0.05, 1.25), "U": (0.8, 10.5)}[q]
    ax.plot([low, high], [low, high], color=INK, lw=0.6, zorder=1)
    for tau, color, y in zip(taus, TAU_COLORS, (0.95, 0.85)):
        d = table[(table["rise_time_us"] == tau) & table["reliable"] & (table["Work_NORM"] < 1.2)]
        off = (d[prediction] - d[column]).abs() / (d[column] if q == "U" else 1)
        text = f"±{100 * off.median():.1f} %" if q == "U" else f"±{off.median():.2f}"
        ax.scatter(d[column], d[prediction], s=3.5, c=color, lw=0, alpha=0.6, zorder=2, rasterized=True)
        ax.text(0.05, y, f"{tau:g} µs: {text}", transform=ax.transAxes, fontsize=5.8, color=color, va="top")
        print(f"test {q} {tau:g} us: {len(d)} shapes, median error {off.median():.4f}, 90 % within {off.quantile(0.9):.4f}; "
              f"{((d[[column, prediction]] > high) | (d[[column, prediction]] < low)).any(axis=1).sum()} beyond the axes; "
              f"U limit called right {100 * ((d['U_predicted'] <= ls.U_LIMIT) == (d['U_charge_NORM'] <= ls.U_LIMIT)).mean():.0f} %")
    name = r"$W/W_{\mathrm{lin}}$" if q == "W" else r"$Q_{\mathrm{U}}/Q_{\mathrm{U,lin}}$"
    if q == "U":
        ax.set(xscale="log", yscale="log")
    ticks = [0, 0.5, 1] if q == "W" else [1, 2, 4, 8]
    ax.set(xlim=(low, high), ylim=(low, high), aspect="equal", xlabel=f"Measured {name}")
    ax.set_ylabel(f"Predicted {name}", labelpad=1)
    ax.minorticks_off()
    ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
    ax.set_yticks(ticks, [f"{v:g}" for v in ticks])


def make(sweep: Path, cost: Path, test: Path, taus=(0.4, 10.0), out: Path | None = None,
         all_best: bool = False, package: Path | None = None):
    suffix = "_fig3pca" if all_best else ""
    cost, out = Path(cost), Path(out or cost)
    out.mkdir(parents=True, exist_ok=True)
    data = ls.setup(sweep)
    if data is None:
        raise SystemExit("the landscape needs a 'pu' sweep over rise time only")
    _, best, fits = data
    every = list(fits)
    linear, stars = ls.AMP * ls.NODES, np.array([ls.plane(best, tau, None) for tau in every])
    if all_best:  # the PCA of landscape.py's fig2 and fig3; the linear rise is then only projected onto the plane
        origin, P, explained = pca_plane(best[best.meets][ls.XCOLS].to_numpy(float), linear, with_linear=False)
    else:
        origin, P, explained = pca_plane(stars, linear)
    at, linear_at = (stars - origin) @ P.T, (linear - origin) @ P.T
    axis_names = [f"PC{i + 1} (V), {explained[i]:.0f} %" for i in range(2)]
    print("explained variance (%):", explained.round(1))
    pd.DataFrame({"component": [f"PC{i + 1}" for i in range(len(explained))], "explained_variance_pct": explained}
                 ).to_csv(out / f"main_figure_pca{suffix}.csv", index=False)
    corners = np.vstack([linear_at, at])
    lims = [(corners[:, i].min(), corners[:, i].max()) for i in range(2)]
    box = ls._search_box()
    G1, G2 = (g.reshape(-1, 1) for g in np.meshgrid(*(np.linspace(low - 2.5, high + 2.5, 801) for low, high in lims)))
    C = ls.controls_of(origin + G1 * P[0] + G2 * P[1])
    inside = ((C >= box[0]) & (C <= box[1])).all(axis=1)
    lims = [(g[inside].min() - 0.08, g[inside].max() + 0.08) for g in (G1, G2)]  # the searched part of the plane
    lims = [(min(low, linear_at[i] - 0.15), max(high, linear_at[i] + 0.15)) for i, (low, high) in enumerate(lims)]
    for name, x in [("linear", linear), *((f"best {tau:g} us", stars[every.index(tau)]) for tau in taus)]:
        flat = origin + ((x - origin) @ P.T) @ P
        values = "; ".join(f"{tau:g} us W {w[0]:.3f} U {u[0]:.3f}" for tau in taus
                           for w, _, u in [ls.predict(fits[tau], flat[None])])
        print(f"{name}: {np.round((x - origin) @ P.T, 2)}, {np.sqrt(((x - flat) ** 2).mean()):.3f} V off the plane; map {values}")
    table = blind(test, fits, taus)
    table.to_csv(out / "main_figure_test.csv", index=False)

    shapes, bound = (pd.read_csv(cost / f"switching_cost_{name}.csv") for name in ("shapes", "bound"))
    summary = pd.read_csv(cost / "switching_cost_summary.csv").set_index("rise_time_us")
    points = {t: ws.corners(b, summary.loc[t, "linear_work_pJ"])
              for t, b in bound[bound["direction"] == "up"].groupby("rise_time_us")}
    model = ws.fit(points)
    if package:
        main_figure_package.write(package, {"Sweep (landscape model, best shapes)": sweep, "Test shapes (f, g)": test,
                                            "Cost of switching (h-j)": cost}, taus, fits, best, origin, P, explained, linear,
                                  linear_at, stars, at, every, lims, box, table, shapes, bound, summary, points, model)

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN))
        def add(x, y, w, h, **kw):  # x, w: fraction of the width; y, h: inches
            return fig.add_axes([x, y / HEIGHT_IN, w, h / HEIGHT_IN], **kw)
        left, right, width, tall, top, middle = (0.06, 0.277), (0.575, 0.8), 0.17, 1.55, 5.43, 3.4
        side = 1.35  # the four small panels on the right
        maps, charges = ([add(x, y, width, tall) for x in left] for y in (top, middle))
        waveforms = add(left[0], 0.37, left[1] + width - left[0], 2.48)
        tests = [add(x, 5.63, side / WIDTH_IN, side) for x in (right[0] - 0.012, right[1])]  # room for g's label
        costs = [add(x, 3.63, side / WIDTH_IN, side) for x in right]
        surface = add(0.5, 0.0, 0.49, 3.45, projection="3d", computed_zorder=False)
        surface.patch.set_visible(False)  # it reaches over the labels of h and i
        for i, tau in enumerate(taus):
            b = ls.best_of(best, tau).iloc[0]
            im = draw_map(maps[i], fits[tau], origin, P, linear_at, at[every.index(tau)], lims, box, axis_names)
            shape = stars[every.index(tau)]
            u_im = draw_map(charges[i], fits[tau], origin, P, linear_at, at[every.index(tau)], lims, box, axis_names, "U")
            c = ls.controls_of(shape[None])[0]
            print(f"{tau:g} us best shape, Bernstein coefficients: {c.round(3)}; model W, U: "
                  f"{[round(float(v[0]), 4) for v in ls.predict(fits[tau], shape[None])[::2]]}")
            zero = summary.loc[tau, "U_0V_over_linear"]
            draw_cost(costs[i], shapes[shapes["rise_time_us"] == tau], bound[bound["rise_time_us"] == tau],
                      (100 * (zero - b.U) / (zero - 1), b.W), TAU_COLORS[i])
            for ax in (maps[i], costs[i]):
                ax.set_title(f"τ = {tau:g} µs", fontsize=7.5, color=TAU_COLORS[i], fontweight="bold", pad=4)
            print(f"{tau:g} us: best W/W_lin {b.W:.3f}, U ratio {b.U:.4f}, switched {100 * (zero - b.U) / (zero - 1):.1f} %")
        charges[0].set_ylabel(axis_names[1])
        for ax in (maps[1], charges[1], costs[1]):
            ax.tick_params(labelleft=False)
        maps[0].set_ylabel(axis_names[1])
        costs[0].set_ylabel(r"$W/W_{\mathrm{lin}}$")
        bar = fig.colorbar(im, cax=add(0.455, top, 0.011, tall), extend="max")
        near = fig.colorbar(u_im, cax=add(0.455, middle, 0.011, tall), extend="both", ticks=[0.98, 1.0, 1.02, 1.1, 1.5, 3, 5])
        near.ax.minorticks_off()
        near.ax.set_yticklabels(["0.98", "1.00", "1.02", "1.1", "1.5", "3", "5"])
        near.set_label(r"$Q_{\mathrm{U}}/Q_{\mathrm{U,lin}}$", labelpad=3)
        near.outline.set_linewidth(0.5)
        bar.set_label(r"$W/W_{\mathrm{lin}}$", labelpad=1)
        bar.outline.set_linewidth(0.5)
        draw_surface(surface, points, model, taus, stars)
        chosen = [every.index(tau) for tau in taus]
        roomy = [lims[0], (lims[1][0], lims[1][1] + 0.2)]  # room for the inset
        draw_waveforms(waveforms, taus, origin, P, linear, linear_at, at[chosen], roomy, box, axis_names)
        draw_basis(waveforms.inset_axes([0.735, 0.765, 0.245, 0.215]), P)
        for ax, q in zip(tests, "UW"):
            draw_test(ax, table, taus, q)
        handles = [Line2D([], [], label="Linear rise" + (" (a, b: projected)" if all_best else ""), **LINEAR), Line2D([], [], label="Best shape (a–e: projected)", **STAR),
                   Line2D([], [], color=INK, lw=1, label="Lowest work found"),
                   Line2D([], [], color=INK2, lw=0.6, label="Edge of the search range")]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.815, 3.2 / HEIGHT_IN), frameon=False, fontsize=5.8,
                   handlelength=1.6, labelspacing=0.5, borderaxespad=0)
        for text, x, y in (("a", 0.012, 7.14), ("b", 0.238, 7.14), ("c", 0.012, 5.05), ("d", 0.238, 5.05), ("e", 0.012, 2.96),
                           ("f", 0.522, 7.14), ("g", 0.765, 7.14), ("h", 0.522, 5.14), ("i", 0.765, 5.14), ("j", 0.522, 3.2)):
            fig.text(x, y / HEIGHT_IN, text, fontsize=8, fontweight="bold", va="top")
        save(fig, f"main_figure{suffix}", out)
        plt.close(fig)
        atlas(taus, origin, P, linear, linear_at, at[chosen], lims, box, axis_names, out, suffix)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Main-text figure: landscape, cost of switching, work surface.")
    parser.add_argument("sweep", type=Path)
    parser.add_argument("--cost", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--taus", type=float, nargs=2, default=(0.4, 10.0))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--all-best", action="store_true",
                        help="PCA of every run's best shape that met the U limit, without the linear rise (as in fig3 of "
                             "landscape.py), centred on their mean; files get _fig3pca")
    parser.add_argument("--package", type=Path, help="folder for the plotted data and a script that needs nothing else")
    args = parser.parse_args()
    make(args.sweep, args.cost, args.test, tuple(args.taus), args.out, args.all_best, args.package)
