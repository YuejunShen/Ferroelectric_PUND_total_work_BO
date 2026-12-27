"""Main figure: protocol landscape, waveforms, model check, cost of switching and work surface.

    python plot_main_figure.py

Reads only the CSV files in data/ next to this script and writes main_figure.png and main_figure.pdf next to it.
Needs numpy, pandas and matplotlib. README.md describes every panel and data file.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import FuncNorm, LinearSegmentedColormap, Normalize, PowerNorm
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------- settings
WIDTH_IN, HEIGHT_IN = 183 / 25.4, 7.2  # journal double-column width
TAUS = (0.4, 10.0)  # rise times (us) of panels a-d and f-i
TAU_COLORS = dict(zip(TAUS, ("#8a5cc9", "#2f9e6e")))
INK, INK2, ORANGE, BLUE = "#191919", "#666666", "#f47230", "#257de0"
QU_LIMIT = 1.02  # fully switched: Q_U at most this times the linear rise's
QU_LOW, QU_HIGH = 0.98, 5.0  # colour range of c, d
SD_UNRELIABLE = 0.35  # model sd above which the maps are greyed
W_LABEL, QU_LABEL = r"$W/W_{\mathrm{lin}}$", r"$Q_{\mathrm{U}}/Q_{\mathrm{U,lin}}$"
STAR = dict(marker="*", ms=8, color="white", mec=INK, mew=0.6, ls="none")
LINEAR = dict(marker="s", ms=4, color=ORANGE, mec="white", mew=0.5, ls="none")
WORK_COLORS = LinearSegmentedColormap.from_list("work", ["#e6f0fb", "#8dbcee", "#257de0", "#0c2f5c"])
STYLE = {
    "font.family": "Arial", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "legend.fontsize": 6, "axes.linewidth": 0.5, "axes.labelpad": 2,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.4,
    "ytick.minor.size": 1.4, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "pdf.fonttype": 42}


def read(name):
    return pd.read_csv(HERE / "data" / f"{name}.csv")


# ---------------------------------------------------------------- colour scale of c, d
def qu_forward(q):
    """0 to 0.5: linear up to the limit; 0.5 to 1: logarithmic in Q - 1 above it."""
    q, d = np.asarray(q, float), QU_LIMIT - 1
    high = np.log(np.maximum(q - 1, d) / d) / np.log((QU_HIGH - 1) / d)
    return np.where(q <= QU_LIMIT, 0.5 * (q - QU_LOW) / (QU_LIMIT - QU_LOW), 0.5 + 0.5 * high)


def qu_inverse(x):
    x, d = np.asarray(x, float), QU_LIMIT - 1
    return np.where(x <= 0.5, QU_LOW + 2 * x * (QU_LIMIT - QU_LOW), 1 + d * ((QU_HIGH - 1) / d) ** (2 * np.maximum(x, 0.5) - 1))


# ---------------------------------------------------------------- panels
def map_grid(maps):
    """PC1, PC2 and distance beyond the search range as 2D arrays, and a function doing the same for any column."""
    shape = (maps["PC2_V"].nunique(), maps["PC1_V"].nunique())
    grid = lambda column: maps[column].to_numpy().reshape(shape)
    return grid("PC1_V"), grid("PC2_V"), grid("beyond_search_range_V"), grid


def draw_map(ax, maps, markers, tau, quantity, names):
    """a-d: W or Q_U over the linear rise's; blank outside the search range."""
    x, y, beyond, grid = map_grid(maps)
    if quantity == "W":
        w = grid(f"W_over_Wlin_{tau:g}us")
        image = ax.pcolormesh(x, y, np.clip(w, 0, 1.2), cmap="viridis_r", norm=Normalize(0, 1.2), shading="auto", rasterized=True)
        ax.contour(x, y, w, levels=[0.1, 0.2, 0.3, 0.5, 0.75, 1.0], colors="white", linewidths=0.35)
    else:
        image = ax.pcolormesh(x, y, grid(f"QU_over_QUlin_{tau:g}us"), cmap="RdBu_r", shading="auto", rasterized=True,
                              norm=FuncNorm((qu_forward, qu_inverse), vmin=QU_LOW, vmax=QU_HIGH))
    sd = grid(f"model_sd_{tau:g}us")
    if sd.max() > SD_UNRELIABLE:
        ax.contourf(x, y, sd, levels=[SD_UNRELIABLE, 1e9], colors="#d9d9d9", alpha=0.92)
    ax.contourf(x, y, beyond, levels=[1e-6, 1e9], colors="white", zorder=2.2)
    ax.contour(x, y, beyond, levels=[1e-6], colors=INK2, linewidths=0.6, zorder=4)
    linear, best = markers[markers["shape"] == "linear rise"], markers[markers["rise_time_us"] == tau]
    ax.plot(linear["PC1_V"], linear["PC2_V"], zorder=6, **LINEAR)
    ax.plot(best["PC1_V"], best["PC2_V"], zorder=7, **STAR)
    ax.set(xlabel=names[0], xticks=[-2, -1, 0, 1], yticks=[-1, -0.5, 0, 0.5, 1])
    ax.set(xlim=(x.min(), x.max()), ylim=(y.min(), y.max()))
    ax.set_axisbelow(False)
    return image


def draw_waveforms(ax, maps, waveforms, markers, names):
    """e: the waveform (black) at a grid of points of the map, each with the linear rise (orange)."""
    x, y, beyond, _ = map_grid(maps)
    ax.contourf(x, y, beyond, levels=[-1e9, 1e-6], colors="#f3f3f3")
    ax.contour(x, y, beyond, levels=[1e-6], colors=INK2, linewidths=0.6)
    wide, high = 0.36, 0.2  # size of one small waveform on the map (V)
    for (pc1, pc2), d in waveforms.groupby(["PC1_V", "PC2_V"]):
        t = pc1 + wide * (d["t_over_tau"].to_numpy() - 0.5)
        level = lambda v: pc2 + high * (np.asarray(v) - 0.6) / 3.2  # -1.0 to 2.2 V over the height
        ax.plot(t[[0, -1]], level([0, 0]), color="#bbbbbb", lw=0.4, zorder=3)
        ax.plot(t, level(d["V_P_linear"]), color=ORANGE, lw=0.5, alpha=0.7, zorder=3)
        ax.plot(t, level(d["V_P"]), color=INK, lw=0.9, zorder=4)
    linear = markers[markers["shape"] == "linear rise"]
    ax.plot(linear["PC1_V"], linear["PC2_V"], zorder=6, **LINEAR)
    for tau, color in TAU_COLORS.items():
        best = markers[markers["rise_time_us"] == tau]
        ax.plot(best["PC1_V"], best["PC2_V"], zorder=6, **{**STAR, "color": color})
    ax.legend(handles=[Line2D([], [], color=INK, lw=0.9, label="Waveform at that point"),
                       Line2D([], [], color=ORANGE, lw=0.8, label="Linear rise"),
                       *(Line2D([], [], label=f"Best shape, {tau:g} µs", **{**STAR, "color": color, "ms": 7})
                         for tau, color in TAU_COLORS.items())],
              frameon=False, loc="upper left", fontsize=5.8, borderaxespad=0.4, labelspacing=0.3, handlelength=1.4)
    ax.set(xlabel=names[0], ylabel=names[1], xticks=[-2, -1, 0, 1], yticks=[-1, -0.5, 0, 0.5, 1])
    ax.set(xlim=(x.min(), x.max()), ylim=(y.min(), y.max() + 0.2))  # room for the inset


def draw_components(ax, curves):
    """Inset of e: the voltage added per 1 V along PC1 and PC2."""
    for name, y, line in (("PC1", -0.62, dict(color=INK, lw=1.1)), ("PC2", 0.42, dict(color=BLUE, lw=1.1, ls=(0, (4, 1.5))))):
        ax.plot(curves["t_over_tau"], curves[name], **line)
        ax.text(0.3, y, name, fontsize=5.5, color=line["color"], ha="left", va="center")
    ax.axhline(0, color=INK2, lw=0.3)
    ax.set(xlim=(0, 1), ylim=(-0.85, 0.85))
    ax.set_xticks([0, 1], ["0", "1"])
    ax.set_yticks([-0.5, 0, 0.5], ["−0.5", "0", "0.5"])
    ax.set_xlabel(r"$t/\tau$", fontsize=5.8, labelpad=-5)
    ax.set_ylabel(r"$\Delta V_{\mathrm{P}}$ (V per 1 V)", fontsize=5.8, labelpad=0)
    ax.tick_params(labelsize=5.5, length=1.8, pad=1.5)


def draw_test(ax, test, quantity):
    """f, g: predicted against measured Q_U (log axes) or W of shapes the model was not fitted to; median error."""
    low, high, ticks, name = {"W": (-0.05, 1.25, [0, 0.5, 1], W_LABEL), "QU": (0.8, 10.5, [1, 2, 4, 8], QU_LABEL)}[quantity]
    ax.plot([low, high], [low, high], color=INK, lw=0.6, zorder=1)
    for (tau, color), y in zip(TAU_COLORS.items(), (0.95, 0.85)):
        d = test[(test["rise_time_us"] == tau) & test["shown"]]
        measured, predicted = d[f"{quantity}_measured"], d[f"{quantity}_predicted"]
        error = (predicted - measured).abs()
        text = f"±{error.median():.2f}" if quantity == "W" else f"±{100 * (error / measured).median():.1f} %"
        ax.scatter(measured, predicted, s=3.5, c=color, lw=0, alpha=0.6, zorder=2, rasterized=True)
        ax.text(0.05, y, f"{tau:g} µs: {text}", transform=ax.transAxes, fontsize=5.8, color=color, va="top")
    if quantity == "QU":
        ax.set(xscale="log", yscale="log")
    ax.set(xlim=(low, high), ylim=(low, high), aspect="equal", xlabel=f"Measured {name}")
    ax.set_ylabel(f"Predicted {name}", labelpad=1)
    ax.minorticks_off()
    ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
    ax.set_yticks(ticks, [f"{v:g}" for v in ticks])


def draw_cost(ax, shapes, lowest, markers, tau):
    """h, i: every measured shape and the lowest work found, against the net polarization switched."""
    d, low = shapes[shapes["rise_time_us"] == tau], lowest[lowest["rise_time_us"] == tau]
    best = markers[markers["rise_time_us"] == tau]
    ax.scatter(d["net_switched_pct"], d["W_over_Wlin"], s=2.5, c=TAU_COLORS[tau], lw=0, alpha=0.3, rasterized=True)
    ax.step([0, *low["net_switched_pct"]], [0, *low["W_over_Wlin"]], where="pre", color=INK, lw=1, zorder=4)
    ax.plot(100, 1, zorder=5, **LINEAR)
    ax.plot(best["net_switched_pct"], best["W_over_Wlin"], zorder=6, **STAR)
    ax.set(xlim=(-4, 107), ylim=(-0.05, 1.25), xlabel="Net switched by P (% of linear)")


def draw_surface(ax, surface, lines, points):
    """j: smooth surface of the lowest work; dots are measured, between the measured rise times it is interpolated."""
    grid = surface.pivot(index="rise_time_us", columns="net_switched_pct", values="work_pJ")
    work = grid.to_numpy()
    norm = PowerNorm(0.6, vmin=0, vmax=work.max())
    x, y = np.meshgrid(np.log10(grid.index), grid.columns, indexing="ij")
    ax.plot_surface(x, y, work, facecolors=WORK_COLORS(norm(work)), rstride=1, cstride=1, lw=0, antialiased=False,
                    shade=False, zorder=1, rasterized=True)
    measured = sorted(points["rise_time_us"].unique())
    for tau in measured:
        color, line, dots = TAU_COLORS.get(tau), lines[lines["rise_time_us"] == tau], points[points["rise_time_us"] == tau]
        ax.plot(np.full(len(line), np.log10(tau)), line["net_switched_pct"], line["work_pJ"], zorder=3,
                color=color or INK, lw=1.6 if color else 0.45)
        dots = dots[dots["net_switched_pct"] <= grid.columns.max()]
        ax.scatter(np.full(len(dots), np.log10(tau)), dots["net_switched_pct"], dots["work_pJ"], s=5 if color else 2.5,
                   color=color or INK2, lw=0, depthshade=False, zorder=4)
    ax.set_xticks(np.log10(measured), [f"{t:.3g}" for t in measured])
    ax.set(xlabel="Rise time τ (µs)", ylabel="Net switched by P (% of linear)", zlabel="Lowest work (pJ)",
           ylim=(0, 100), zlim=(0, 1.02 * work.max()))
    ax.view_init(elev=24, azim=-50)
    ax.set_box_aspect((1.15, 1.15, 0.9), zoom=0.86)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 0))
        axis._axinfo["grid"].update(color="#dddddd", linewidth=0.4)
    ax.tick_params(pad=-2)
    ax.xaxis.labelpad = ax.yaxis.labelpad = ax.zaxis.labelpad = -3


# ---------------------------------------------------------------- figure
def main():
    maps, markers, test = read("panels_abcd_maps"), read("markers"), read("panels_fg_test_shapes")
    shapes, lowest = read("panels_hi_measured_shapes"), read("panels_hi_lowest_work")
    share = read("pca").set_index("component")["explained_variance_pct"]
    names = [f"{pc} (V), {share[pc]:.0f} %" for pc in ("PC1", "PC2")]

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN))

    def add(x, y, w, h, **kw):  # x, w: fraction of the width; y, h: inches
        return fig.add_axes([x, y / HEIGHT_IN, w, h / HEIGHT_IN], **kw)

    left, right, width, tall, top, middle = (0.06, 0.277), (0.575, 0.8), 0.17, 1.55, 5.43, 3.4
    side = 1.35  # f-i
    w_maps, qu_maps = ([add(x, y, width, tall) for x in left] for y in (top, middle))
    e = add(left[0], 0.37, left[1] + width - left[0], 2.48)
    tests = [add(x, 5.63, side / WIDTH_IN, side) for x in (right[0] - 0.012, right[1])]
    costs = [add(x, 3.63, side / WIDTH_IN, side) for x in right]
    j = add(0.5, 0.0, 0.49, 3.45, projection="3d", computed_zorder=False)
    j.patch.set_visible(False)

    for i, tau in enumerate(TAUS):
        w_image = draw_map(w_maps[i], maps, markers, tau, "W", names)
        qu_image = draw_map(qu_maps[i], maps, markers, tau, "QU", names)
        draw_cost(costs[i], shapes, lowest, markers, tau)
        for ax in (w_maps[i], costs[i]):
            ax.set_title(f"τ = {tau:g} µs", fontsize=7.5, color=TAU_COLORS[tau], fontweight="bold", pad=4)
    for ax in (w_maps[1], qu_maps[1], costs[1]):
        ax.tick_params(labelleft=False)
    for ax in (w_maps[0], qu_maps[0]):
        ax.set_ylabel(names[1])
    costs[0].set_ylabel(W_LABEL)

    bar = fig.colorbar(w_image, cax=add(0.455, top, 0.011, tall), extend="max")
    bar.set_label(W_LABEL, labelpad=1)
    bar.outline.set_linewidth(0.5)
    bar = fig.colorbar(qu_image, cax=add(0.455, middle, 0.011, tall), extend="both", ticks=[0.98, 1.0, 1.02, 1.1, 1.5, 3, 5])
    bar.ax.minorticks_off()
    bar.ax.set_yticklabels(["0.98", "1.00", "1.02", "1.1", "1.5", "3", "5"])
    bar.set_label(QU_LABEL, labelpad=3)
    bar.outline.set_linewidth(0.5)

    draw_surface(j, read("panel_j_surface"), read("panel_j_lines"), read("panel_j_points"))
    draw_waveforms(e, maps, read("panel_e_waveforms"), markers, names)
    draw_components(e.inset_axes([0.735, 0.765, 0.245, 0.215]), read("panel_e_inset_PC_waveforms"))
    draw_test(tests[0], test, "QU")
    draw_test(tests[1], test, "W")

    fig.legend(handles=[Line2D([], [], label="Linear rise", **LINEAR),
                        Line2D([], [], label="Best shape (a–e: projected)", **STAR),
                        Line2D([], [], color=INK, lw=1, label="Lowest work found"),
                        Line2D([], [], color=INK2, lw=0.6, label="Edge of the search range")],
               loc="upper left", bbox_to_anchor=(0.815, 3.2 / HEIGHT_IN), frameon=False, fontsize=5.8,
               handlelength=1.6, labelspacing=0.5, borderaxespad=0)
    for text, x, y in (("a", 0.012, 7.14), ("b", 0.238, 7.14), ("c", 0.012, 5.05), ("d", 0.238, 5.05), ("e", 0.012, 2.96),
                       ("f", 0.522, 7.14), ("g", 0.765, 7.14), ("h", 0.522, 5.14), ("i", 0.765, 5.14), ("j", 0.522, 3.2)):
        fig.text(x, y / HEIGHT_IN, text, fontsize=8, fontweight="bold", va="top")

    fig.align_ylabels()
    for ending, options in ((".png", {"dpi": 300}), (".pdf", {})):
        fig.savefig(HERE / f"main_figure{ending}", **options)
        print(HERE / f"main_figure{ending}")


if __name__ == "__main__":
    with plt.rc_context(STYLE):
        main()
