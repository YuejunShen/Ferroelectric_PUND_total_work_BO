"""Protocol landscape of one rise-time sweep ("pu" scheme): what the measured
BO data say about the Work / U-charge landscape over rise shapes (no new
measurements).

    python -m total_work_bo.plots.landscape <sweep folder> [--refit] [--coordinates coefficients]

Writes every output into <sweep folder>/landscape/. Also run automatically
after each run of a sweep (post_sweep.py). The two GPs of a rise time are
cached in gp_fits.pkl and refitted only when that rise time has new data
(--refit: fit all again).

Data: every measured protocol of every run in the sweep (sweep_all_runs.csv).

Shape coordinates: a rise is described by its voltage at n evenly spaced
times (n = rise_points), x_k = V(s = k/(n-1)), k = 0..n-1 (s = t/tau). These
n values fix the rise uniquely (Bernstein: the degree n-1 polynomial; points:
the points themselves), and their axes are in volts.
--coordinates coefficients: the n Bernstein coefficients c_k the BO searched
instead (x_k = c_k, same linear rise A k/(n-1)); written to
<sweep folder>/landscape_coefficients/, with wider maps and the edge of the
BO's search box (every c_k within its voltage bounds) drawn on them. The two
are linked by a fixed linear map, but distances (so the PCA axes and the GPs'
one length scale per axis) differ.

Targets (each run normalised to its own linear-rise reference, removing drift):
  W/W_lin        Work over P's rise / the linear rise's -> fitted as log(W/W_lin + 0.1)
                 (a few long-tau values are slightly negative: zero-offset error)
  U charge ratio int I_U dt / A over U's rise / the linear rise's -> fitted as log;
                 feasible (P switched fully) if <= 1.02
Per tau: a Gaussian process (Matern 5/2, one length scale per x_k, + white noise).

Figures (paper style) and tables written next to this script:
  fig1_sensitivity  which part of the rise Work and U charge depend on (1/length scale per x_k)
  fig2_pca          the best confirmed shapes and their principal components
  fig3_landscape_shared_axes  GP W/W_lin over the plane through each tau's best shape spanned by
                    PC1, PC2 of the best shapes of ALL taus (same axes for every tau: comparable)
  fig3b_landscape_local_axes  the same, but each tau spanned by its own PC1, PC2: those of its
                    50 lowest-W feasible protocols (shows each tau best; axes differ between taus)
                    Both: the runs' best shapes, the linear rise, the feasibility boundary, a key
  fig5_raw_points_shared_axes, fig5b_raw_points_local_axes   the same planes without the GP: every
                    measured protocol at that tau projected onto the plane, coloured by its measured
                    W/W_lin; infeasible ones as red crosses
  fig6_U_landscape_shared_axes, fig6b_U_landscape_local_axes   GP U charge / linear on the same
                    planes (blue below the 1.02 limit, white at it, red above)
  fig7_U_raw_points_shared_axes, fig7b_U_raw_points_local_axes   the measured U charge, no GP
  fig8_W_sd_shared_axes, fig8b_W_sd_local_axes, fig9_U_sd_shared_axes, fig9b_U_sd_local_axes
                    GP sd of W/W_lin and of the U ratio on the same planes (the landscape's own
                    uncertainty: fitted noise removed; first order from the log GPs), with the
                    feasibility boundary and the edge of the mean maps' grey mask
  fig10_W_common_origin, fig11_U_common_origin   GP W/W_lin and U charge / linear on ONE plane for
                    every tau, not centred on any tau's best shape: a point is the same shape
                    V(t/tau) in every panel, so the panels compare directly. Origin: the linear rise.
                    Axis 1: from it to the mean of the taus' best shapes; axis 2: the main remaining
                    difference between those best shapes. common_plane.csv: each best shape's position
                    and distance from the plane, and the plane's lowest feasible W per tau
  fig4_lines        GP along the straight line linear rise -> best shape, with the measured ends
  sensitivity.csv, pca_components.csv, pca_scores.csv, local_pca_components.csv, gp_summary.csv,
  between_run_optima.csv,
  gp_validation.csv (leave one run out: train on 2 runs, predict the 3rd)
"""
import glob
import json
import pickle
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from ..waveform import rise_voltage
from .style import INK, INK2, ORANGE, STYLE, WIDTH_IN, tau_colors

# Set by make() from the sweep: its folder, rise basis, number of rise points, amplitude
SCAN = HERE = None  # <sweep> and <sweep>/landscape (every output goes here)
BASIS, AMP, REFIT = "bernstein", 1.2, False
NODES = np.linspace(0, 1, 8)
XCOLS = [f"x{k}" for k in range(8)]
VCOLS = [f"V{k}" for k in range(8)]
COORDS = "nodes"  # shape coordinates: "nodes" (voltages at NODES) or "coefficients" (Bernstein c_k)
BOX = None  # coefficients: the (low, high) bounds of every c_k in the BO
W_SHIFT = 0.1
U_LIMIT = 1.02
SD_UNRELIABLE = 0.35  # GP sd of log(W/W_lin + 0.1) above which the map is greyed
A1, A2 = (-2.0, 2.0), (-1.5, 1.5)  # map extents along PC1, PC2 (V)
PC_STYLE = (dict(color=INK, lw=1.1, ls="-", marker="o", ms=2.6),  # PC1, PC2, PC3: colour, dash and marker differ
            dict(color="#2c7fb8", lw=1.1, ls=(0, (4, 1.5)), marker="s", ms=2.6),
            dict(color="#a6a6a6", lw=1.1, ls=(0, (1, 1.2)), marker="^", ms=2.8))
INFEASIBLE = "#d62728"  # raw-point figures: infeasible protocols (red crosses)
BOX_COLOR = "#d6249f"  # coefficients: edge of the BO's search box
U_CMAP = "RdBu_r"  # U-charge maps: blue below the limit, white at it, red above
U_NORM = TwoSlopeNorm(vmin=0.96, vcenter=1.02, vmax=1.14)
W_NORM = Normalize(0, 1.2)

def nodes(controls, basis):
    if COORDS == "coefficients":
        return np.asarray(controls, float)
    return rise_voltage(np.asarray(controls, float), NODES, basis)


def coord_x():
    """x positions of the n shape coordinates in the component plots: s = t/tau, or the index k."""
    return np.arange(len(NODES)) if COORDS == "coefficients" else NODES


def coord_axis(ax):
    x = coord_x()
    ax.set_xlim(-0.03 * x[-1], 1.03 * x[-1])
    ax.set_xlabel(coord_label())
    if COORDS == "coefficients":
        ax.set_xticks(x[::1 if len(x) <= 8 else 2])


def coord_label():
    return r"Bernstein coefficient $k$" if COORDS == "coefficients" else r"Node $s = t/\tau$"


def coord_names():
    return [f"c{k}" if COORDS == "coefficients" else f"s={s:.3f}" for k, s in enumerate(NODES)]


def draw_box(ax, X, shape, G1, G2):
    """Coefficients: the edge of the BO's search box on the plane (shapes beyond it were never allowed)."""
    if BOX is None:
        return
    outside = np.maximum(X - BOX[1], BOX[0] - X).max(axis=1).reshape(shape)  # > 0 outside (V)
    ax.contour(G1, G2, outside, levels=[1e-6], colors=BOX_COLOR, linewidths=0.9, linestyles=[(0, (1, 1))])


def _rep(tag):
    m = re.search(r"rep(\d+)", str(tag))
    return m.group(1) if m else "1"


def best_of(best, tau):
    """This tau's runs' best shapes, lowest W first; feasible ones only if there are any."""
    b = best[best.tau_us == tau]
    return (b[b.meets] if b.meets.any() else b[b.picked] if b.picked.any() else b).sort_values("W")


def load():
    """All measured protocols (rows) and each run's best confirmed shape (best)."""
    rows, best = [], []
    S = pd.read_csv(SCAN / "sweep_all_runs.csv")
    for _, r in S.iterrows():
        h = pd.read_csv(glob.glob(str(SCAN / r.run_folder / "bo_history_*.csv"))[0])
        d = pd.DataFrame([nodes(c, r.rise_basis) for c in h[VCOLS].to_numpy(float)], columns=XCOLS)
        d["tau_us"], d["rep"] = round(r.rise_time_s * 1e6, 2), _rep(r.sweep_tag)
        d["phase"], d["W"], d["U"] = h.phase.values, h.Work_NORM.values, h.U_charge_NORM.values
        rows.append(d)
        best.append(dict(tau_us=round(r.rise_time_s * 1e6, 2), rep=_rep(r.sweep_tag), meets=bool(r.meets_target),
                         picked=bool(r.get("hand_picked", False)),
                         W=r.work_j / r.linear_work_j, U=r.charge_NORM,
                         **dict(zip(XCOLS, nodes(r[VCOLS].to_numpy(float), r.rise_basis)))))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(best)


def fit(X, y):
    kernel = (ConstantKernel(1.0, (1e-3, 1e3)) * Matern(np.ones(len(NODES)), (0.05, 50.0), nu=2.5)
              + WhiteKernel(1e-3, (1e-6, 1.0)))
    gp = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=1, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        gp.fit(X, y)
    return gp


def get_fits(rows):
    """Per tau: (GP of log(W/W_lin + 0.1), GP of log U ratio). Cached; a tau is
    refitted when its number of measured protocols changed (a new run)."""
    cache = HERE / "gp_fits.pkl"
    old = pickle.loads(cache.read_bytes()) if cache.exists() and not REFIT else {}
    fits = {}
    for tau, g in rows.groupby("tau_us"):
        key = (BASIS, len(NODES), tau, len(g))
        if key not in old:
            X = g[XCOLS].to_numpy()
            old[key] = (fit(X, np.log(g.W.to_numpy() + W_SHIFT)), fit(X, np.log(g.U.to_numpy())))
            print(f"fitted tau {tau} us ({len(g)} protocols)", flush=True)
        fits[key] = old[key]
    cache.write_bytes(pickle.dumps(fits))
    return {key[2]: gps for key, gps in sorted(fits.items(), key=lambda kv: kv[0][2])}


def predict(gps, X):
    gw, gu = gps
    mw, sw = gw.predict(X, return_std=True)
    return np.exp(mw) - W_SHIFT, sw, np.exp(gu.predict(X))


def _latent_sd(gp, X):
    """GP mean and sd of the fitted (log) quantity at X, the fitted white noise
    (repeat scatter of one measurement) removed: the landscape's own uncertainty."""
    m, s = gp.predict(X, return_std=True)
    noise = gp.kernel_.k2.noise_level * float(np.ravel(gp._y_train_std)[0]) ** 2  # normalize_y units -> log units
    return m, np.sqrt(np.maximum(s ** 2 - noise, 0.0))


def predict_sd(gps, X):
    """sd of W/W_lin and of the U ratio from the GPs of log(W/W_lin + 0.1) and log U
    (first order: sd_W = (W/W_lin + 0.1) sd_log, sd_U = U sd_log); also the sd of
    log(W/W_lin + 0.1) itself (the quantity the grey mask of the mean maps uses)."""
    gw, gu = gps
    mw, sw = _latent_sd(gw, X)
    mu, su = _latent_sd(gu, X)
    _, sw_total = gw.predict(X, return_std=True)
    return np.exp(mw) * sw, np.exp(mu) * su, sw_total, np.exp(mw) - W_SHIFT, np.exp(mu)


def save(fig, name):
    for ext, kw in ((".png", {"dpi": 300}), (".pdf", {})):
        fig.savefig(HERE / f"{name}{ext}", **kw)
    print(HERE / f"{name}.png")


def letter(ax, text, x=-0.12, y=1.0):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=8, fontweight="bold", va="top", ha="right")


def figure1(fits):
    recs = []
    for tau, (gw, gu) in fits.items():
        for target, gp in (("Work", gw), ("U charge", gu)):
            inv = 1 / gp.kernel_.k1.k2.length_scale
            recs += [dict(tau_us=tau, target=target, k=k, s=NODES[k], inv_ls=inv[k], rel=inv[k] / inv.sum())
                     for k in range(len(NODES))]
    R = pd.DataFrame(recs)
    R.to_csv(HERE / "sensitivity.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN * 0.62, 2.1), sharey=True)
    for ax, target in zip(axes, ("Work", "U charge")):
        M = R[R.target == target].pivot(index="tau_us", columns="k", values="rel")
        im = ax.imshow(M.to_numpy(), aspect="auto", cmap="viridis", norm=Normalize(0, 0.5), origin="lower")
        if COORDS == "coefficients":
            ax.set_xticks(range(len(NODES)))
        else:
            ax.set_xticks(range(len(NODES)), [f"{s:.2f}".rstrip("0").rstrip(".") for s in NODES], rotation=90)
        ax.set_yticks(range(len(M)), [f"{t:g}" for t in M.index])
        ax.set_title(r"Work $W$" if target == "Work" else r"U charge $\int I_{\mathrm{U}}\,\mathrm{d}t\,/A$",
                     fontsize=7)
        ax.set_xlabel(coord_label())
        ax.tick_params(top=False, right=False)
    axes[0].set_ylabel(r"Rise time $\tau$ (µs)")
    fig.subplots_adjust(left=0.12, right=0.82, bottom=0.27, top=0.9, wspace=0.08)
    cb = fig.colorbar(im, cax=fig.add_axes([0.84, 0.27, 0.02, 0.63]), extend="max")
    cb.set_label(r"Relative sensitivity $\ell_k^{-1}/\sum_j\ell_j^{-1}$")
    for ax, t in zip(axes, "ab"):
        letter(ax, t, -0.06, 1.12)
    save(fig, "fig1_sensitivity")


def pca(best):
    ok = best[best.meets].copy()
    X = ok[XCOLS].to_numpy()
    mean = X.mean(axis=0)
    _, S_, Vt = np.linalg.svd(X - mean, full_matrices=False)
    var = S_ ** 2 / (S_ ** 2).sum()
    comps = Vt * np.sign(Vt[:, -1:].sum(axis=1, keepdims=True) + 1e-12)
    comps = np.array([c if c.sum() >= 0 else -c for c in comps])  # sign: mostly positive
    scores = (X - mean) @ comps.T
    for i in range(3):
        ok[f"PC{i + 1}"] = scores[:, i]
    pd.DataFrame(comps[:4], columns=coord_names(), index=[f"PC{i + 1}" for i in range(4)]
                 ).assign(explained=var[:4]).to_csv(HERE / "pca_components.csv")
    ok.to_csv(HERE / "pca_scores.csv", index=False)
    print("PCA explained variance:", np.round(var[:5], 3))
    return mean, comps, var, ok


def shape_curve(x, s):
    """The rise (sweep's basis) through the node voltages x, at times s."""
    if COORDS == "coefficients":
        return rise_voltage(x, s, BASIS)
    n = len(NODES)
    B = np.array([rise_voltage(np.eye(n)[k], NODES, BASIS) for k in range(n)]).T  # nodes = B @ c
    return rise_voltage(np.linalg.solve(B, x), s, BASIS)


def figure2(mean, comps, var, ok):
    taus = sorted(ok.tau_us.unique())
    color = tau_colors(taus)
    s = np.linspace(0, 1, 300)
    fig = plt.figure(figsize=(WIDTH_IN, 2.2))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.25, 1.2, 0.65, 1.2], wspace=0.5,
                          left=0.06, right=0.985, bottom=0.2, top=0.95)
    a, b, c, d = (fig.add_subplot(gs[i]) for i in range(4))
    for _, r in ok.iterrows():
        a.plot(s, shape_curve(r[XCOLS].to_numpy(float), s), color=color[r.tau_us], lw=0.6, alpha=0.8)
    a.plot(s, AMP * s, color=INK2, lw=0.8, ls=(0, (3, 2)))
    a.plot(s, shape_curve(mean, s), color=INK, lw=1.3)
    a.text(0.3, 0.3 * AMP + 0.04 * AMP, "linear", color=INK2, fontsize=6)
    a.text(0.45, -0.02, "mean", color=INK, fontsize=6)
    a.set(xlabel=r"$s = t/\tau$", ylabel=r"$V_{\mathrm{P}}(s)$ (V)", xlim=(0, 1))
    for i in range(min(3, len(comps))):
        b.plot(coord_x(), comps[i], **PC_STYLE[i], label=f"PC{i + 1} ({100 * var[i]:.0f}%)")
    b.axhline(0, color=INK2, lw=0.4)
    b.set(ylabel="Component (unit vector)")
    coord_axis(b)
    b.legend(frameon=False, loc="best")
    k = np.arange(1, min(6, len(var)) + 1)
    c.bar(k, 100 * var[:len(k)], color=INK2, width=0.6)
    c.plot(k, 100 * np.cumsum(var[:len(k)]), color=INK, lw=0.8, marker="o", ms=2.2)
    c.set(xlabel="Component", ylabel="Variance explained (%)", ylim=(0, 105), xticks=k)
    m = ok.groupby("tau_us")[["PC1", "PC2"]].mean()
    d.plot(m.PC1, m.PC2, color=INK2, lw=0.6, zorder=1)
    for tau, g in ok.groupby("tau_us"):
        d.scatter(g.PC1, g.PC2, s=10, facecolor="none", edgecolor=color[tau], lw=0.7, zorder=2)
        d.scatter(m.PC1[tau], m.PC2[tau], s=14, color=color[tau], edgecolor="white", lw=0.4, zorder=3,
                  label=f"{tau:g}")
    d.set(xlabel="PC1 score (V)", ylabel="PC2 score (V)")
    d.legend(title=r"$\tau$ (µs)", title_fontsize=6, frameon=False, ncol=2, loc="best", handletextpad=0.1,
             columnspacing=0.6)
    for ax, t, x in zip((a, b, c, d), "abcd", (-0.2, -0.24, -0.4, -0.22)):
        letter(ax, t, x)
    save(fig, "fig2_pca")


LOCAL_TOP = 50  # local axes: PCA of this many lowest-W feasible protocols at each tau


def local_axes(rows):
    """Per tau: the top-2 principal directions of its LOCAL_TOP lowest-W feasible protocols."""
    out, recs = {}, []
    for tau, g in rows.groupby("tau_us"):
        ok = g[g.U <= U_LIMIT]
        X = (ok if len(ok) >= 3 else g).nsmallest(LOCAL_TOP, "W")[XCOLS].to_numpy()
        _, S_, Vt = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)
        var = S_ ** 2 / (S_ ** 2).sum()
        comps = np.array([c if c.sum() >= 0 else -c for c in Vt[:2]])
        out[tau] = (comps, var[:2])
        recs += [dict(tau_us=tau, component=f"PC{i + 1}", explained=var[i],
                      **dict(zip(coord_names(), comps[i]))) for i in range(2)]
    pd.DataFrame(recs).to_csv(HERE / "local_pca_components.csv", index=False)
    return out


def draw_map(ax, fits, best, tau, P):
    """GP W/W_lin over the plane best + a1 P[0] + a2 P[1]; the runs' best shapes and the linear rise."""
    n = 121
    G1, G2 = np.meshgrid(np.linspace(*A1, n), np.linspace(*A2, n))
    b = best_of(best, tau)
    x0 = b.iloc[0][XCOLS].to_numpy(float)
    X = x0 + G1.reshape(-1, 1) * P[0] + G2.reshape(-1, 1) * P[1]
    W, sw, U = (v.reshape(G1.shape) for v in predict(fits[tau], X))
    im = ax.pcolormesh(G1, G2, np.clip(W, 0, 1.2), cmap="viridis_r", norm=W_NORM, shading="auto", rasterized=True)
    ax.contour(G1, G2, W, levels=[0.1, 0.2, 0.3, 0.5, 0.75, 1.0], colors="white", linewidths=0.35)
    ax.contourf(G1, G2, U, levels=[U_LIMIT, 1e9], colors="none", hatches=["//////"])
    ax.contour(G1, G2, U, levels=[U_LIMIT], colors=INK, linewidths=0.9)
    ax.contourf(G1, G2, sw, levels=[SD_UNRELIABLE, 1e9], colors="#d9d9d9", alpha=0.92)
    draw_box(ax, X, G1.shape, G1, G2)
    decorate(ax, best, tau, P)
    return im


def draw_raw(ax, rows, best, tau, P):
    """No GP: every measured protocol at this tau, projected onto the plane best + a1 P[0] + a2 P[1].
    Feasible: dots coloured by measured W/W_lin, lowest W on top; infeasible: red crosses underneath."""
    x0 = plane(best, tau, P)
    g = rows[rows.tau_us == tau].sort_values("W", ascending=False)
    p = (g[XCOLS].to_numpy() - x0) @ P.T
    feas = g.U.to_numpy() <= U_LIMIT
    colors = matplotlib.colormaps["viridis_r"](W_NORM(np.clip(g.W.to_numpy(), 0, 1.2)))
    ax.scatter(p[~feas, 0], p[~feas, 1], s=6, marker="x", color=INFEASIBLE, linewidths=0.5, alpha=0.55, zorder=2)
    ax.scatter(p[feas, 0], p[feas, 1], s=5, facecolors=colors[feas], edgecolors="none", alpha=0.6, zorder=3)
    ax.set_facecolor("#f4f4f4")
    decorate(ax, best, tau, P)
    return matplotlib.cm.ScalarMappable(norm=W_NORM, cmap="viridis_r")


def plane(best, tau, P):
    b = best_of(best, tau)
    return b.iloc[0][XCOLS].to_numpy(float)


def draw_map_u(ax, fits, best, tau, P):
    """GP U charge / linear over the same plane; white = the limit 1.02."""
    n = 121
    G1, G2 = np.meshgrid(np.linspace(*A1, n), np.linspace(*A2, n))
    x0 = plane(best, tau, P)
    W, sw, U = (v.reshape(G1.shape) for v in predict(fits[tau], x0 + G1.reshape(-1, 1) * P[0]
                                                    + G2.reshape(-1, 1) * P[1]))
    im = ax.pcolormesh(G1, G2, U, cmap=U_CMAP, norm=U_NORM, shading="auto", rasterized=True)
    ax.contour(G1, G2, U, levels=[1.0, 1.05, 1.1], colors=INK2, linewidths=0.35)
    ax.contour(G1, G2, U, levels=[U_LIMIT], colors=INK, linewidths=0.9)
    ax.contourf(G1, G2, sw, levels=[SD_UNRELIABLE, 1e9], colors="#d9d9d9", alpha=0.92)
    draw_box(ax, x0 + G1.reshape(-1, 1) * P[0] + G2.reshape(-1, 1) * P[1], G1.shape, G1, G2)
    decorate(ax, best, tau, P)
    return im


SD_CMAP = "Purples"  # sd maps: one hue, light = certain, dark = uncertain
SD_NORMS = {"Wsd": LogNorm(0.003, 1.0), "Usd": LogNorm(0.001, 0.3)}
SD_LEVELS = {"Wsd": [0.01, 0.03, 0.1, 0.3], "Usd": [0.003, 0.01, 0.03, 0.1]}


def draw_map_sd(ax, fits, best, tau, P, q):
    """GP sd of W/W_lin (q = "Wsd") or of the U ratio ("Usd") over the same plane,
    with the mean maps' feasibility boundary and the edge of their grey mask."""
    n = 121
    G1, G2 = np.meshgrid(np.linspace(*A1, n), np.linspace(*A2, n))
    x0 = plane(best, tau, P)
    sw, su, sw_total, W, U = (v.reshape(G1.shape) for v in predict_sd(fits[tau], x0 + G1.reshape(-1, 1) * P[0]
                                                                     + G2.reshape(-1, 1) * P[1]))
    sd, norm = (sw if q == "Wsd" else su), SD_NORMS[q]
    im = ax.pcolormesh(G1, G2, np.clip(sd, norm.vmin, norm.vmax), cmap=SD_CMAP, norm=norm, shading="auto",
                       rasterized=True)
    cs = ax.contour(G1, G2, sd, levels=SD_LEVELS[q], colors=INK2, linewidths=0.35)
    ax.clabel(cs, fmt=lambda v: f"{v:g}", fontsize=4.5, inline_spacing=1)
    ax.contour(G1, G2, U, levels=[U_LIMIT], colors=ORANGE, linewidths=0.9)
    ax.contour(G1, G2, sw_total, levels=[SD_UNRELIABLE], colors=INK, linewidths=0.6, linestyles=[(0, (2.5, 1.5))])
    draw_box(ax, x0 + G1.reshape(-1, 1) * P[0] + G2.reshape(-1, 1) * P[1], G1.shape, G1, G2)
    decorate(ax, best, tau, P)
    return im


def draw_raw_u(ax, rows, best, tau, P):
    """No GP: every measured protocol, projected, coloured by its measured U charge / linear."""
    x0 = plane(best, tau, P)
    g = rows[rows.tau_us == tau].sample(frac=1, random_state=0)  # random drawing order
    p = (g[XCOLS].to_numpy() - x0) @ P.T
    colors = matplotlib.colormaps[U_CMAP](U_NORM(np.clip(g.U.to_numpy(), U_NORM.vmin, U_NORM.vmax)))
    ax.scatter(p[:, 0], p[:, 1], s=5, facecolors=colors, edgecolors="none", alpha=0.6, zorder=3)
    ax.set_facecolor("#f4f4f4")
    decorate(ax, best, tau, P)
    return matplotlib.cm.ScalarMappable(norm=U_NORM, cmap=U_CMAP)


def decorate(ax, best, tau, P):
    """The runs' best shapes, the linear rise, the tau label and the axis limits."""
    b = best_of(best, tau)
    x0 = b.iloc[0][XCOLS].to_numpy(float)
    for _, r in b.iloc[1:].iterrows():
        q = (r[XCOLS].to_numpy(float) - x0) @ P.T
        ax.plot(*q, marker="o", ms=4.5, mfc="none", mec=INK, mew=1.4, zorder=5)
        ax.plot(*q, marker="o", ms=4.5, mfc="none", mec="white", mew=0.7, zorder=6)
    ax.plot(0, 0, marker="*", ms=8, color="white", mec=INK, mew=0.5, zorder=7)
    lin = (AMP * NODES - x0) @ P.T
    if A1[0] < lin[0] < A1[1] and A2[0] < lin[1] < A2[1]:
        ax.plot(*lin, marker="s", ms=4, color=ORANGE, mec="white", mew=0.5, zorder=7)
    ax.text(0.04, 0.95, rf"$\tau$ = {tau:g} µs", transform=ax.transAxes, va="top", fontsize=6.5,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
    ax.set_xlim(*A1); ax.set_ylim(*A2)
    if COORDS == "coefficients":
        ax.set_xticks([-2, 0, 2])
        ax.set_xticks([-3, -1, 1, 3], minor=True)
        return
    ax.set_xticks([-1.5, -0.5, 0.5, 1.5], minor=True)
    ax.set_xticks([-1, 0, 1])


def symbol_key(ax, raw=False, q="W"):
    ax.axis("off")
    box = [] if BOX is None or raw else [
        Line2D([], [], color=BOX_COLOR, lw=0.9, ls=(0, (1, 1)), label="Edge of the BO's search box\n(all $c_k$ within bounds)")]
    green = "#5ec962"
    common = [
        Line2D([], [], ls="none", marker="*", ms=8, color="white", mec=INK, mew=0.5,
               label="Best confirmed shape at this τ\n(lowest W of the 3 runs; map origin)"),
        Line2D([], [], ls="none", marker="o", ms=4.5, mfc="none", mec=INK, mew=1.2,
               label="Best shapes of the other 2 runs\n(projected onto the plane)"),
        Line2D([], [], ls="none", marker="s", ms=4, color=ORANGE, mec="white", mew=0.5,
               label="Linear rise (projected; if inside)"),
    ]
    if q in SD_NORMS:
        what = "W/W$_{lin}$" if q == "Wsd" else "U ratio"
        handles = common + [
            Patch(facecolor=matplotlib.colormaps[SD_CMAP](0.15), edgecolor="none",
                  label=f"Light: GP sure of {what}\n(near measured shapes)"),
            Patch(facecolor=matplotlib.colormaps[SD_CMAP](0.85), edgecolor="none",
                  label=f"Dark: GP unsure of {what}\n(far from measured shapes)"),
            Line2D([], [], color=INK2, lw=0.4, label="sd contours (labelled)"),
            Line2D([], [], color=ORANGE, lw=0.9, label="GP limit: U charge = 1.02 × linear\n(as in the mean maps)"),
            Line2D([], [], color=INK, lw=0.6, ls=(0, (2.5, 1.5)),
                   label="Edge of the grey 'unreliable'\nmask of the mean maps"),
            Line2D([], [], ls="none", marker="none",
                   label="sd of the landscape itself: the\nscatter of single measurements\n(fitted noise) is removed"),
        ]
        ax.legend(handles=handles + box, loc="upper left", frameon=False, fontsize=5.5, labelspacing=0.65,
                  handlelength=1.6, borderaxespad=0)
        return
    if q == "U":
        blue, red = matplotlib.colormaps[U_CMAP](0.15), matplotlib.colormaps[U_CMAP](0.85)
        handles = common + [
            Patch(facecolor=blue, label="Blue: U charge below the limit\n(P switched fully: feasible)"),
            Patch(facecolor=red, label="Red: above 1.02 × linear (P left\npolarization unswitched: infeasible)"),
        ]
        if raw:
            handles += [
                Line2D([], [], ls="none", marker="o", ms=2.4, color=blue, mec="none", alpha=0.6,
                       label="Measured protocol\n(colour = measured U ratio)"),
                Line2D([], [], ls="none", marker="none", label="No GP: measurements only;\nposition = projection"),
            ]
        else:
            handles += [
                Line2D([], [], color=INK, lw=0.9, label="GP limit: U charge = 1.02 × linear"),
                Line2D([], [], color=INK2, lw=0.4, label="GP contours U ratio = 1.0, 1.05, 1.1"),
                Patch(facecolor="#d9d9d9", edgecolor="none",
                      label="GP unreliable: no data nearby\n(same mask as the Work maps)"),
            ]
        ax.legend(handles=handles + box, loc="upper left", frameon=False, fontsize=5.5, labelspacing=0.7,
                  handlelength=1.6, borderaxespad=0)
        return
    handles = [
        Line2D([], [], ls="none", marker="*", ms=8, color="white", mec=INK, mew=0.5,
               label="Best confirmed shape at this τ\n(lowest W of the 3 runs; map origin)"),
        Line2D([], [], ls="none", marker="o", ms=4.5, mfc="none", mec=INK, mew=1.2,
               label="Best shapes of the other 2 runs\n(projected onto the plane)"),
        Line2D([], [], ls="none", marker="s", ms=4, color=ORANGE, mec="white", mew=0.5,
               label="Linear rise (projected; if inside)"),
    ]
    if raw:
        handles += [
            Line2D([], [], ls="none", marker="o", ms=2.4, color=green, mec="none", alpha=0.6,
                   label="Measured, FEASIBLE\n(colour = measured W/W$_{lin}$)"),
            Line2D([], [], ls="none", marker="x", ms=2.6, color=INFEASIBLE, mew=0.5, alpha=0.55,
                   label="Measured, INFEASIBLE\n(U charge > 1.02 × linear)"),
            Line2D([], [], ls="none", marker="none",
                   label="No GP: measurements only, lowest\nW on top; position = projection"),
        ]
        ax.legend(handles=handles + box, loc="upper left", frameon=False, fontsize=5.5, labelspacing=0.6,
                  handlelength=1.6, borderaxespad=0)
        return
    handles += [
        Line2D([], [], color=INK, lw=0.9, label="GP feasibility boundary:\nU charge = 1.02 × linear"),
        Patch(facecolor="white", edgecolor="#3a3a3a", hatch="//////", lw=0.4,
              label="GP-predicted infeasible side\n(P leaves polarization unswitched)"),
        Line2D([], [], color="#9a9a9a", lw=0.6, label="GP contours W/W$_{lin}$ = 0.1, 0.2,\n0.3, 0.5, 0.75, 1 (white on map)"),
        Patch(facecolor="#d9d9d9", edgecolor="none",
              label="GP unreliable: no data nearby\n(sd of log(W/W$_{lin}$+0.1) > 0.35)"),
    ]
    ax.legend(handles=handles + box, loc="upper left", frameon=False, fontsize=5.5, labelspacing=0.75,
              handlelength=1.6, borderaxespad=0)


def label_maps(axes, xlabel, ylabel):
    for idx, ax in enumerate(axes):
        if idx % 4 == 0:
            ax.set_ylabel(ylabel)
        else:
            ax.tick_params(labelleft=False)
        ax.set_xlabel(xlabel) if idx + 4 >= len(axes) else ax.tick_params(labelbottom=False)


def draw(ax, fits, rows, best, tau, P, raw, q="W"):
    if q in SD_NORMS:
        return draw_map_sd(ax, fits, best, tau, P, q)
    if q == "U":
        return draw_raw_u(ax, rows, best, tau, P) if raw else draw_map_u(ax, fits, best, tau, P)
    return draw_raw(ax, rows, best, tau, P) if raw else draw_map(ax, fits, best, tau, P)


NAMES = {("W", False, "shared"): "fig3_landscape_shared_axes", ("W", False, "local"): "fig3b_landscape_local_axes",
         ("W", True, "shared"): "fig5_raw_points_shared_axes", ("W", True, "local"): "fig5b_raw_points_local_axes",
         ("U", False, "shared"): "fig6_U_landscape_shared_axes", ("U", False, "local"): "fig6b_U_landscape_local_axes",
         ("U", True, "shared"): "fig7_U_raw_points_shared_axes", ("U", True, "local"): "fig7b_U_raw_points_local_axes",
         ("Wsd", False, "shared"): "fig8_W_sd_shared_axes", ("Wsd", False, "local"): "fig8b_W_sd_local_axes",
         ("Usd", False, "shared"): "fig9_U_sd_shared_axes", ("Usd", False, "local"): "fig9b_U_sd_local_axes"}


def colorbar(fig, im, cax, raw, q):
    if q in SD_NORMS:
        cb = fig.colorbar(im, cax=cax, extend="both")
        cb.set_label("GP sd of " + (r"$W/W_{\mathrm{lin}}$" if q == "Wsd"
                                    else r"U charge $Q_{\mathrm{U}}/Q_{\mathrm{U,lin}}$"))
        return
    cb = fig.colorbar(im, cax=cax, extend="both" if q == "U" else "max")
    what = r"U charge $Q_{\mathrm{U}}/Q_{\mathrm{U,lin}}$" if q == "U" else r"$W/W_{\mathrm{lin}}$"
    cb.set_label(("Measured " if raw else "GP ") + what)
    if q == "U":
        cb.ax.axhline(U_LIMIT, color=INK, lw=0.9)


def figure3(fits, rows, best, comps, raw=False, q="W"):
    """The same axes for every tau: PC1, PC2 of the best confirmed shapes of all taus.
    raw: the measured protocols instead of the GP."""
    taus = list(fits)
    nrow = max(2, -(-len(taus) // 4))
    height = 0.75 + 1.5 * nrow
    fig = plt.figure(figsize=(WIDTH_IN, height))
    gs = fig.add_gridspec(nrow, 7, width_ratios=[1, 1, 1, 1, 0.06, 0.45, 1.45], wspace=0.08, hspace=0.12,
                          left=0.06, right=0.995, bottom=0.41 / height, top=1 - 0.34 / height)
    axes = [fig.add_subplot(gs[i // 4, i % 4]) for i in range(len(taus))]
    for idx, tau in enumerate(taus):
        im = draw(axes[idx], fits, rows, best, tau, comps[:2], raw, q)
    label_maps(axes, r"$a_1$ along PC1 (V)", r"$a_2$ along PC2 (V)")
    colorbar(fig, im, fig.add_subplot(gs[:, 4]), raw, q)
    info = gs[:, 6].subgridspec(2, 1, height_ratios=[0.7, 1.3], hspace=0.45)
    k1 = fig.add_subplot(info[0])
    for i in range(2):
        k1.plot(coord_x(), comps[i], **PC_STYLE[i], label=rf"PC{i + 1} ($a_{i + 1}$)")
    k1.axhline(0, color=INK2, lw=0.4)
    k1.set(ylabel=(r"$\Delta c_k$" if COORDS == "coefficients" else r"$\Delta V_{\mathrm{P}}$") + " per 1 V of $a$")
    coord_axis(k1)
    k1.legend(frameon=False, fontsize=5.5, loc="best", handlelength=1.8)
    k1.set_title("Same axes for every τ: shape = best\n" + r"$+\ a_1\,$PC1$\ +\ a_2\,$PC2", fontsize=6)
    symbol_key(fig.add_subplot(info[1]), raw, q)
    save(fig, NAMES[(q, raw, "shared")])


def figure3_local(fits, rows, best, local, raw=False, q="W"):
    """Each tau its own axes: PC1, PC2 of that tau's LOCAL_TOP lowest-W feasible protocols.
    raw: the measured protocols instead of the GP."""
    taus = list(fits)
    nrow = max(2, -(-len(taus) // 4))
    height = 0.46 + 2.07 * nrow
    fig = plt.figure(figsize=(WIDTH_IN, height))
    gs = fig.add_gridspec(2 * nrow, 7, width_ratios=[1, 1, 1, 1, 0.06, 0.45, 1.45],
                          height_ratios=[1, 0.36] * nrow, wspace=0.08, hspace=0.42,
                          left=0.06, right=0.995, bottom=0.32 / height, top=1 - 0.14 / height)
    axes = [fig.add_subplot(gs[2 * (i // 4), i % 4]) for i in range(len(taus))]
    strips = [fig.add_subplot(gs[2 * (i // 4) + 1, i % 4]) for i in range(len(taus))]
    for idx, tau in enumerate(taus):
        P, var = local[tau]
        im = draw(axes[idx], fits, rows, best, tau, P, raw, q)
        st = strips[idx]
        for i in range(2):
            st.plot(coord_x(), P[i], **{**PC_STYLE[i], "lw": 0.9, "ms": 2.2})
        st.axhline(0, color=INK2, lw=0.4)
        coord_axis(st)
        st.set(xlabel="", ylim=(-0.95, 0.95), yticks=[-0.5, 0, 0.5])
        st.tick_params(labelsize=5.5, pad=1)
        st.text(0.98, 0.06, f"PC1 {100 * var[0]:.0f}%, PC2 {100 * var[1]:.0f}%", transform=st.transAxes,
                ha="right", va="bottom", fontsize=5.5)
        if idx % 4:
            st.tick_params(labelleft=False)
        else:
            st.set_ylabel(r"$\Delta c_k$" if COORDS == "coefficients" else r"$\Delta V_{\mathrm{P}}$", fontsize=6)
        if idx + 4 >= len(taus):
            st.set_xlabel(coord_label())
        else:
            st.tick_params(labelbottom=False)
    for idx, ax in enumerate(axes):  # maps: x labels go on the strips below
        ax.tick_params(labelbottom=True)
        ax.set_xlabel(r"$a_1$ along local PC1 (V)", fontsize=6, labelpad=1)
        if idx % 4 == 0:
            ax.set_ylabel(r"$a_2$ along local PC2 (V)")
        else:
            ax.tick_params(labelleft=False)
    colorbar(fig, im, fig.add_subplot(gs[:, 4]), raw, q)
    info = gs[:, 6].subgridspec(2, 1, height_ratios=[0.55, 1.45], hspace=0.1)
    k1 = fig.add_subplot(info[0])
    k1.axis("off")
    k1.text(0, 1, "Each τ has its own axes:\n"
                  "shape = best + $a_1$·PC1 + $a_2$·PC2, where\n"
                  f"PC1, PC2 = principal directions of the\n{LOCAL_TOP} lowest-Work feasible protocols\n"
                  "measured at that τ (strip below each map:\n"
                  + ("Δ$c_k$ of each coefficient per 1 V of $a$;\n" if COORDS == "coefficients"
                     else "ΔV$_P$ at each node per 1 V of $a$;\n") +
                  "% = share of their spread).",
            transform=k1.transAxes, va="top", fontsize=5.8, linespacing=1.35)
    k1.legend(handles=[Line2D([], [], **PC_STYLE[i], label=rf"PC{i + 1} ($a_{i + 1}$)") for i in range(2)],
              loc="lower left", bbox_to_anchor=(0, 0), frameon=False, fontsize=5.8, handlelength=2.4,
              borderaxespad=0)
    symbol_key(fig.add_subplot(info[1]), raw, q)
    save(fig, NAMES[(q, raw, "local")])


def controls_of(X):
    """The BO controls (Bernstein coefficients or points) of shapes given in the shape coordinates."""
    if COORDS == "coefficients" or BASIS == "points":
        return X
    n = len(NODES)
    B = np.array([rise_voltage(np.eye(n)[k], NODES, BASIS) for k in range(n)]).T  # nodes = B @ c
    return np.linalg.solve(B, X.T).T


def common_plane(best, taus):
    """(origin, two orthonormal directions, each tau's lowest-W best shape): the linear
    rise, the direction from it to the mean of those best shapes (every tau counts once),
    and the main direction of what is left of their differences."""
    stars = np.array([plane(best, tau, None) for tau in taus])
    origin = AMP * NODES
    first = stars.mean(axis=0) - origin
    first /= np.linalg.norm(first)
    rest = stars - origin
    rest = rest - np.outer(rest @ first, first)  # its mean is 0: axis 1 passes through the mean
    second = np.linalg.svd(rest, full_matrices=False)[2][0]
    second = second - (second @ first) * first
    second /= np.linalg.norm(second)
    return origin, np.array([first, second if second[-1] >= 0 else -second]), stars


def figure_common(fits, best, q="W"):
    """GP W/W_lin (q = "W") or U ratio ("U") of every tau on the same plane with the same origin."""
    taus = list(fits)
    origin, P, stars = common_plane(best, taus)
    at = (stars - origin) @ P.T
    off = np.linalg.norm(stars - origin - at @ P, axis=1) / np.sqrt(len(NODES))  # rms per coordinate (V)
    others = {tau: (best_of(best, tau).iloc[1:][XCOLS].to_numpy(float) - origin) @ P.T for tau in taus}
    points = np.vstack([np.zeros((1, 2)), at])
    span = np.ptp(points, axis=0)
    pad = 0.3 * span.max()
    lims = [(points[:, i].min() - pad, points[:, i].max() + pad) for i in range(2)]
    G1, G2 = np.meshgrid(np.linspace(*lims[0], 141), np.linspace(*lims[1], 141))
    X = origin + G1.reshape(-1, 1) * P[0] + G2.reshape(-1, 1) * P[1]
    low, high = _search_box()
    C = controls_of(X)
    outside = np.maximum(C - high, low - C).max(axis=1).reshape(G1.shape)
    nrow = max(2, -(-len(taus) // 4))
    height = 0.75 + 1.5 * nrow
    fig = plt.figure(figsize=(WIDTH_IN, height))
    gs = fig.add_gridspec(nrow, 7, width_ratios=[1, 1, 1, 1, 0.06, 0.45, 1.45], wspace=0.08, hspace=0.12,
                          left=0.06, right=0.995, bottom=0.41 / height, top=1 - 0.34 / height)
    axes = [fig.add_subplot(gs[i // 4, i % 4]) for i in range(len(taus))]
    color, recs = tau_colors(taus), []
    for i, (ax, tau) in enumerate(zip(axes, taus)):
        W, sw, U = (v.reshape(G1.shape) for v in predict(fits[tau], X))
        if q == "W":
            im = ax.pcolormesh(G1, G2, np.clip(W, 0, 1.2), cmap="viridis_r", norm=W_NORM, shading="auto",
                               rasterized=True)
            ax.contour(G1, G2, W, levels=[0.1, 0.2, 0.3, 0.5, 0.75, 1.0], colors="white", linewidths=0.35)
            ax.contourf(G1, G2, U, levels=[U_LIMIT, 1e9], colors="none", hatches=["//////"])
        else:
            im = ax.pcolormesh(G1, G2, U, cmap=U_CMAP, norm=U_NORM, shading="auto", rasterized=True)
            ax.contour(G1, G2, U, levels=[1.0, 1.05, 1.1], colors=INK2, linewidths=0.35)
        ax.contour(G1, G2, U, levels=[U_LIMIT], colors=INK, linewidths=0.9)
        ax.contourf(G1, G2, sw, levels=[SD_UNRELIABLE, 1e9], colors="#d9d9d9", alpha=0.92)
        ax.contour(G1, G2, outside, levels=[1e-6], colors=BOX_COLOR, linewidths=0.9, linestyles=[(0, (1, 1))])
        ax.axvline(0, color=ORANGE, lw=0.4, zorder=4)
        ax.axhline(0, color=ORANGE, lw=0.4, zorder=4)
        for xy in others[tau]:
            ax.plot(*xy, marker="o", ms=4.5, mfc="none", mec=INK, mew=1.4, zorder=5)
            ax.plot(*xy, marker="o", ms=4.5, mfc="none", mec="white", mew=0.7, zorder=6)
        ax.plot(*at[i], marker="*", ms=8, color="white", mec=INK, mew=0.5, zorder=7)
        ax.plot(0, 0, marker="s", ms=4, color=ORANGE, mec="white", mew=0.5, zorder=7)
        ax.text(0.04, 0.95, rf"$\tau$ = {tau:g} µs", transform=ax.transAxes, va="top", fontsize=6.5,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8), zorder=8)
        ax.set(xlim=lims[0], ylim=lims[1])
        usable = (U <= U_LIMIT) & (outside <= 0) & (sw <= SD_UNRELIABLE)
        j = np.where(usable, W, np.inf).argmin() if usable.any() else None
        w_at, _, u_at = predict(fits[tau], origin + at[i:i + 1] @ P)
        recs.append(dict(tau_us=tau, b1_best=at[i, 0], b2_best=at[i, 1], distance_from_plane_rms_v=off[i],
                         W_measured_best=best_of(best, tau).iloc[0].W, W_plane_at_best=w_at[0], U_plane_at_best=u_at[0],
                         W_plane_lowest_feasible=np.nan if j is None else W.flat[j],
                         b1_lowest=np.nan if j is None else G1.flat[j], b2_lowest=np.nan if j is None else G2.flat[j]))
    label_maps(axes, r"$b_1$ (V)", r"$b_2$ (V)")
    colorbar(fig, im, fig.add_subplot(gs[:, 4]), False, q)
    info = gs[:, 6].subgridspec(3, 1, height_ratios=[0.62, 0.78, 1.35], hspace=0.62)
    k1 = fig.add_subplot(info[0])
    k2 = fig.add_subplot(info[1].subgridspec(1, 2, width_ratios=[1, 0.42], wspace=0)[0])
    for i in range(2):
        k1.plot(coord_x(), P[i], **PC_STYLE[i], label=rf"$b_{i + 1}$")
    k1.axhline(0, color=INK2, lw=0.4)
    k1.set(ylabel=(r"$\Delta c_k$" if COORDS == "coefficients" else r"$\Delta V_{\mathrm{P}}$") + " per 1 V")
    coord_axis(k1)
    k1.legend(frameon=False, fontsize=5.5, loc="best", handlelength=1.8, ncol=2)
    k1.set_title("One plane for every τ:\nshape = linear rise + $b_1$, $b_2$ × directions", fontsize=6)
    k2.plot(at[:, 0], at[:, 1], color=INK2, lw=0.5, zorder=1)
    for tau, xy in zip(taus, at):
        k2.plot(*xy, marker="*", ms=6, color=color[tau], mec=INK, mew=0.3, zorder=2, ls="none", label=f"{tau:g}")
    k2.plot(0, 0, marker="s", ms=3.5, color=ORANGE, mec="white", mew=0.4, zorder=3)
    k2.set(xlim=lims[0], ylim=lims[1], xlabel=r"$b_1$ (V)", ylabel=r"$b_2$ (V)")
    k2.legend(title="Best, τ (µs)", title_fontsize=5.5, fontsize=5, frameon=False, loc="center left",
              bbox_to_anchor=(1.0, 0.5), handletextpad=0, labelspacing=0.15, borderaxespad=0.1)
    key = fig.add_subplot(info[2])
    key.axis("off")
    handles = [
        Line2D([], [], ls="none", marker="s", ms=4, color=ORANGE, mec="white", mew=0.5,
               label="Linear rise: origin of every map"),
        Line2D([], [], ls="none", marker="*", ms=8, color="white", mec=INK, mew=0.5,
               label="Best shape at this τ (projected)"),
        Line2D([], [], ls="none", marker="o", ms=4.5, mfc="none", mec=INK, mew=1.2,
               label="Other runs' best within the U limit"),
        Line2D([], [], color=INK, lw=0.9, label="GP limit: U charge = 1.02 × linear"),
        Patch(facecolor="white", edgecolor="#3a3a3a", hatch="//////", lw=0.4, label="GP: above the U limit") if q == "W"
        else Patch(facecolor=matplotlib.colormaps[U_CMAP](0.85), label="Red: above the U limit"),
        Patch(facecolor="#d9d9d9", edgecolor="none", label="GP unreliable: no data nearby"),
        Line2D([], [], color=BOX_COLOR, lw=0.9, ls=(0, (1, 1)), label="Edge of the BO's search range"),
    ]
    key.legend(handles=handles, loc="upper left", frameon=False, fontsize=5.5, labelspacing=0.55, handlelength=1.6,
               borderaxespad=0)
    save(fig, "fig10_W_common_origin" if q == "W" else "fig11_U_common_origin")
    if q == "W":
        table = pd.DataFrame(recs)
        table.to_csv(HERE / "common_plane.csv", index=False)
        pd.DataFrame(P, columns=coord_names(), index=["b1", "b2"]).to_csv(HERE / "common_plane_directions.csv")
        shares = (at ** 2).sum() / ((stars - origin) ** 2).sum()
        print(f"common plane: holds {100 * shares:.0f} % of the best shapes' squared distance from the linear rise")
        print(table.round(3).to_string(index=False))


def figure4(fits, best):
    """GP along linear (alpha = 0) -> best (alpha = 1), with the measured values at both ends."""
    taus = list(fits)
    color = tau_colors(taus)
    al = np.linspace(-0.25, 1.5, 141)
    lin = AMP * NODES
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH_IN, 2.3))
    recs = []
    for tau in taus:
        bb = best_of(best, tau)
        x1 = bb.iloc[0][XCOLS].to_numpy(float)
        W, sw, U = predict(fits[tau], lin + al[:, None] * (x1 - lin))
        feas = U <= U_LIMIT
        a.plot(al, np.where(feas, W, np.nan), color=color[tau], lw=1.0, label=f"{tau:g}")
        a.plot(al, np.where(~feas, W, np.nan), color=color[tau], lw=0.7, ls=":")
        b.plot(al, U, color=color[tau], lw=1.0)
        a.plot(1, bb.iloc[0].W, marker="o", ms=3.5, color=color[tau], mec="white", mew=0.4, zorder=4)
        b.plot(1, bb.iloc[0].U, marker="o", ms=3.5, color=color[tau], mec="white", mew=0.4, zorder=4)
        for _, r in bb.iloc[1:].iterrows():  # between this tau's run optima
            x2 = r[XCOLS].to_numpy(float)
            be = np.linspace(0, 1, 51)
            Wb, sb, Ub = predict(fits[tau], x1 + be[:, None] * (x2 - x1))
            recs.append(dict(tau_us=tau, rep_best=bb.iloc[0].rep, rep_other=r.rep, W_best=Wb[0], W_other=Wb[-1],
                             W_max_between=Wb.max(), barrier=Wb.max() - max(Wb[0], Wb[-1]),
                             U_max_between=Ub.max(), distance_V=np.linalg.norm(x2 - x1), max_gp_sd=sb.max()))
    a.plot(0, 1, marker="s", ms=3.5, color=ORANGE, mec="white", mew=0.4, zorder=5)
    b.plot(0, 1, marker="s", ms=3.5, color=ORANGE, mec="white", mew=0.4, zorder=5)
    a.set(ylim=(0, 1.6), ylabel=r"$W/W_{\mathrm{lin}}$")
    b.axhline(U_LIMIT, color=INK, lw=0.6, ls="--")
    b.text(-0.22, U_LIMIT + 0.003, "charge limit (1.02)", fontsize=6, va="bottom")
    b.set(ylim=(0.97, 1.12), ylabel=r"U charge / linear rise's")
    for ax in (a, b):
        ax.axvline(0, color=INK2, lw=0.4)
        ax.axvline(1, color=INK2, lw=0.4)
        ax.set_xlabel(r"$\alpha$ in  $V_{\mathrm{P}} = V_{\mathrm{lin}} + \alpha\,(V_{\mathrm{best}} - V_{\mathrm{lin}})$")
        ax.text(0, 1.01, "linear", transform=ax.get_xaxis_transform(), fontsize=6, ha="center", va="bottom")
        ax.text(1, 1.01, "best", transform=ax.get_xaxis_transform(), fontsize=6, ha="center", va="bottom")
    handles = [Line2D([], [], color=INK2, lw=1.0, label="GP, feasible"),
               Line2D([], [], color=INK2, lw=0.7, ls=":", label="GP, infeasible"),
               Line2D([], [], ls="none", marker="o", ms=3.5, color=INK2, mec="white", label="measured best"),
               Line2D([], [], ls="none", marker="s", ms=3.5, color=ORANGE, mec="white", label="linear (= 1)")]
    a.legend(handles=handles, frameon=False, loc="upper right")
    b.legend(*a.get_legend_handles_labels(), title=r"$\tau$ (µs)", title_fontsize=6, frameon=False, ncol=2,
             loc="upper left", bbox_to_anchor=(0.0, 0.93))
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.2, top=0.9, wspace=0.22)
    letter(a, "a", -0.08, 1.08); letter(b, "b", -0.1, 1.08)
    save(fig, "fig4_lines")
    L = pd.DataFrame(recs)
    L.to_csv(HERE / "between_run_optima.csv", index=False)
    if not L.empty:
        print(L.round(3).to_string())


def validate(fits, rows):
    """Leave one run out (hyperparameters fixed at the full fit): train on the
    other 2 runs at that tau, predict every protocol of the held-out run."""
    recs = []
    for tau, (gw, gu) in fits.items():
        g = rows[rows.tau_us == tau]
        if g.rep.nunique() < 2:
            continue
        for rep in sorted(g.rep.unique()):
            tr, te = g[g.rep != rep], g[g.rep == rep]
            pw = GaussianProcessRegressor(gw.kernel_, normalize_y=True, optimizer=None).fit(
                tr[XCOLS].to_numpy(), np.log(tr.W + W_SHIFT))
            pu = GaussianProcessRegressor(gu.kernel_, normalize_y=True, optimizer=None).fit(
                tr[XCOLS].to_numpy(), np.log(tr.U))
            W = np.exp(pw.predict(te[XCOLS].to_numpy())) - W_SHIFT
            U = np.exp(pu.predict(te[XCOLS].to_numpy()))
            good, near = te.W.to_numpy() < 1.0, np.abs(te.U.to_numpy() - U_LIMIT) < 0.04
            recs.append(dict(tau_us=tau, held_out_rep=rep, n=len(te),
                             W_mae_where_W_lt_1=np.mean(np.abs(W - te.W.to_numpy())[good]),
                             W_median_measured_there=np.median(te.W.to_numpy()[good]),
                             U_mae_near_limit=np.mean(np.abs(U - te.U.to_numpy())[near]),
                             feasible_correct_near_limit=np.mean(((U <= U_LIMIT) == (te.U.to_numpy() <= U_LIMIT))[near])))
    V = pd.DataFrame(recs)
    if V.empty:
        print("gp_validation: no rise time has 2 runs yet")
        return
    V.to_csv(HERE / "gp_validation.csv", index=False)
    print(V.groupby("tau_us").mean(numeric_only=True).round(3).to_string())


def _step(name, fn, *args):
    """One figure or table; a failure (e.g. too little data so far) is reported, the rest still run."""
    try:
        return fn(*args)
    except Exception as exc:
        print(f"landscape: {name} skipped ({type(exc).__name__}: {exc})")
        return None


def _common(fits, best):
    if len(fits) < 3:
        print("landscape: the common-origin maps need 3 rise times")
        return
    for q in ("W", "U"):
        _step(f"{q} common origin", figure_common, fits, best, q)


def make(sweep_folder, refit=False, coordinates="nodes", common_only=False):
    """Draws in this module's paper style only (matplotlib's global style is left as it was)."""
    with plt.rc_context(STYLE):
        return _make(sweep_folder, refit, coordinates, common_only)


def _search_box():
    """The (low, high) bounds of the BO's coefficients, from the runs' configs."""
    waves = [json.loads(Path(f).read_text(encoding="utf-8"))["waveform"]
             for f in glob.glob(str(SCAN / "BO_*" / "run_config_*.json"))]
    return min(w["minimum_voltage_v"] for w in waves), max(w["maximum_voltage_v"] for w in waves)


def setup(sweep_folder, refit=False, coordinates="nodes"):
    """Points the module at one sweep and returns (rows, best, fits); None if the sweep does not suit."""
    global SCAN, HERE, BASIS, AMP, REFIT, NODES, XCOLS, VCOLS, COORDS, BOX, A1, A2
    SCAN = Path(sweep_folder)
    S = pd.read_csv(SCAN / "sweep_all_runs.csv")
    fixed = ["scheme", "rise_basis", "rise_points", "amplitude_v"]
    if (S.scheme != "pu").any() or (S[fixed].nunique() > 1).any():
        print("landscape: skipped -- needs a 'pu' sweep over rise time only "
              "(one rise basis, number of rise points and amplitude)")
        return
    COORDS, BOX, A1, A2 = coordinates, None, (-2.0, 2.0), (-1.5, 1.5)
    if COORDS == "coefficients":
        if S.rise_basis.iloc[0] != "bernstein":
            print("landscape: --coordinates coefficients needs a Bernstein sweep")
            return
        BOX = _search_box()
        A1, A2 = (-4.0, 4.0), (-3.0, 3.0)  # c_k move further than the voltages they shape
    HERE = SCAN / ("landscape_coefficients" if COORDS == "coefficients" else "landscape")
    HERE.mkdir(exist_ok=True)
    BASIS, AMP, REFIT = S.rise_basis.iloc[0], float(S.amplitude_v.iloc[0]), refit
    n = int(S.rise_points.iloc[0])
    NODES = np.linspace(0, 1, n)
    XCOLS, VCOLS = [f"x{k}" for k in range(n)], [f"V{k}" for k in range(n)]
    rows, best = load()
    return rows, best, get_fits(rows)


def _make(sweep_folder, refit=False, coordinates="nodes", common_only=False):
    """Every figure and table of the module docstring for one rise-time sweep."""
    data = setup(sweep_folder, refit, coordinates)
    if data is None:
        return
    rows, best, fits = data
    if common_only:
        _common(fits, best)
        return
    pd.DataFrame([dict(tau_us=tau, n=int((rows.tau_us == tau).sum()),
                       work_noise_sd_log=np.sqrt(gw.kernel_.k2.noise_level),
                       u_noise_sd_log=np.sqrt(gu.kernel_.k2.noise_level),
                       **{f"work_ls_s{k}": l for k, l in enumerate(gw.kernel_.k1.k2.length_scale)},
                       **{f"u_ls_s{k}": l for k, l in enumerate(gu.kernel_.k1.k2.length_scale)})
                  for tau, (gw, gu) in fits.items()]).to_csv(HERE / "gp_summary.csv", index=False)
    _step("fig1_sensitivity", figure1, fits)
    shared = None
    if best.meets.sum() >= 3:  # shared axes: PCA of the feasible best shapes of all runs
        mean, comps, var, ok = pca(best)
        _step("fig2_pca", figure2, mean, comps, var, ok)
        shared = comps
    else:
        print("landscape: fig2 and the shared-axes maps need 3 runs that met the charge limit")
    local = _step("local axes", local_axes, rows)
    for q in ("W", "U"):
        for raw in (False, True):
            if shared is not None:
                _step(NAMES[(q, raw, "shared")], figure3, fits, rows, best, shared, raw, q)
            if local is not None:
                _step(NAMES[(q, raw, "local")], figure3_local, fits, rows, best, local, raw, q)
    for q in SD_NORMS:  # the uncertainty of the W and U maps
        if shared is not None:
            _step(NAMES[(q, False, "shared")], figure3, fits, rows, best, shared, False, q)
        if local is not None:
            _step(NAMES[(q, False, "local")], figure3_local, fits, rows, best, local, False, q)
    _common(fits, best)
    _step("fig4_lines", figure4, fits, best)
    _step("gp_validation", validate, fits, rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Protocol landscape of one rise-time sweep.")
    parser.add_argument("sweep_folder", type=Path)
    parser.add_argument("--refit", action="store_true", help="fit every GP again (ignore gp_fits.pkl)")
    parser.add_argument("--coordinates", choices=("nodes", "coefficients"), default="nodes",
                        help="describe a rise by its voltages at n times, or by its Bernstein coefficients")
    parser.add_argument("--common-only", action="store_true", help="only the common-origin maps (fig10, fig11)")
    args = parser.parse_args()
    make(args.sweep_folder, args.refit, args.coordinates, args.common_only)
