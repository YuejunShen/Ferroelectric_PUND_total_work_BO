"""Protocol entropy S(W) of the rise shapes (after Gingrich et al., PNAS 113, 10263
(2016)), from the measured data of a "pu" sweep: no new measurements.

Protocol space: the box BO searched (every rise coefficient in [minimum_voltage_v,
maximum_voltage_v], uniform), restricted to shapes that switch P fully (U charge
<= 1.02 x the linear rise's). Over it, per setting (basis, number of rise points,
rise time), two GPs fitted on every measured shape of the setting's runs (as in
landscape.py: Matern 5/2, one length scale per rise node, white noise): W/W_lin
(as log(W/W_lin + 0.1)) and the U-charge ratio (as log).

  X(W) = fraction of the box that is feasible and has W' < W   (cumulative, robust)
  S(W) = ln dX/dW                                              (the paper's entropy)

computed by nested sampling on the GP means. Only shapes the data vouch for
are counted: within R_TRUST correlation lengths (the W GP's length scales) of a
measured shape, where predicting a left-out run's measured shapes gives an
error of ~0.01 in W/W_lin (1 point of reduction); farther out the GPs
extrapolate (e.g. "near-optimal" shapes that never pass 0.7 V), so X is a lower
bound: the volume of near-optimal shapes as far as the measurements reach. The
shapes are ranked by f = 300 + distance if untrusted, else 100 + log U ratio
if infeasible, else W/W_lin: the sampler shrinks onto the trusted set, then the
feasible part of it (measuring both fractions of the box), then down in W.
Near the best shape W* the paper predicts X ~ (W - W*)^(n/2) for n smooth
parameters; the running exponent n_eff(eps) = 2 dlnX/dln(W - W*) is the number
of directions in which W still rises at excess eps (sloppy ones, already at the
box bounds, no longer count; an optimum on the charge limit adds 1).

Model uncertainty: the GP of each setting refitted (same hyperparameters) on its
runs leaving one out, and the sampling repeated (band = range over these).

Writes into <sweep>/protocol_entropy/:
  protocol_entropy.png/.pdf
    a  X(W): fraction of all shapes that switch fully with work below W
    b  X against the excess W - W*, log-log, with the slope n/2 of n parameters
    c  the running exponent n_eff against the excess
    d.. near-optimal shapes (W within NEAR of W*) sampled from each setting
  protocol_entropy_summary.csv   per setting: W*, measured best, feasible fraction, X at a few levels,
                                 n_eff, the random-search odds of reaching W* + NEAR
  protocol_entropy_curves.csv    X(W), S(W) per setting (full data and each leave-one-out fit)
  protocol_entropy_shapes.csv    the sampled near-optimal shapes (coefficients, W, U)
  gp_fits.pkl                    cached GP fits

python -m total_work_bo.plots.protocol_entropy <sweep folder> [--refit]
(needs scikit-learn: run it in the lab's Conda environment)
"""

import glob
import json
import pickle
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist

from ..waveform import rise_voltage
from .style import BLUE, INK, INK2, ORANGE, STYLE, WIDTH_IN, letter

NAME = "protocol_entropy"
U_LIMIT = 1.02
W_SHIFT = 0.1  # the W GP is fitted to log(W/W_lin + W_SHIFT), as in landscape.py
OFFSET = 100.0  # infeasible shapes rank above every feasible one: f = OFFSET + log U ratio
R_TRUST = 0.2  # trusted: within 0.2 correlation lengths (W GP) of a measured shape; there the
               # leave-one-run-out error of W/W_lin is ~0.01 (see the module docstring)
NEAR = 0.01  # near-optimal: W/W_lin within 0.01 of W* (1 percentage point of work reduction)
EPS_FIT = (2e-3, 2e-2)  # excess range of the n_eff fit (W/W_lin units)
COLORS = [BLUE, ORANGE, "#2f9e6e", "#8a5cc9"]


# --- data and GP fits -------------------------------------------------------

def load(folder: Path) -> pd.DataFrame:
    """Every measured shape of every finished run (with a confirmation phase)."""
    rows = []
    for f in sorted(glob.glob(str(folder / "BO_*" / "bo_history_*.csv"))):
        h = pd.read_csv(f)
        if not (h.phase == "confirmation").any():
            continue
        run = Path(f).parent
        w = json.load(open(glob.glob(str(run / "run_config_*.json"))[0]))["waveform"]
        n = sum(1 for c in h.columns if re.fullmatch(r"V\d+", c))
        d = pd.DataFrame({"run": run.name, "basis": w["rise_basis"], "n": n,
                          "tau_us": round(w["rise_time_s"] * 1e6, 3), "low": w["minimum_voltage_v"],
                          "high": w["maximum_voltage_v"], "W": h.Work_NORM, "U": h.U_charge_NORM,
                          "phase": h.phase})
        d["C"] = list(h[[f"V{k}" for k in range(n)]].to_numpy(float))
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def basis_matrix(basis, n):
    """Node voltages (n evenly spaced times, as landscape.py) = C @ B.T for coefficients C."""
    s = np.linspace(0, 1, n)
    return np.array([rise_voltage(e, s, basis) for e in np.eye(n)]).T


def fit_gp(X, y, kernel=None):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    if kernel is None:
        kernel = (ConstantKernel(1.0, (1e-3, 1e3)) * Matern(np.ones(X.shape[1]), (0.05, 50.0), nu=2.5)
                  + WhiteKernel(1e-3, (1e-6, 1.0)))
        gp = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=1, random_state=0)
    else:  # the full-data hyperparameters, kept fixed
        gp = GaussianProcessRegressor(kernel, normalize_y=True, optimizer=None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        gp.fit(X, y)
    return gp


class FastGP:
    """Mean (and sd) of a fitted sklearn GP with a C * Matern(5/2) + White kernel, vectorized."""

    def __init__(self, gp):
        k = gp.kernel_
        self.c, self.ls = k.k1.k1.constant_value, np.asarray(k.k1.k2.length_scale, float)
        self.white = k.k2.noise_level
        self.Xs = gp.X_train_ / self.ls
        self.alpha = gp.alpha_.ravel()
        self.mean0, self.std0 = float(np.ravel(gp._y_train_mean)[0]), float(np.ravel(gp._y_train_std)[0])
        self.L = gp.L_

    def _k(self, X):
        d = np.sqrt(5.0) * cdist(X / self.ls, self.Xs)
        return self.c * (1 + d + d * d / 3) * np.exp(-d)

    def mean(self, X):
        return self._k(X) @ self.alpha * self.std0 + self.mean0

    def sd(self, X):
        v = solve_triangular(self.L, self._k(X).T, lower=True)
        return np.sqrt(np.maximum(self.c + self.white - np.einsum("ij,ij->j", v, v), 0)) * self.std0


class Surrogate:
    def __init__(self, gp_w, gp_u, basis, n, low, high):
        self.gw, self.gu, self.B, self.low, self.high, self.n = FastGP(gp_w), FastGP(gp_u), basis_matrix(basis, n), low, high, n

    def evaluate(self, C):
        """(f, W/W_lin, U ratio) of coefficient rows C; f = inf outside the box."""
        X = C @ self.B.T
        D = cdist(X / self.gw.ls, self.gw.Xs)
        d5 = np.sqrt(5.0) * D
        mw = (self.gw.c * (1 + d5 + d5 * d5 / 3) * np.exp(-d5)) @ self.gw.alpha * self.gw.std0 + self.gw.mean0
        w, u = np.exp(mw) - W_SHIFT, np.exp(self.gu.mean(X))
        dmin = D.min(1)
        f = np.where(dmin > R_TRUST, 3 * OFFSET + dmin, np.where(u <= U_LIMIT, w, OFFSET + np.log(u)))
        f[((C < self.low) | (C > self.high)).any(1)] = np.inf
        return f, w, u

    def sd_w(self, C):
        return self.gw.sd(C @ self.B.T)


def get_fits(folder: Path, data: pd.DataFrame, refit=False):
    """{(basis, n, tau): {"all": (gp_w, gp_u), run_left_out: (gp_w, gp_u), ...}}, cached."""
    out_dir = folder / NAME
    out_dir.mkdir(exist_ok=True)
    cache = out_dir / "gp_fits.pkl"
    old = pickle.loads(cache.read_bytes()) if cache.exists() and not refit else {}
    fits = {}
    for (basis, n, tau), g in data.groupby(["basis", "n", "tau_us"]):
        key = (basis, n, tau, tuple(sorted(g.run.unique())), len(g))
        if key not in old:
            B = basis_matrix(basis, n)
            X = np.vstack(g.C) @ B.T
            yw, yu = np.log(g.W.to_numpy() + W_SHIFT), np.log(g.U.to_numpy())
            print(f"fitting {basis} n = {n}, tau = {tau} us ({len(g)} shapes, {g.run.nunique()} runs)", flush=True)
            full = (fit_gp(X, yw), fit_gp(X, yu))
            entry = {"all": full}
            for run in sorted(g.run.unique()):
                keep = (g.run != run).to_numpy()
                entry[run] = (fit_gp(X[keep], yw[keep], full[0].kernel_), fit_gp(X[keep], yu[keep], full[1].kernel_))
            old[key] = entry
        fits[(basis, n, tau)] = old[key]
    cache.write_bytes(pickle.dumps({k: v for k, v in old.items() if (k[0], k[1], k[2]) in fits}))
    return fits


# --- nested sampling --------------------------------------------------------

def nested(sur: Surrogate, live=1000, batch=50, steps=None, seed=0, tol=1e-4, max_iter=20000):
    """Nested sampling of f over the uniform box. Returns the dead points in order
    (f, W, U, lnX after removal, coefficients) and lnX of the feasible set."""
    rng = np.random.default_rng(seed)
    n, steps = sur.n, steps or max(30, 3 * sur.n)
    C = rng.uniform(sur.low, sur.high, (live, n))
    f, w, u = sur.evaluate(C)
    lnx, scale = 0.0, 0.5
    shrink = -np.cumsum(1.0 / (live - np.arange(batch)))  # expected ln X of the j-th removed point
    dead_f, dead_w, dead_u, dead_lnx, dead_C = [], [], [], [], []
    for _ in range(max_iter):
        order = np.argsort(f)[::-1]
        out, keep = order[:batch], order[batch:]
        threshold = f[out[-1]]
        dead_f.append(f[out]); dead_w.append(w[out]); dead_u.append(u[out]); dead_C.append(C[out])
        dead_lnx.append(lnx + shrink)
        lnx += shrink[-1]
        if np.isfinite(f[keep]).all() and f[keep].max() - f[keep].min() < tol:
            break
        # new points: constrained random walk from random survivors, f < threshold
        start = rng.choice(keep, batch)
        cur, fc, wc, uc = C[start].copy(), f[start].copy(), w[start].copy(), u[start].copy()
        cov = np.cov(C[keep].T) + 1e-12 * np.eye(n)
        Lc = np.linalg.cholesky(cov)
        accepted = 0
        for _ in range(steps):
            prop = cur + scale * rng.standard_normal((batch, n)) @ Lc.T
            fp, wp, up = sur.evaluate(prop)
            ok = fp < threshold
            cur[ok], fc[ok], wc[ok], uc[ok] = prop[ok], fp[ok], wp[ok], up[ok]
            accepted += ok.sum()
        rate = accepted / (steps * batch)
        scale *= np.exp(np.clip(rate - 0.3, -0.3, 0.3) * 2)
        C[out], f[out], w[out], u[out] = cur, fc, wc, uc
    # the remaining live points share the last X evenly
    order = np.argsort(f)[::-1]
    dead_f.append(f[order]); dead_w.append(w[order]); dead_u.append(u[order]); dead_C.append(C[order])
    dead_lnx.append(lnx + np.log1p(-np.arange(1, live + 1) / (live + 1)))
    res = dict(f=np.concatenate(dead_f), W=np.concatenate(dead_w), U=np.concatenate(dead_u),
               lnX=np.concatenate(dead_lnx), C=np.vstack(dead_C))
    feas, trusted = res["f"] < OFFSET, res["f"] < 3 * OFFSET
    res["lnX_feasible"] = res["lnX"][np.argmax(feas)] if feas.any() else -np.inf
    res["lnX_trusted"] = res["lnX"][np.argmax(trusted)] if trusted.any() else -np.inf
    return res


def lnX_at(res, W):
    """ln X at work levels W (nan below the lowest sampled W)."""
    feas = res["f"] < OFFSET
    f, lnx = res["f"][feas][::-1], res["lnX"][feas][::-1]
    return np.interp(W, f, lnx, left=np.nan, right=lnx[-1])


def curves(res, w_grid):
    """ln X(W) on w_grid (feasible shapes with W' < W) and S(W) = ln dX/dW."""
    feas = res["f"] < OFFSET
    f, lnx = res["f"][feas][::-1], res["lnX"][feas][::-1]  # increasing W, increasing lnX
    lnX = np.interp(w_grid, f, lnx, left=np.nan, right=lnx[-1])
    # dX/dW from the prior mass of each dead point, histogrammed on w_grid
    mass = -np.diff(np.exp(np.concatenate([[res["lnX_feasible"] + 1e-12], res["lnX"][feas]])))
    hist, _ = np.histogram(res["f"][feas], bins=w_grid, weights=np.abs(mass))
    with np.errstate(divide="ignore"):
        S = np.log(hist / np.diff(w_grid))
    return lnX, S


def running_exponent(eps, lnX, width=0.35):
    """2 dlnX/dln(eps) by a local linear fit over +- width in ln(eps)."""
    le = np.log(eps)
    out = np.full(len(eps), np.nan)
    for i in range(len(eps)):
        m = np.abs(le - le[i]) <= width
        m &= np.isfinite(lnX)
        if m.sum() >= 4:
            out[i] = 2 * np.polyfit(le[m], lnX[m], 1)[0]
    return out


# --- the analysis -----------------------------------------------------------

def analyse(folder: Path, refit=False, seed=0):
    data = load(folder)
    fits = get_fits(folder, data, refit)
    results = {}
    for (basis, n, tau), entry in fits.items():
        g = data[(data.basis == basis) & (data.n == n) & (data.tau_us == tau)]
        low, high = g.low.iloc[0], g.high.iloc[0]
        out = {}
        for label, (gw, gu) in entry.items():
            sur = Surrogate(gw, gu, basis, n, low, high)
            res = nested(sur, seed=seed)
            if label == "all":
                near = res["f"] < res["f"].min() + NEAR
                idx = np.flatnonzero(near)
                pick = idx[np.linspace(0, len(idx) - 1, min(len(idx), 400)).astype(int)]
                res["sd_W"] = np.full(len(res["f"]), np.nan)
                sub = np.unique(np.concatenate([np.flatnonzero(res["f"] < OFFSET)[::20], pick]))
                res["sd_W"][sub] = sur.sd_w(res["C"][sub])
                res["near_idx"] = pick
            out[label] = res
            print(f"  {basis} n = {n} tau = {tau} [{label}]: W* = {res['f'].min():.4f}, ln X_trusted = "
                  f"{res['lnX_trusted']:.2f}, ln X_feasible = {res['lnX_feasible']:.2f}, "
                  f"final ln X = {res['lnX'].min():.1f}", flush=True)
        runs = g.drop_duplicates("run")
        best = []  # each run's lowest measured feasible W (confirmation phases excluded)
        for run in runs.run:
            r = g[(g.run == run) & (g.U <= U_LIMIT) & g.phase.isin(["random initial", "BO optimization"])]
            best.append(r.W.min())
        results[(basis, n, tau)] = dict(fits=out, measured_best=np.array(best), low=low, high=high)
    return results


def draw(folder: Path, results):
    out_dir = folder / NAME
    keys = sorted(results, key=lambda k: (k[2], k[0], k[1]))
    color = {k: COLORS[i % len(COLORS)] for i, k in enumerate(keys)}
    w_grid = np.geomspace(0.05, 20, 1200)
    eps_grid = np.geomspace(1e-4, 3, 300)
    summary, curve_rows, shape_rows = [], [], []

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(WIDTH_IN, 4.6))
        gs = fig.add_gridspec(2, 3 * len(keys), left=0.075, right=0.985, top=0.965, bottom=0.085,
                              hspace=0.45, wspace=1.4)
        third = len(keys)
        a = fig.add_subplot(gs[0, 0:third])
        b = fig.add_subplot(gs[0, third:2 * third])
        c = fig.add_subplot(gs[0, 2 * third:])
        shape_axes = [fig.add_subplot(gs[1, 3 * i:3 * i + 3]) for i in range(len(keys))]
        log10 = 1 / np.log(10)

        for key, sax in zip(keys, shape_axes):
            basis, n, tau = key
            col, R = color[key], results[key]
            full = R["fits"]["all"]
            wstar = full["f"].min()
            lnX, S = curves(full, w_grid)
            loo = [curves(r, w_grid)[0] for lab, r in R["fits"].items() if lab != "all"]
            lab = f"{n} rise points" if len({k[0] for k in keys}) == 1 else f"{basis}, n = {n}"

            # a: X(W), with the range over the leave-one-run-out fits
            ok = np.isfinite(lnX)
            a.plot(w_grid[ok], lnX[ok] * log10, color=col, lw=1.2, label=lab)
            if loo:
                L = np.vstack(loo)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    lo, hi = np.nanmin(L, 0), np.nanmax(L, 0)
                m = np.isfinite(lo) & np.isfinite(hi)
                a.fill_between(w_grid[m], lo[m] * log10, hi[m] * log10, color=col, alpha=0.15, lw=0)
            for wb in R["measured_best"]:
                a.plot(wb, 0.965, marker="v", color=col, ms=3.2, mew=0, transform=a.get_xaxis_transform())

            # b, c: against the excess over W*
            eps = eps_grid
            lnXe = lnX_at(full, wstar + eps)
            b.plot(eps, lnXe * log10, color=col, lw=1.2)
            fitm = (eps >= EPS_FIT[0]) & (eps <= EPS_FIT[1])
            n_loo = []
            for lab_r, r in R["fits"].items():
                if lab_r == "all":
                    continue
                le = lnX_at(r, r["f"].min() + eps)
                b.plot(eps, le * log10, color=col, lw=0.4, alpha=0.6)
                m2 = fitm & np.isfinite(le)
                if m2.sum() > 3:
                    n_loo.append(2 * np.polyfit(np.log(eps[m2]), le[m2], 1)[0])
            anchor = np.interp(1e-2, eps, lnXe)
            ref = anchor + n / 2 * np.log(eps / 1e-2)
            band = (eps > 1.5e-3) & (eps < 0.08)
            b.plot(eps[band], ref[band] * log10, color=col, lw=0.7, ls=(0, (1, 1.2)))
            c.plot(eps, running_exponent(eps, lnXe), color=col, lw=1.2)
            c.axhline(n, color=col, lw=0.6, ls=(0, (4, 2)))
            m1 = fitm & np.isfinite(lnXe)
            n_fit = 2 * np.polyfit(np.log(eps[m1]), lnXe[m1], 1)[0]

            # d..: near-optimal shapes
            s = np.linspace(0, 1, 200)
            idx = full["near_idx"]
            rng = np.random.default_rng(0)
            show = rng.choice(idx, min(len(idx), 120), replace=False)
            for i in show:
                sax.plot(s, rise_voltage(full["C"][i], s, basis), color=col, lw=0.35, alpha=0.35)
            ibest = int(np.argmin(full["f"]))
            sax.plot(s, rise_voltage(full["C"][ibest], s, basis), color=INK, lw=1.1, label="lowest-W shape (GP)")
            sax.plot(s, s * 2.0, color=INK2, lw=0.8, ls="--", label="linear rise")
            sax.set_xlim(0, 1)
            sax.set_ylim(R["low"] - 0.1, R["high"] + 0.1)
            sax.set_xlabel(r"Normalized time in P rise $t/\tau$")
            sax.set_title(f"{lab}: shapes within {100 * NEAR:g} point of $W^*$", fontsize=7, pad=3)
            for i in idx:
                C = full["C"][i]
                shape_rows.append(dict(basis=basis, rise_points=n, tau_us=tau, W_over_Wlin=full["W"][i],
                                       U_ratio=full["U"][i], **{f"V{k}": C[k] for k in range(n)}))

            def X_at(level):
                return float(lnX_at(full, np.array([level]))[0] * log10)

            summary.append(dict(
                basis=basis, rise_points=n, tau_us=tau, runs=len(R["measured_best"]),
                W_star_gp=wstar, measured_best_mean=np.mean(R["measured_best"]),
                measured_best_min=np.min(R["measured_best"]),
                log10_X_trusted_feasible=full["lnX_feasible"] * log10,
                log10_X_better_than_linear=X_at(1.0),
                log10_X_within_2pt=X_at(wstar + 0.02), log10_X_within_1pt=X_at(wstar + 0.01),
                log10_X_within_0p5pt=X_at(wstar + 0.005),
                random_search_tries_within_1pt=10 ** -X_at(wstar + 0.01),
                n_eff_fit=n_fit, n_eff_loo_min=min(n_loo) if n_loo else np.nan,
                n_eff_loo_max=max(n_loo) if n_loo else np.nan,
                eps_fit=f"{EPS_FIT[0]:g}-{EPS_FIT[1]:g}",
                log10_X_trusted=full["lnX_trusted"] * log10,
                near_shapes_sd_W_median=float(np.nanmedian(full["sd_W"][full["near_idx"]]))))
            for lab_r, r in R["fits"].items():
                lr, Sr = curves(r, w_grid)
                curve_rows.append(pd.DataFrame(dict(basis=basis, rise_points=n, tau_us=tau, fit=lab_r,
                                                    W_over_Wlin=w_grid, log10_X=lr * log10,
                                                    S=np.append(Sr, np.nan))))

        a.set_xscale("log")
        a.set_xlim(0.1, 10)
        a.axvline(1.0, color=INK2, lw=0.5, ls=":")
        a.text(1.06, 0.03, "linear rise", transform=a.get_xaxis_transform(), fontsize=5.6, color=INK2)
        a.set_xlabel(r"Work $W/W_{\mathrm{lin}}$")
        a.set_ylabel(r"$\log_{10} X(W)$: share of shapes" + "\nswitching fully with work < W")
        a.legend(loc="lower right", frameon=False, handlelength=1.6, borderaxespad=0.3, labelspacing=0.25)
        a.text(0.3, 0.42, "▼ each run's measured best\nband: leave one run out\n"
               f"counted: shapes within {R_TRUST:g} correlation\nlengths of a measured shape",
               transform=a.transAxes, va="top", fontsize=5.4, color=INK2)
        b.set_xscale("log")
        b.set_xlim(1e-4, 3)
        b.set_xlabel(r"Excess work $(W - W^*)/W_{\mathrm{lin}}$")
        b.set_ylabel(r"$\log_{10} X$")
        b.text(0.97, 0.04, "dotted: slope n/2\nthin: leave one run out", transform=b.transAxes, ha="right",
               va="bottom", fontsize=5.4, color=INK2)
        c.set_xscale("log")
        c.set_xlim(1e-4, 3)
        c.set_ylim(0, 2.2 * max(k[1] for k in keys))
        c.set_xlabel(r"Excess work $(W - W^*)/W_{\mathrm{lin}}$")
        c.set_ylabel(r"$n_{\mathrm{eff}} = 2\,d\ln X/d\ln(W-W^*)$")
        c.text(0.97, 0.97, "dashed: number of rise points n", transform=c.transAxes, ha="right", va="top",
               fontsize=5.4, color=INK2)
        for ax in shape_axes[1:]:
            ax.tick_params(labelleft=False)
        shape_axes[0].set_ylabel("Programmed voltage (V)")
        shape_axes[0].legend(loc="upper left", frameon=False, handlelength=1.6, borderaxespad=0.3, fontsize=5.6)
        for ax in [a, b, c] + shape_axes:
            ax.grid(True, lw=0.3, color="#e3e3e3")
            ax.set_axisbelow(True)
        for ax, t in zip([a, b, c] + shape_axes, "abcdefgh"):
            letter(ax, t, -0.22 if ax in (a, b, c) else -0.08)
        fig.align_ylabels()
        for ext, kw in ((".png", {"dpi": 300}), (".pdf", {})):
            fig.savefig(out_dir / f"{NAME}{ext}", **kw)
        plt.close(fig)
    print(out_dir / f"{NAME}.png")
    pd.DataFrame(summary).to_csv(out_dir / f"{NAME}_summary.csv", index=False)
    pd.concat(curve_rows).to_csv(out_dir / f"{NAME}_curves.csv", index=False)
    pd.DataFrame(shape_rows).to_csv(out_dir / f"{NAME}_shapes.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(pd.DataFrame(summary).round(4).to_string(index=False))


def make(folder: Path, refit=False):
    results = analyse(folder, refit)
    pickle.dump(results, open(folder / NAME / "nested_results.pkl", "wb"))
    draw(folder, results)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    make(Path(args[0]), refit="--refit" in sys.argv)
