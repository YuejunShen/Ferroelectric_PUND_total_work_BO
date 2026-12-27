"""SI figure: slopes of the lowest Work along the two axes of the work surface.

    python -m total_work_bo.plots.work_derivatives <folder with the switching_cost_*.csv> --u0 <u0_summary.csv>
        [--area 4e-10] [--out <folder>]

  a  marginal voltage: the extra Work per extra switched charge, dW / (A dQ), against the amount switched. The net
     switched charge at 100 % is Q = U_0V - U_linear of that rise time.
  b  local exponent -dlnW / dln(rise time) at a fixed amount switched (1: Work falls as 1/tau; 0: no gain).
Lines: slope of the smooth fit (work_surface.py). Points: plain differences of the lowest measured Work, between
the levels of BANDS (a) or between neighbouring rise times (b), without any smoothing.
Writes work_derivatives.png/.pdf and work_derivatives.csv (the points).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import work_surface as ws
from .style import INK, INK2, STYLE, WIDTH_IN, letter, save, tau_colors

BANDS = (0.1, 0.3, 0.5, 0.7, 0.9, 0.97, 0.995)
FIXED = {0.5: "#8dbcee", 0.75: "#257de0", 0.9: "#17509a", 0.99: "#0a2342"}


def make(folder: Path, u0_file: Path, area: float = 4e-10, out: Path | None = None):
    folder, out = Path(folder), Path(out or folder)
    bound = pd.read_csv(folder / "switching_cost_bound.csv")
    linear = pd.read_csv(folder / "switching_cost_summary.csv").set_index("rise_time_us")["linear_work_pJ"]
    points = {t: ws.corners(b, linear[t]) for t, b in bound[bound["direction"] == "up"].groupby("rise_time_us")}
    u0 = pd.read_csv(u0_file)
    charge = dict(zip(u0["rise_time_us"].round(2), (u0["U_P_at_0V_C_m2"] - u0["U_linear_C_m2"]) * area * 1e12))  # pC
    model, taus = ws.fit(points), sorted(points)
    lowest = lambda t, s: points[t][1][np.searchsorted(points[t][0], s)]  # lowest Work with at least s switched
    colors, rows = tau_colors(taus), []
    with plt.rc_context(STYLE):
        fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH_IN * 0.8, 2.5))
        fig.subplots_adjust(left=0.08, right=0.985, bottom=0.15, top=0.96, wspace=0.27)
        s = np.linspace(0.03, 0.99, 193)
        for t in taus:
            work = ws.evaluate(model, [t], s)[0]
            a.plot(100 * s, np.gradient(work, s) / charge[t], color=colors[t], lw=1, label=f"{t:.3g}")
            for low, high in zip(BANDS[:-1], BANDS[1:]):
                slope = (lowest(t, high) - lowest(t, low)) / (high - low) / charge[t]
                a.plot(50 * (low + high), slope, "o", color=colors[t], ms=2.6, mew=0)
                rows.append(dict(kind="marginal voltage (V)", rise_time_us=t, switched_from=low, switched_to=high, value=slope))
        a.axhline(0, color=INK2, lw=0.4)
        a.set(xlim=(0, 101), xlabel="Net switched by P (% of linear)", ylabel="Marginal voltage dW/dQ (V)", ylim=(-0.1, 4.2))
        a.legend(title="τ (µs)", title_fontsize=6, frameon=False, loc="upper left", labelspacing=0.25)
        tau = np.geomspace(taus[0], taus[-1], 121)
        for level, color in FIXED.items():
            work = ws.evaluate(model, tau, [level])[:, 0]
            b.plot(tau, -np.gradient(np.log(work), np.log(tau)), color=color, lw=1, label=f"{100 * level:g} %")
            for t1, t2 in zip(taus[:-1], taus[1:]):
                value = -np.log(lowest(t2, level) / lowest(t1, level)) / np.log(t2 / t1)
                b.plot(np.sqrt(t1 * t2), value, "o", color=color, ms=2.6, mew=0)
                rows.append(dict(kind="exponent", rise_time_us=np.sqrt(t1 * t2), switched_from=level, switched_to=level, value=value))
        b.axhline(0, color=INK2, lw=0.4)
        b.set(xscale="log", xlabel="Rise time τ (µs)", ylabel=r"Local exponent $-$dln$W$/dlnτ")
        b.set_xticks(taus, [f"{t:.3g}" for t in taus])
        b.minorticks_off()
        b.legend(title="Switched", title_fontsize=6, frameon=False, loc="upper right", labelspacing=0.25)
        letter(a, "a", -0.1)
        letter(b, "b", -0.12)
        save(fig, "work_derivatives", out)
        plt.close(fig)
    table = pd.DataFrame(rows)
    table.to_csv(out / "work_derivatives.csv", index=False)
    v = table[table["kind"].str.startswith("marg")]
    print(v.pivot(index="rise_time_us", columns="switched_from", values="value").round(2).to_string())
    e = table[table["kind"] == "exponent"]
    print(e.pivot(index="rise_time_us", columns="switched_from", values="value").round(2).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Slopes of the lowest Work: along the amount switched and the rise time.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--u0", type=Path, required=True)
    parser.add_argument("--area", type=float, default=4e-10, help="electrode area, m^2")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    make(args.folder, args.u0, args.area, args.out)
