"""The main figure as a folder that needs nothing else: data/ (one CSV per panel), plot_main_figure.py and README.md.

Written by main_figure.py --package <folder>. The script and the README are copied from paper_figures/main_figure.
"""
import shutil
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DATA_ROOT
from . import landscape as ls, work_surface as ws

TEMPLATE = Path(__file__).resolve().parents[2] / "paper_figures" / "main_figure"


def write(folder: Path, sources: dict, taus, fits, best, origin, P, explained, linear, linear_at, stars, at, every,
          lims, box, table, shapes, bound, summary, points, model):
    folder = Path(folder)
    data = folder / "data"
    data.mkdir(parents=True, exist_ok=True)

    def save(name, frame):
        frame.to_csv(data / f"{name}.csv", index=False, float_format="%.8g")

    G1, G2 = (g.ravel() for g in np.meshgrid(np.linspace(*lims[0], 141), np.linspace(*lims[1], 141)))
    X = origin + G1[:, None] * P[0] + G2[:, None] * P[1]
    C = ls.controls_of(X)
    maps = pd.DataFrame({"PC1_V": G1, "PC2_V": G2, "beyond_search_range_V": np.maximum(C - box[1], box[0] - C).max(axis=1)})
    for tau in taus:
        maps[f"W_over_Wlin_{tau:g}us"], maps[f"model_sd_{tau:g}us"], maps[f"QU_over_QUlin_{tau:g}us"] = ls.predict(fits[tau], X)
    save("panels_abcd_maps", maps)

    rows = [dict(shape="linear rise", rise_time_us=np.nan, PC1_V=linear_at[0], PC2_V=linear_at[1], W_over_Wlin=1.0,
                 QU_over_QUlin=1.0, net_switched_pct=100.0)]
    for tau in taus:
        b, zero, p = ls.best_of(best, tau).iloc[0], summary.loc[tau, "U_0V_over_linear"], at[every.index(tau)]
        rows.append(dict(shape="best shape", rise_time_us=tau, PC1_V=p[0], PC2_V=p[1], W_over_Wlin=b.W, QU_over_QUlin=b.U,
                         net_switched_pct=100 * (zero - b.U) / (zero - 1)))
    save("markers", pd.DataFrame(rows))

    s = np.linspace(0, 1, 101)
    parts = []
    for b1 in np.arange(-2.5, 2.51, 0.5):
        for b2 in np.arange(-1.5, 1.51, 0.3):
            shape = origin + b1 * P[0] + b2 * P[1]
            c = ls.controls_of(shape[None])[0]
            if (c >= box[0]).all() and (c <= box[1]).all():
                parts.append(pd.DataFrame({"PC1_V": round(b1, 6), "PC2_V": round(b2, 6), "t_over_tau": s,
                                           "V_P": ls.shape_curve(shape, s), "V_P_linear": ls.shape_curve(linear, s)}))
    save("panel_e_waveforms", pd.concat(parts))
    s = np.linspace(0, 1, 201)
    save("panel_e_inset_PC_waveforms", pd.DataFrame({"t_over_tau": s, "PC1": ls.shape_curve(P[0], s), "PC2": ls.shape_curve(P[1], s)}))
    pca = pd.DataFrame({"component": [f"PC{i + 1}" for i in range(len(explained))], "explained_variance_pct": explained})
    for k, t in enumerate(ls.NODES):  # the shapes are described by their voltages at these times
        pca[f"V_at_t_{t:.3f}"] = [P[0][k], P[1][k]] + [np.nan] * (len(pca) - 2)
    mean = {"component": "mean shape (origin)", **{f"V_at_t_{t:.3f}": origin[k] for k, t in enumerate(ls.NODES)}}
    save("pca", pd.concat([pd.DataFrame([mean]), pca], ignore_index=True)[pca.columns])

    test = table.rename(columns={"Work_NORM": "W_measured", "W_predicted": "W_predicted", "U_charge_NORM": "QU_measured",
                                 "U_predicted": "QU_predicted", **{v: f"c{k + 1}_V" for k, v in enumerate(ls.VCOLS)}})
    test["shown"] = test["reliable"] & (test["W_measured"] < 1.2)
    first = ["rise_time_us", "QU_measured", "QU_predicted", "W_measured", "W_predicted", "reliable", "shown"]
    save("panels_fg_test_shapes", test[first + [c for c in test if c not in first]])

    def cost(d):
        return pd.DataFrame({"rise_time_us": d["rise_time_us"], "net_switched_pct": 100 * d["switched"],
                             "W_over_Wlin": d["Work_NORM"], "QU_over_QUlin": d["U_charge_NORM"]})
    save("panels_hi_measured_shapes", cost(shapes[shapes["rise_time_us"].isin(taus) & (shapes["switched"] > -0.05)]))
    up = bound[bound["rise_time_us"].isin(taus) & (bound["direction"] == "up")]
    save("panels_hi_lowest_work", cost(up.sort_values(["rise_time_us", "switched"])))

    tau, sw = np.geomspace(every[0], every[-1], 121), np.r_[np.linspace(0, 0.9, 91), np.linspace(0.905, ws.TOP, 19)]
    for name, t in (("panel_j_surface", tau), ("panel_j_lines", np.array(every))):
        save(name, pd.DataFrame({"rise_time_us": np.repeat(t, sw.size), "net_switched_pct": np.tile(100 * sw, len(t)),
                                 "work_pJ": ws.evaluate(model, t, sw).ravel()}))
    save("panel_j_points", pd.concat([pd.DataFrame({"rise_time_us": t, "net_switched_pct": 100 * points[t][0][1:],
                                                    "work_pJ": points[t][1][1:]}) for t in every]))

    def inside(path):
        path = Path(path).resolve()
        return path.relative_to(DATA_ROOT.resolve()).as_posix() if DATA_ROOT.resolve() in path.parents else str(path)
    lines = [f"Exported {date.today()}. Measured data behind these files, in the data folder (same folders on Google Drive):", ""]
    (data / "SOURCES.txt").write_text("\n".join(lines + [f"{k}: {inside(v)}" for k, v in sources.items()]) + "\n", encoding="utf-8")
    for name in ("plot_main_figure.py", "README.md"):
        if (TEMPLATE / name).resolve() != (folder / name).resolve():
            shutil.copy2(TEMPLATE / name, folder / name)
    print("package:", folder)
