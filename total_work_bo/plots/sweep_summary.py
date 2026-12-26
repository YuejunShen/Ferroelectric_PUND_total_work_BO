"""Best protocol of every setting in a sweep folder, as tables and plots.

A run's result is its confirmed best protocol (rank 1 of
confirm_summary_<timestamp>.csv: mean over its confirmation repeats); runs
made with confirm_top = 0 fall back to their single best feasible BO
measurement. Unfinished runs are skipped. Among the repeats of one setting,
the best run is the one with the highest Work reduction, preferring runs
whose confirmed constraint charge (schemes.py: "pu" U_charge, "cycle"
Reset_charge; columns charge_* in the tables) met the limit.

Written into the sweep folder:
- sweep_all_runs.csv, sweep_best_per_setting.csv
- sweep_work_reduction.png: reduction vs x (hollow: every run; line: best run)
- sweep_work_charge_absolute.png: Work (log-log, power-law fit in
  sweep_power_law_fit.csv) and the constraint charge vs x, best protocol vs linear rise
- sweep_best_shapes_overlay.png / sweep_best_shapes_normalized.png: each
  setting's best protocol -- P rise voltage, I_P and integral(I_P dt)/area --
  vs time and vs t/tau over the whole rise window, linear rise dashed.
"""

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, LogLocator, NullFormatter

from ..config import data_path
from ..picks import hand_picks
from ..schemes import SCHEMES

SETTINGS = ["rise_basis", "rise_points", "rise_time_s", "amplitude_v"]
LABELS = {"rise_basis": "Rise basis", "rise_points": "Number of rise points",
          "rise_time_s": "Rise time (us)", "amplitude_v": "Amplitude (V)"}
SYMBOLS = {"rise_time_s": "τ", "amplitude_v": "V", "rise_points": "n"}  # x in the power-law labels
SERIES_COLORS = ["#2a78d6", "#eb6834", "#2f9e6e", "#8a5cc9", "#c9a227"]
X_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]  # light -> dark with x


def _name(setting: str) -> str:
    return LABELS[setting].split(" (")[0]


def _format(setting: str, value) -> str:
    if setting == "rise_time_s":
        return f"{value * 1e6:g} us"
    if setting == "amplitude_v":
        return f"{value:g} V"
    return str(value)


def _mean_sem(values: pd.Series) -> tuple[float, float]:
    sem = values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else np.nan
    return float(values.mean()), float(sem)


def _run_result(run_dir: Path, timestamp: str, cfg: dict, history: pd.DataFrame, pick: int | None = None) -> dict | None:
    """The run's best protocol: confirmed, or its single best feasible BO row.
    pick: the confirmed candidate to use instead of the top-ranked one (picks.py)."""
    names = [f"V{i}" for i in range(int(cfg["bo"]["rise_points"]))]
    scheme = SCHEMES[cfg["waveform"].get("scheme", "pu")]
    summary_path = run_dir / f"confirm_summary_{timestamp}.csv"
    if summary_path.exists():
        ranked = pd.read_csv(summary_path).sort_values("rank")
        best = (ranked if pick is None else ranked[ranked["candidate"] == pick]).iloc[0]
        repeats = history[(history["phase"] == "confirmation") & (history["candidate"] == best["candidate"])]
        linear = history[history["phase"] == "confirmation reference"]
        work, work_sem = _mean_sem(repeats["Work"])
        linear_work, linear_work_sem = _mean_sem(linear["Work"])
        charge, charge_sem = _mean_sem(repeats[scheme.constraint])
        linear_charge, linear_charge_sem = _mean_sem(linear[scheme.constraint])
        return {"result": "confirmed", "work_reduction_pct": float(best["work_reduction_pct"]),
                "work_reduction_sem_pct": 100.0 * float(best["Work_NORM_sem"]),
                "charge_NORM": float(best[f"{scheme.norm}_mean"]), "meets_target": bool(best["meets_target"]),
                "n_repeats": int(best["n"]), "candidate": int(best["candidate"]),
                "source_evaluation": int(best["source_evaluation"]),
                "work_j": work, "work_sem_j": work_sem, "linear_work_j": linear_work, "linear_work_sem_j": linear_work_sem,
                "charge": charge, "charge_sem": charge_sem, "linear_charge": linear_charge,
                "linear_charge_sem": linear_charge_sem, **{name: float(best[name]) for name in names},
                "rise_files": list(repeats["rise_file"]), "linear_rise_files": list(linear["rise_file"])}
    if cfg["bo"]["confirm_top"] > 0:
        return None  # stopped before the confirmation finished
    bo = history[~history["phase"].astype(str).str.startswith("confirmation")]
    feasible = bo[bo["feasible"].astype(str).str.lower().eq("true")]
    if feasible.empty:
        return None
    row = feasible.loc[feasible["Work_NORM"].idxmin()]
    linear = bo[bo["phase"].isin(["linear rise", "linear reference"])]
    return {"result": "single BO measurement", "work_reduction_pct": 100.0 * (1.0 - float(row["Work_NORM"])),
            "work_reduction_sem_pct": np.nan, "charge_NORM": float(row[scheme.norm]), "meets_target": True,
            "n_repeats": 1, "candidate": np.nan, "source_evaluation": int(row["evaluation"]),
            "work_j": float(row["Work"]), "work_sem_j": np.nan, "linear_work_j": float(row["WORK_SCALE"]),
            "linear_work_sem_j": np.nan, "charge": float(row[scheme.constraint]), "charge_sem": np.nan,
            "linear_charge": float(row[scheme.target]), "linear_charge_sem": np.nan,
            **{name: float(row[name]) for name in names},
            "rise_files": [row["rise_file"]], "linear_rise_files": list(linear["rise_file"][:1])}


def load_runs(sweep_folder: Path) -> pd.DataFrame:
    """One row per finished run: its settings and best protocol."""
    records, picks = [], hand_picks(sweep_folder)
    for run_dir in sorted(p for p in sweep_folder.iterdir() if p.is_dir()):
        config_files = list(run_dir.glob("run_config_*.json"))
        if not config_files:
            continue
        cfg = json.loads(config_files[0].read_text())
        timestamp = config_files[0].stem.removeprefix("run_config_")
        history_path = run_dir / f"bo_history_{timestamp}.csv"
        if not history_path.exists():
            print(f"  skipping {run_dir.name}: no history")
            continue
        history = pd.read_csv(history_path)
        bo_rows = int((history["phase"] == "BO optimization").sum())
        if bo_rows < cfg["bo"]["bo_steps"]:
            print(f"  skipping {run_dir.name}: unfinished ({bo_rows}/{cfg['bo']['bo_steps']} BO steps)")
            continue
        result = _run_result(run_dir, timestamp, cfg, history, picks.get(run_dir.name))
        if result is None:
            print(f"  skipping {run_dir.name}: no confirmation summary or no feasible row")
            continue
        waveform = cfg["waveform"]
        result["rise_files"] = ";".join(str(run_dir / name) for name in result["rise_files"])
        result["linear_rise_files"] = ";".join(str(run_dir / name) for name in result["linear_rise_files"])
        records.append({"scheme": waveform.get("scheme", "pu"),
                        "charge_quantity": SCHEMES[waveform.get("scheme", "pu")].constraint,
                        "rise_basis": waveform["rise_basis"], "rise_points": int(cfg["bo"]["rise_points"]),
                        "rise_time_s": float(waveform["rise_time_s"]), "amplitude_v": float(waveform["amplitude_v"]),
                        "electrode_area_m2": float(cfg["device"]["electrode_area_m2"]),
                        "sweep_tag": cfg.get("sweep_tag", ""), "run_folder": run_dir.name,
                        "run_config": config_files[0].name, **result, "hand_picked": run_dir.name in picks})
    if not records:
        raise ValueError(f"No finished runs in {sweep_folder}")
    return pd.DataFrame(records)


def best_per_setting(runs: pd.DataFrame, settings: list[str]) -> pd.DataFrame:
    ordered = runs.sort_values(["meets_target", "hand_picked", "work_reduction_pct"], ascending=[False, False, False])
    return ordered.groupby(settings, sort=True).head(1).sort_values(settings).reset_index(drop=True)


def _mean_rise(files: str, area_m2: float):
    """Time, voltage, I_P and integral(I_P dt)/area averaged over the rise
    files, over the whole rise window."""
    traces = [pd.read_csv(data_path(path)) for path in files.split(";") if path]
    t = traces[0]["rise_time_s"].to_numpy()
    voltage, current = (np.mean([trace[column].to_numpy() for trace in traces], axis=0)
                        for column in ("rise_voltage_v", "rise_current_a"))
    charge = np.concatenate([[0.0], np.cumsum(0.5 * (current[1:] + current[:-1]) * np.diff(t))])
    return t, voltage, current, charge / area_m2


def _save(figure, output_path: Path, attempts: int = 5) -> Path:
    """savefig, retrying while another program briefly holds the file (Windows OSError)."""
    for attempt in range(attempts):
        try:
            figure.savefig(output_path, dpi=200)
            break
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(1.0)
    plt.close(figure)
    return output_path


def _x_values(runs: pd.DataFrame, x: str) -> pd.Series:
    return runs[x] * 1e6 if x == "rise_time_s" else runs[x]


def _groups(runs: pd.DataFrame, x: str, series: str | None):
    """(index, series value, color, x offset) per series, offsets side by side at each x."""
    values = sorted(runs[series].unique()) if series else [None]
    spacing = np.diff(np.sort(_x_values(runs, x).unique().astype(float))) if runs[x].dtype != object else []
    step = 0.08 * (spacing.min() if len(spacing) else 1.0)
    for index, value in enumerate(values):
        yield value, SERIES_COLORS[index % len(SERIES_COLORS)], (index - (len(values) - 1) / 2) * step, step


def plot_reduction(runs, best, x, series, output_path: Path) -> Path:
    figure, axis = plt.subplots(figsize=(7.5, 5))
    for value, color, offset, _ in _groups(runs, x, series):
        subset = runs if series is None else runs[runs[series] == value]
        chosen = best if series is None else best[best[series] == value]
        axis.scatter(_x_values(subset, x) + offset, subset["work_reduction_pct"], s=40,
                     facecolors="none", edgecolors=color, linewidths=1.2, zorder=2)
        label = "Best run per setting" if series is None else f"{_name(series)} {_format(series, value)}: best run"
        axis.errorbar(_x_values(chosen, x) + offset, chosen["work_reduction_pct"],
                      yerr=chosen["work_reduction_sem_pct"].fillna(0.0), color=color, marker="o",
                      markersize=8, linewidth=2, capsize=4, zorder=3, label=label)
        # Best runs whose U charge did not meet the limit: crossed out.
        missed = chosen[~chosen["meets_target"]]
        axis.scatter(_x_values(missed, x) + offset, missed["work_reduction_pct"], marker="x", s=120,
                     color="tab:red", zorder=4)
    axis.scatter([], [], s=40, facecolors="none", edgecolors="0.4", label="Each run")
    if not best["meets_target"].all():
        axis.scatter([], [], marker="x", s=120, color="tab:red", label="charge beyond the limit")
    axis.axhline(0.0, color="0.55", linestyle="--", linewidth=1, label="Linear rise (0 %)", zorder=1)
    axis.set_xticks(sorted(_x_values(runs, x).unique()))
    confirmed = (runs["result"] == "confirmed").all()
    axis.set(xlabel=LABELS[x], ylabel="Total work reduction vs linear rise (%)",
             title="Confirmed best protocol per run (mean ± s.e.m. of repeats)" if confirmed
             else "Best Work reduction per run")
    axis.grid(True, alpha=0.3)
    axis.legend(loc="best", fontsize=9)
    figure.tight_layout()
    return _save(figure, output_path)


def _energy_unit(values: pd.Series) -> tuple[float, str]:
    """Scale and unit that put the typical Work between 1 and 1000."""
    exponent = 3 * int(np.floor(np.log10(np.nanmedian(np.abs(values))) / 3))
    exponent = min(max(exponent, -15), 0)
    return 10.0 ** -exponent, {0: "J", -3: "mJ", -6: "uJ", -9: "nJ", -12: "pJ", -15: "fJ"}[exponent]


def _power_law(x_values, y_values) -> dict:
    """Least-squares log y = log A + alpha log x, with standard errors (NaN
    with fewer than 4 points) and R^2 in log space."""
    log_x, log_y = np.log(np.asarray(x_values, float)), np.log(np.asarray(y_values, float))
    if len(log_x) > 3:
        (alpha, log_a), cov = np.polyfit(log_x, log_y, 1, cov=True)
        alpha_err, log_a_err = np.sqrt(np.diag(cov))
    else:
        alpha, log_a = np.polyfit(log_x, log_y, 1)
        alpha_err = log_a_err = np.nan
    residual = log_y - (log_a + alpha * log_x)
    a = np.exp(log_a)
    return {"alpha": alpha, "alpha_err": alpha_err, "A": a, "A_err": a * log_a_err,
            "r2": 1.0 - np.sum(residual ** 2) / np.sum((log_y - log_y.mean()) ** 2), "n_points": len(log_x)}


def plot_absolute(runs, best, x, series, output_path: Path) -> Path:
    """Work (top, log-log, best run per setting, power-law fit) and the
    constraint charge (bottom, every run's best protocol averaged), each
    against the linear rise."""
    fits = []
    scale, unit = _energy_unit(pd.concat([runs["work_j"], runs["linear_work_j"]]))
    # (column, its s.e.m., linear-rise column, scale, y label, solid line averages every run?)
    panels = (("work_j", "work_sem_j", "linear_work_j", scale, f"Total work ({unit})", False),
              ("charge", "charge_sem", "linear_charge", 1.0,
               SCHEMES[runs["scheme"].iloc[0]].constraint_label.replace("^2", "²"), True))
    numeric = runs[x].dtype != object
    figure, axes = plt.subplots(2, 1, figsize=(7.5, 8.5), sharex=True)
    for axis, (column, sem, linear, factor, ylabel, averaged) in zip(axes, panels):
        for value, color, offset, step in _groups(runs, x, series):
            subset = runs if series is None else runs[runs[series] == value]
            chosen = best if series is None else best[best[series] == value]
            prefix = "" if series is None else f"{_name(series)} {_format(series, value)}: "
            if averaged:
                every = subset.groupby(x)[column].agg(["mean", "std"]).reset_index()
                axis.errorbar(_x_values(every, x) + offset, every["mean"] * factor,
                              yerr=every["std"].fillna(0.0) * factor, color=color, marker="o", markersize=8,
                              linewidth=2, capsize=4, zorder=3, label=f"{prefix}best protocol (mean ± std of runs)")
            else:
                axis.scatter(_x_values(subset, x) + offset, subset[column] * factor, s=40,
                             facecolors="none", edgecolors=color, linewidths=1.2, zorder=2)
                axis.errorbar(_x_values(chosen, x) + offset, chosen[column] * factor,
                              yerr=chosen[sem].fillna(0.0) * factor, color=color, marker="o", markersize=8,
                              linewidth=2, capsize=4, zorder=3, label=f"{prefix}best protocol (best run)")
            # Linear rise: every run of the setting (runs drift apart in time), nudged right.
            linear_runs = subset.groupby(x)[linear].agg(["mean", "std"]).reset_index()
            axis.errorbar(_x_values(linear_runs, x) + offset + step, linear_runs["mean"] * factor,
                          yerr=linear_runs["std"].fillna(0.0) * factor, color=color, marker="s", markersize=7,
                          markerfacecolor="white", linewidth=1.2, linestyle="--", capsize=3, zorder=3,
                          label=f"{prefix}linear rise (mean ± std of runs)")
            if not averaged and numeric:
                for name, x_fit, y_fit in (("best protocol", _x_values(chosen, x), chosen[column] * factor),
                                           ("linear rise", _x_values(linear_runs, x), linear_runs["mean"] * factor)):
                    fit = _power_law(x_fit, y_fit)
                    grid = np.geomspace(x_fit.min(), x_fit.max(), 50)
                    axis.plot(grid, fit["A"] * grid ** fit["alpha"], color=color, linestyle=":", linewidth=1.5,
                              zorder=4, label=f"{prefix}{name} fit: ∝ {SYMBOLS.get(x, 'x')}"
                                              f"^({fit['alpha']:.3f} ± {fit['alpha_err']:.3f})")
                    fits.append({**({series: value} if series else {}), "line": name, **fit,
                                 "A_units": f"{unit} at {LABELS[x]} = 1"})
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.3)
        if not averaged:
            axis.scatter([], [], s=40, facecolors="none", edgecolors="0.4", label="Each run (best protocol)")
        axis.legend(loc="best", fontsize=9)
    axes[0].set_yscale("log")
    if numeric:
        axes[1].set_xscale("log")
    for ticks in (axes[0].yaxis, axes[1].xaxis):
        ticks.set_major_formatter(FormatStrFormatter("%.3g"))
        ticks.set_minor_formatter(NullFormatter())
    axes[0].yaxis.set_major_locator(LogLocator(subs=(1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)))
    axes[1].set_xticks(sorted(_x_values(runs, x).unique()))
    axes[1].set_xlabel(LABELS[x])
    confirmed = (runs["result"] == "confirmed").all()
    axes[0].set_title("Confirmed best protocol per run (mean ± s.e.m. of repeats)" if confirmed
                      else "Best protocol per run")
    figure.tight_layout()
    if fits:
        table = pd.DataFrame(fits)
        table.to_csv(output_path.with_name("sweep_power_law_fit.csv"), index=False)
        print(table.to_string(index=False))
    return _save(figure, output_path)


def plot_best_shapes(best, x, series, output_path: Path, normalized: bool = False) -> Path:
    """P rise voltage, I_P and integral(I_P dt)/area of each setting's best
    protocol vs time in the rise (us), or vs t/tau if normalized."""
    x_values = sorted(best[x].unique())
    if len(x_values) <= len(X_RAMP):
        colors = {v: X_RAMP[round(i * (len(X_RAMP) - 1) / max(len(x_values) - 1, 1))] for i, v in enumerate(x_values)}
    else:
        colors = dict(zip(x_values, plt.cm.viridis(np.linspace(0.0, 0.9, len(x_values)))))
    groups = sorted(best[series].unique()) if series else [None]
    figure, axes = plt.subplots(3, len(groups), figsize=(6.5 * len(groups), 11), sharex=True, sharey="row",
                                squeeze=False)
    for column, value in enumerate(groups):
        subset = best if series is None else best[best[series] == value]
        for _, run in subset.iterrows():
            for files, style in ((run["linear_rise_files"], {"linestyle": "--", "linewidth": 1.0, "alpha": 0.7}),
                                 (run["rise_files"], {"linewidth": 1.8})):
                if not files:
                    continue
                t, voltage, current, charge = _mean_rise(files, run["electrode_area_m2"])
                t_plot = t / run["rise_time_s"] if normalized else t * 1e6
                for axis, values in zip(axes[:, column], (voltage, current * 1e6, charge)):
                    axis.plot(t_plot, values, color=colors[run[x]], **style)
        axes[0, column].set_title("Best protocol per setting" if series is None
                                  else f"{_name(series)} {_format(series, value)}")
        axes[-1, column].set_xlabel("Normalized time t/τ" if normalized else "Time in rise (us)")
        for axis in axes[:, column]:
            axis.grid(True, alpha=0.3)
    axes[0, 0].set_ylabel("Measured P rise voltage (V)")
    axes[1, 0].set_ylabel("P current I_P (uA, nothing subtracted)")
    axes[2, 0].set_ylabel("∫I_P dt / area (C/m²)")
    handles = [Line2D([], [], color=colors[v], linewidth=2, label=f"{_name(x)}: {_format(x, v)}") for v in x_values]
    handles.append(Line2D([], [], color="0.4", linestyle="--", linewidth=1.0, label="Linear rise"))
    axes[0, -1].legend(handles=handles, loc="best", fontsize=9)
    figure.tight_layout()
    return _save(figure, output_path)


def summarize_sweep(sweep_folder: Path, x: str | None = None, series: str | None = None) -> pd.DataFrame:
    """Write the tables and plots in the module docstring; return the best-per-setting table.
    x and series default to the swept settings."""
    sweep_folder = Path(sweep_folder)
    runs = load_runs(sweep_folder)
    varying = [s for s in SETTINGS if runs[s].nunique() > 1]
    settings = varying or ["rise_basis"]
    if x is None:
        numeric = [s for s in varying if s != "rise_basis"]
        x = numeric[0] if numeric else "rise_points"
    if series is None:
        others = [s for s in varying if s != x]
        if len(others) > 1:
            raise ValueError(f"More than two settings vary ({varying}); pass x and series")
        series = others[0] if others else None
    best = best_per_setting(runs, settings)
    runs.sort_values(settings).to_csv(sweep_folder / "sweep_all_runs.csv", index=False)
    best.to_csv(sweep_folder / "sweep_best_per_setting.csv", index=False)
    print(best[[*settings, "work_reduction_pct", "work_reduction_sem_pct", "work_j", "linear_work_j",
                "charge_NORM", "meets_target", "result", "run_folder"]].to_string(index=False))
    print(f"\nTables: {sweep_folder / 'sweep_all_runs.csv'}\n        {sweep_folder / 'sweep_best_per_setting.csv'}")
    print(f"Plot:   {plot_reduction(runs, best, x, series, sweep_folder / 'sweep_work_reduction.png')}")
    print(f"Plot:   {plot_absolute(runs, best, x, series, sweep_folder / 'sweep_work_charge_absolute.png')}")
    print(f"Plot:   {plot_best_shapes(best, x, series, sweep_folder / 'sweep_best_shapes_overlay.png')}")
    print(f"Plot:   {plot_best_shapes(best, x, series, sweep_folder / 'sweep_best_shapes_normalized.png', True)}")
    return best
