"""Exploration of the protocol landscape away from the BO optimum, and a blind
test of the landscape fitted to the BO data ("pu" scheme). No optimizer: every
shape is chosen, and its Work and U charge predicted, before anything is measured.
The predictions come from two landscapes fitted to the same BO data, differing only
in how a shape is described: by its voltages at n times ("nodes", <sweep>/landscape)
or by its Bernstein coefficients ("coefficients", <sweep>/landscape_coefficients).
Both must have been fitted (plots/landscape.py, --coordinates).

    python run_exploration.py <BO sweep folder> --rise-times 7.6e-7 1e-5 [--check]
    python run_exploration.py --compare <exploration folder>

--check: make the design and the predictions, validate every waveform, print
the plan and exit (no instruments, nothing written).
--compare: predictions against measurements, from saved files (no instruments).

Each rise time uses the settings of that sweep's own first run (run_config_*.json).
Shapes per rise time (Bernstein coefficients, all inside the BO's voltage bounds):
  global  GLOBAL shapes from a 9-D Sobol sequence: 8 dimensions give the shape, one
          the average voltage, spread over the whole range and denser toward high
          voltage like the BO's initial design. (Coefficients alone would give
          nearly every shape a mid-range average, which barely switches.)
  near    best + f (q - best), q from another Sobol sequence, f in NEAR_FRACTIONS:
          increasing distance from the best shape, never outside the bounds.
  line    straight lines: linear rise -> best shape, and between the best shapes
          of the sweep's repeats, plus those best shapes themselves.
The order is shuffled, so slow drift does not look like a feature of the
landscape. A linear reference comes first, after every REFERENCE_INTERVAL shapes,
and last; rows are normalized to them as in the BO phase (optimizer.py).

Output: <data root>/<date>/exploration_..._<time>/, one run folder per rise time
with the usual files (bo_history: phase "exploration") plus plan_<timestamp>.csv
(group, distance and prediction per evaluation, written before the first
measurement) and scope_peaks_<timestamp>.csv (current peak in divisions).
"""

import argparse
import dataclasses
import datetime as dt
import itertools
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

from resume_run import load_run
from total_work_bo import experiment
from total_work_bo.config import DATA_ROOT, ExperimentConfig
from total_work_bo.control_panel import ControlPanel
from total_work_bo.optimizer import BayesianRiseOptimizer
from total_work_bo.scope_range import CLIP_DIVISIONS, current_peak_divisions
from total_work_bo.storage import append_run_log, save_run_config
from total_work_bo.waveform import build_pund_waveform, linear_controls, rise_voltage

GLOBAL = 100
NEAR_FRACTIONS, NEAR_PER_FRACTION = (0.05, 0.1, 0.2, 0.3, 0.45, 0.6), 10
LINE_FROM_LINEAR, LINE_BETWEEN = 16, 7  # interior points per line
REFERENCE_INTERVAL = 5
SEED = 20261224
W_SHIFT = 0.1  # the landscape's GPs: log(W/W_lin + W_SHIFT) and log(U ratio), see plots/landscape.py
GROUPS = ("global", "near", "line")
LANDSCAPES = {"nodes": "landscape", "coefficients": "landscape_coefficients"}  # coordinates -> folder in the sweep
LANDSCAPE_NAMES = {"nodes": "voltage points", "coefficients": "Bernstein coefficients"}
U_LIMIT = 1.02


class ExplorationRecorder(BayesianRiseOptimizer):
    """The BO run's bookkeeping (rolling linear reference, normalized columns) without an optimizer."""

    def record(self, protocol, values: dict, phase: str) -> dict:
        count = int((self.data["phase"] == phase).sum()) + 1 if len(self.data) else 1
        self._append(np.asarray(protocol, dtype=float), values, phase, count)
        return self.data.iloc[-1].to_dict()


# --- before measuring ----------------------------------------------------------

def sweep_runs(sweep: Path, rise_time_s: float) -> pd.DataFrame:
    """The sweep's runs at this rise time, best first (those that met the U limit before the others)."""
    runs = pd.read_csv(sweep / "sweep_all_runs.csv")
    runs = runs[np.isclose(runs["rise_time_s"], rise_time_s, rtol=1e-6)]
    if runs.empty:
        raise SystemExit(f"{sweep.name} has no run at {rise_time_s:g} s")
    runs = runs.assign(W=runs["work_j"] / runs["linear_work_j"], meets=runs["meets_target"].astype(bool))
    return runs.sort_values(["meets", "W"], ascending=[False, True]).reset_index(drop=True)


def shape_with_mean(unit: np.ndarray, target: float, low: float, high: float) -> np.ndarray:
    """Coefficients from a point of the unit cube, average moved to target;
    deviations are shrunk, never clipped (BayesianRiseOptimizer._shape_with_mean)."""
    deviation = low + (high - low) * unit
    deviation = deviation - deviation.mean()
    room = min(1.0, (high - target) / deviation.max(), (target - low) / -deviation.min())
    return np.clip(target + deviation * room, low, high)


def design(cfg: ExperimentConfig, runs: pd.DataFrame) -> pd.DataFrame:
    """Every shape to measure, in shuffled order: V0..Vn, group, line, position."""
    n = cfg.bo.rise_points
    names = [f"V{i}" for i in range(n)]
    low, high = cfg.waveform.minimum_voltage_v, cfg.waveform.maximum_voltage_v
    linear = linear_controls(cfg.waveform, n)
    bests = runs[names].to_numpy(dtype=float)
    tags = [tag.rsplit("_", 1)[-1] for tag in runs["sweep_tag"]]
    rows = []

    def add(shape, group, line="", position=np.nan):
        rows.append({"group": group, "line": line, "position": position, **dict(zip(names, shape))})

    for point in qmc.Sobol(n + 1, seed=SEED).random_base2(int(np.ceil(np.log2(GLOBAL))))[:GLOBAL]:
        add(shape_with_mean(point[:n], low + (high - low) * np.sqrt(point[n]), low, high), "global")
    count = len(NEAR_FRACTIONS) * NEAR_PER_FRACTION
    ends = low + (high - low) * qmc.Sobol(n, seed=SEED + 1).random_base2(int(np.ceil(np.log2(count))))[:count]
    for index, end in enumerate(ends):
        fraction = NEAR_FRACTIONS[index % len(NEAR_FRACTIONS)]
        add(bests[0] + fraction * (end - bests[0]), "near", position=fraction)
    for t in np.arange(1, LINE_FROM_LINEAR + 1) / (LINE_FROM_LINEAR + 1):
        add(linear + t * (bests[0] - linear), "line", f"linear -> {tags[0]}", t)
    for a, b in itertools.combinations(range(len(bests)), 2):
        for t in np.arange(1, LINE_BETWEEN + 1) / (LINE_BETWEEN + 1):
            add(bests[a] + t * (bests[b] - bests[a]), "line", f"{tags[a]} -> {tags[b]}", t)
    for tag, best in zip(tags, bests):
        add(best, "line", f"best shape {tag}", 0.0)
    return pd.DataFrame(rows).sample(frac=1.0, random_state=SEED).reset_index(drop=True)


def predictions(sweep: Path, cfg: ExperimentConfig, shapes: np.ndarray) -> pd.DataFrame:
    """Each saved landscape's W/W_lin and U ratio at the shapes, with the sd of
    the fitted log quantities (repeat scatter included)."""
    tau_us = round(cfg.waveform.rise_time_s * 1e6, 2)
    columns, trained_on = {}, set()
    for name, folder in LANDSCAPES.items():
        # Written by plots/landscape.py for this sweep: (basis, points, tau, rows) -> (Work GP, U GP).
        fits = pickle.loads((sweep / folder / "gp_fits.pkl").read_bytes())
        keys = [key for key in fits if key[:3] == (cfg.waveform.rise_basis, cfg.bo.rise_points, tau_us)]
        if len(keys) != 1:
            raise SystemExit(f"{len(keys)} fits for {tau_us:g} us in {folder} of {sweep.name}")
        trained_on.add(keys[0])
        x = shapes if name == "coefficients" else np.array(
            [rise_voltage(c, np.linspace(0.0, 1.0, c.size), cfg.waveform.rise_basis) for c in shapes])
        (log_w, sd_w), (log_u, sd_u) = (gp.predict(x, return_std=True) for gp in fits[keys[0]])
        columns.update({f"W_pred_{name}": np.exp(log_w) - W_SHIFT, f"W_sd_log_{name}": sd_w,
                        f"U_pred_{name}": np.exp(log_u), f"U_sd_log_{name}": sd_u})
    if len(trained_on) != 1:
        raise SystemExit(f"The landscapes were not fitted to the same data: {trained_on}")
    return pd.DataFrame(columns)


def make_plan(sweep: Path, cfg: ExperimentConfig) -> pd.DataFrame:
    """One row per evaluation, linear references included; every waveform is built (and so checked) once."""
    runs = sweep_runs(sweep, cfg.waveform.rise_time_s)
    shapes = design(cfg, runs)
    names = [f"V{i}" for i in range(cfg.bo.rise_points)]
    basis, s = cfg.waveform.rise_basis, np.linspace(0.0, 1.0, 201)
    best = rise_voltage(runs.loc[0, names].to_numpy(dtype=float), s, basis)
    # rms voltage difference from the best shape over the rise
    shapes["distance_v"] = [np.sqrt(np.mean((rise_voltage(c, s, basis) - best) ** 2))
                            for c in shapes[names].to_numpy(dtype=float)]
    shapes = pd.concat([shapes, predictions(sweep, cfg, shapes[names].to_numpy(dtype=float))], axis=1)
    reference = pd.DataFrame([{"group": "reference", "line": "",
                               **dict(zip(names, linear_controls(cfg.waveform, len(names))))}])
    parts = [reference]
    for start in range(0, len(shapes), REFERENCE_INTERVAL):
        parts += [shapes.iloc[start:start + REFERENCE_INTERVAL], reference]
    plan = pd.concat(parts, ignore_index=True)
    for controls in plan[names].to_numpy(dtype=float):
        build_pund_waveform(controls, cfg.waveform)
    plan.insert(0, "evaluation", np.arange(len(plan)))
    return plan


def configs(sweep: Path, rise_times_s: list[float], folder: Path):
    """One config per rise time: the sweep's own settings with this exploration's folder."""
    for tau in rise_times_s:
        source = sweep / sweep_runs(sweep, tau).sort_values("sweep_tag").iloc[0]["run_folder"]
        cfg = load_run(source)
        yield dataclasses.replace(
            cfg, data_mother_path=folder, run_timestamp=dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
            sweep_tag=f"explore_rise_time_s{tau:.4g}",
            instruments=dataclasses.replace(cfg.instruments, current_zero_offset_a=None, voltage_zero_offset_v=None),
            bo=dataclasses.replace(cfg.bo, initial_random_measurements=0, bo_steps=0, confirm_top=0,
                                   reference_interval=REFERENCE_INTERVAL, random_seed=SEED))


# --- measuring -------------------------------------------------------------------

def run_one(cfg: ExperimentConfig, plan: pd.DataFrame, first: bool) -> bool:
    """Measure the plan; returns True if "Stop safely" was clicked."""
    cfg = experiment._with_measured_zero_offsets(cfg)
    save_run_config(cfg)
    plan.to_csv(cfg.output_directory / f"plan_{cfg.run_timestamp}.csv", index=False)
    append_run_log(cfg, sweep_label=cfg.sweep_tag)
    recorder = ExplorationRecorder(cfg.waveform, cfg.bo)
    protocols = plan[recorder.input_names].to_numpy(dtype=float)
    panel = ControlPanel(cfg)
    panel.show_next(protocols[0], "Exploration: linear warm-up")
    experiment._warm_up(cfg, panel, linear_controls(cfg.waveform, cfg.bo.rise_points),
                        cfg.warmup_repeats + (cfg.initial_warmup_repeats if first else 0))
    peaks, peaks_file = [], cfg.output_directory / f"scope_peaks_{cfg.run_timestamp}.csv"
    for evaluation, (protocol, group) in enumerate(zip(protocols, plan["group"])):
        if panel.stop_requested:
            print(f"Stop requested -- {evaluation} of {len(plan)} measurements saved.")
            break
        linear = group == "reference"
        measurement, reference, values = experiment._measure(cfg, panel, protocol, linear)
        result = recorder.record(protocol, values, "linear reference" if linear else "exploration")
        experiment._save(cfg, recorder, measurement, reference, evaluation, result)
        peak = current_peak_divisions(cfg, measurement.current_a)
        peaks.append({"evaluation": evaluation, "current_peak_divisions": peak, "clipped": peak >= CLIP_DIVISIONS})
        pd.DataFrame(peaks).to_csv(peaks_file, index=False)
        print(f"Exploration {evaluation + 1}/{len(plan)} ({group}): Work_NORM={result['Work_NORM']:.4f}, "
              f"U_charge_NORM={result['U_charge_NORM']:.4f}, current peak {peak:.2f} div"
              + (" CLIPPED" if peak >= CLIP_DIVISIONS else ""))
        panel.update(measurement, result, protocols[min(evaluation + 1, len(plan) - 1)], evaluation)
    panel.finish(block=False)
    return panel.stop_requested


# --- afterwards --------------------------------------------------------------------

def load_results(folder: Path) -> pd.DataFrame:
    """Every explored shape of every rise time: plan, prediction and measurement."""
    parts = []
    for run in sorted(p for p in folder.iterdir() if p.is_dir()):
        histories = list(run.glob("bo_history_*.csv"))
        if not histories:
            continue
        history = pd.read_csv(histories[0])[["evaluation", "phase", "Work_NORM", "U_charge_NORM"]]
        plan = pd.read_csv(next(run.glob("plan_*.csv")))
        peaks = pd.read_csv(next(run.glob("scope_peaks_*.csv")))
        table = plan.merge(history, on="evaluation").merge(peaks, on="evaluation")
        table.insert(0, "rise_time_s", load_run(run).waveform.rise_time_s)
        parts.append(table[table["phase"] == "exploration"])
    if not parts:
        raise SystemExit(f"No measured exploration in {folder}")
    return pd.concat(parts, ignore_index=True)


def add_errors(data: pd.DataFrame) -> pd.DataFrame:
    """Per landscape and quantity: error (measured - predicted) and the same for
    the fitted logs (log(W/W_lin + 0.1), log U), which weigh low and high work alike."""
    data = data.copy()
    for name in LANDSCAPES:
        w, u = data["Work_NORM"], data["U_charge_NORM"]
        data[f"W_error_{name}"] = w - data[f"W_pred_{name}"]
        data[f"U_error_{name}"] = u - data[f"U_pred_{name}"]
        # floor: a slightly negative W (zero-offset error) must not reach log(0)
        data[f"W_log_error_{name}"] = (np.log(np.maximum(w + W_SHIFT, 1e-3))
                                       - np.log(data[f"W_pred_{name}"] + W_SHIFT))
        data[f"U_log_error_{name}"] = np.log(u) - np.log(data[f"U_pred_{name}"])
    return data


def error_table(good: pd.DataFrame) -> pd.DataFrame:
    """blind_test.csv: one row per rise time, group and landscape."""
    rows = []
    for tau, group, g in groups_of(good):
        for name in LANDSCAPES:
            row = {"rise_time_us": tau * 1e6, "group": group, "landscape": name, "n": len(g)}
            for q in "WU":
                error, log_error = g[f"{q}_error_{name}"], g[f"{q}_log_error_{name}"]
                row |= {f"{q}_median_abs_error": error.abs().median(), f"{q}_rms_error": np.sqrt((error ** 2).mean()),
                        f"{q}_rms_log_error": np.sqrt((log_error ** 2).mean()),
                        f"{q}_within_95pct": (log_error.abs() < 1.96 * g[f"{q}_sd_log_{name}"]).mean()}
            row["limit_called_right"] = ((g[f"U_pred_{name}"] <= U_LIMIT) == (g["U_charge_NORM"] <= U_LIMIT)).mean()
            rows.append(row)
    return pd.DataFrame(rows)


def groups_of(good: pd.DataFrame):
    for tau, at_tau in good.groupby("rise_time_s"):
        for group in (*GROUPS, "all"):
            g = at_tau if group == "all" else at_tau[at_tau["group"] == group]
            if len(g):
                yield tau, group, g


def paired_table(good: pd.DataFrame) -> pd.DataFrame:
    """landscape_comparison.csv: the two landscapes on the same shapes. Difference
    of the mean |log error|, coefficients - nodes (> 0: voltage points are more
    accurate), with a 95 % bootstrap interval over the shapes."""
    rng, rows = np.random.default_rng(0), []
    for tau, group, g in groups_of(good):
        for q in "WU":
            nodes, coefficients = (g[f"{q}_log_error_{name}"].abs().to_numpy() for name in ("nodes", "coefficients"))
            difference = coefficients - nodes
            means = difference[rng.integers(0, len(g), (4000, len(g)))].mean(axis=1)
            low, high = np.percentile(means, [2.5, 97.5])
            rows.append({"rise_time_us": tau * 1e6, "group": group, "quantity": q, "n": len(g),
                         "nodes_mean_abs_log_error": nodes.mean(),
                         "coefficients_mean_abs_log_error": coefficients.mean(),
                         "difference": difference.mean(), "ci_low": low, "ci_high": high,
                         "nodes_closer_fraction": (difference > 0).mean(),
                         "more_accurate": "nodes" if low > 0 else "coefficients" if high < 0 else "no clear difference"})
    return pd.DataFrame(rows)


def compare(folder: Path) -> None:
    """exploration_results.csv, blind_test.csv, landscape_comparison.csv and the figure blind_test."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from total_work_bo.plots.style import BLUE, INK2, ORANGE, STYLE, WIDTH_IN, letter, save

    data = add_errors(load_results(folder))
    data.to_csv(folder / "exploration_results.csv", index=False)
    good = data[~data["clipped"].astype(bool)]
    print(f"Clipped measurements left out: {len(data) - len(good)} of {len(data)}")
    table, paired = error_table(good), paired_table(good)
    table.to_csv(folder / "blind_test.csv", index=False)
    paired.to_csv(folder / "landscape_comparison.csv", index=False)
    print(table.round(3).to_string(index=False))
    print(paired.round(4).to_string(index=False))

    marks = {"global": ("o", BLUE), "near": ("s", ORANGE), "line": ("^", "#2f9e6e")}
    taus = sorted(good["rise_time_s"].unique())
    columns = [(q, name) for q in "WU" for name in LANDSCAPES]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(taus), 4, figsize=(WIDTH_IN, 2.0 * len(taus)), squeeze=False)
        for i, tau in enumerate(taus):
            g = good[good["rise_time_s"] == tau]
            for j, (q, name) in enumerate(columns):
                ax, measured = axes[i, j], "Work_NORM" if q == "W" else "U_charge_NORM"
                label = r"$W/W_{\mathrm{lin}}$" if q == "W" else "U charge / linear"
                # same limits for both landscapes, so the scatter can be compared by eye
                values = g[[measured, *(f"{q}_pred_{n}" for n in LANDSCAPES)]].to_numpy()
                if q == "W":  # spans > 1 decade: log axes of W/W_lin + 0.1, the fitted quantity
                    values, shift, label = values + W_SHIFT, W_SHIFT, label + " + 0.1"
                    ends = (max(values.min(), 1e-3) / 1.15, values.max() * 1.15)
                    ax.set(xscale="log", yscale="log")
                else:
                    pad, shift = 0.05 * (values.max() - values.min()), 0.0
                    ends = (values.min() - pad, values.max() + pad)
                    ax.axhline(U_LIMIT, color=INK2, lw=0.5, ls=(0, (3, 2)), zorder=1)
                    ax.axvline(U_LIMIT, color=INK2, lw=0.5, ls=(0, (3, 2)), zorder=1)
                ax.plot(ends, ends, color=INK2, lw=0.6, zorder=1)
                for group, (marker, color) in marks.items():
                    part = g[g["group"] == group]
                    ax.plot(part[f"{q}_pred_{name}"] + shift, part[measured] + shift, marker, color=color,
                            ms=3, mew=0.4, mec="white", label=group, zorder=2)
                ax.set(xlim=ends, ylim=ends, xlabel=f"Predicted {label}", ylabel=f"Measured {label}")
                ax.set_title(rf"{tau * 1e6:g} µs, {LANDSCAPE_NAMES[name]}", fontsize=6.5)
                letter(ax, "abcdefghijklmnopqrstuvwxyz"[4 * i + j], -0.22)
        axes[0, 0].legend(frameon=False, loc="upper left", handletextpad=0.2)
        fig.tight_layout()
        save(fig, "blind_test", folder)
        plt.close(fig)


def describe(cfg: ExperimentConfig, plan: pd.DataFrame) -> None:
    shapes = plan[plan["group"] != "reference"]
    print(f"\n{cfg.sweep_tag}: gap1 {cfg.waveform.gap1_s * 1e9:g} ns, {len(shapes)} shapes "
          f"+ {len(plan) - len(shapes)} linear references")
    names = [f"V{i}" for i in range(cfg.bo.rise_points)]
    peak = max(np.abs(build_pund_waveform(c, cfg.waveform)[0].voltage_v).max() for c in plan[names].to_numpy(float))
    print(f"Largest |V| of any waveform: {peak:.3f} V")
    print(shapes.groupby("group").agg(
        n=("group", "size"), distance_min=("distance_v", "min"), distance_max=("distance_v", "max"),
        **{f"{column}_{stat}": (column, stat) for name in LANDSCAPES
           for column, stat in ((f"W_pred_{name}", "median"), (f"W_sd_log_{name}", "median"))}).round(3).to_string())
    for name in LANDSCAPES:
        print(f"Predicted within the U limit ({LANDSCAPE_NAMES[name]}): {(shapes[f'U_pred_{name}'] <= U_LIMIT).sum()}")


def main(sweep: Path, rise_times_s: list[float], check: bool = False) -> bool:
    """Returns True when every rise time was measured completely."""
    if check:
        for cfg in configs(sweep, rise_times_s, Path("unused")):
            describe(cfg, make_plan(sweep, cfg))
        return True
    # Every design before the first pulse, so a problem shows before anything is measured.
    plans = [make_plan(sweep, cfg) for cfg in configs(sweep, rise_times_s, Path("unused"))]
    now = dt.datetime.now()
    folder = DATA_ROOT / f"{now:%Y%m%d}" / f"exploration_gap1_20ns_bernstein8_{now:%H%M}"
    folder.mkdir(parents=True)
    print(f"Exploration folder: {folder}")
    for index, (cfg, plan) in enumerate(zip(configs(sweep, rise_times_s, folder), plans)):
        describe(cfg, plan)
        if run_one(cfg, plan, first=index == 0):
            return False
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Explore the landscape away from the BO optimum.")
    parser.add_argument("folder", type=Path, help="BO sweep folder (with --compare: exploration folder)")
    parser.add_argument("--rise-times", type=float, nargs="+", default=[7.6e-7, 1e-5], help="seconds")
    parser.add_argument("--check", action="store_true", help="plan and validate only, no instruments")
    parser.add_argument("--compare", action="store_true", help="compare a finished exploration, no instruments")
    args = parser.parse_args()
    if args.compare:
        compare(args.folder)
    else:
        raise SystemExit(0 if main(args.folder, args.rise_times, args.check) else 3)
