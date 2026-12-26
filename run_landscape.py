"""Measure the whole Work / U-charge landscape over rise shapes with as few
measurements as possible: high and low work alike, no optimum searched for and
no U-charge limit ("pu" scheme). What is measured next: total_work_bo/landscape_sampling.py.

    python run_landscape.py <BO sweep folder> --rise-times 4e-7 1e-5 [--shapes 400] [--check]
    python run_landscape.py --plot <landscape folder>

Every setting except the choice of shapes is that sweep's own (run_config_*.json
of its first run at each rise time). BO data is not used: the landscape stands on its own.
--check: print the plan and exit (no instruments). --plot: remake tables and
figures from saved files (no instruments).

Protecting the sample
  - Coefficients stay within [--low, --high], by default the sweep's BO range,
    and never beyond it. The rise cannot leave the range of its coefficients.
    Every waveform is also checked, sample by sample, before it is sent.
  - The run stops by itself, output off, if the measured voltage passes the
    range by VOLTAGE_MARGIN_V, or if the linear rise's Work, P charge or U charge
    moves by more than MAX_DRIFT from its value after the warm-up (mean of
    DRIFT_WINDOW references, so one noisy reading does not stop it).
  - The output is off between measurements, as in every run.

Per rise time: warm-up, INITIAL space-filling shapes, then batches (LEARN shapes
chosen to teach the model most, TEST random ones predicted beforehand, HIGHEST
looking for the highest work), refitting after each. A linear reference comes
first, after every REFERENCE_INTERVAL shapes, and last.

Output: <data root>/<date>/full_landscape_..._<time>/, one run folder per rise time with
the usual files (bo_history: phase "exploration") plus shapes_<timestamp>.csv (purpose
and prediction of every shape, written before it is measured). In the main folder:
  landscape_data.csv      every shape: purpose, prediction, measured W/W_lin and U ratio
  landscape_accuracy.csv  error on the test shapes against the number of shapes measured
  landscape_overview      W against U of every shape, accuracy, highest/lowest-work shapes
  landscape_map           the whole landscape in two numbers per shape, the average voltage in the
                          first and second half of the rise: typical work and U ratio of all allowed
                          shapes with those averages, and how much the rest of the shape still matters
"""

import argparse
import dataclasses
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from resume_run import load_run
from run_exploration import ExplorationRecorder, sweep_runs
from total_work_bo import experiment
from total_work_bo.config import DATA_ROOT, ExperimentConfig
from total_work_bo.control_panel import ControlPanel
from total_work_bo.landscape_sampling import W_FLOOR, W_SHIFT, LandscapeSampler, draw_shapes
from total_work_bo.scope_range import CLIP_DIVISIONS, current_peak_divisions
from total_work_bo.storage import append_run_log, save_run_config
from total_work_bo.waveform import build_pund_waveform, linear_controls, rise_voltage

INITIAL = 60
LEARN, TEST, HIGHEST = 14, 4, 2  # per batch
REFERENCE_INTERVAL = 10
VOLTAGE_MARGIN_V = 0.1
MAX_DRIFT, DRIFT_WINDOW = 0.10, 3
SEED = 20261225


class SampleProtection(Exception):
    """A limit protecting the sample was reached; the generator is already off."""


def configs(sweep: Path, rise_times_s: list[float], folder: Path, low: float | None, high: float | None):
    for tau in rise_times_s:
        cfg = load_run(sweep / sweep_runs(sweep, tau).sort_values("sweep_tag").iloc[0]["run_folder"])
        wave = cfg.waveform
        new_low = wave.minimum_voltage_v if low is None else low
        new_high = wave.maximum_voltage_v if high is None else high
        if new_low < wave.minimum_voltage_v or new_high > wave.maximum_voltage_v or new_low >= new_high:
            raise SystemExit(f"The voltage range must lie within the sweep's "
                             f"{wave.minimum_voltage_v:g} to {wave.maximum_voltage_v:g} V")
        if wave.rise_basis != "bernstein" or wave.scheme != "pu":
            raise SystemExit('run_landscape.py needs a "pu" sweep with the Bernstein basis')
        yield dataclasses.replace(
            cfg, data_mother_path=folder, run_timestamp=dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
            sweep_tag=f"landscape_rise_time_s{tau:.4g}",
            waveform=dataclasses.replace(wave, minimum_voltage_v=new_low, maximum_voltage_v=new_high),
            instruments=dataclasses.replace(cfg.instruments, current_zero_offset_a=None, voltage_zero_offset_v=None),
            bo=dataclasses.replace(cfg.bo, initial_random_measurements=0, bo_steps=0, confirm_top=0,
                                   reference_interval=REFERENCE_INTERVAL, random_seed=SEED))


def allowed_range(cfg: ExperimentConfig) -> tuple[float, float]:
    """Voltages any part of the period may reach: the shapes' range, and the fixed reset and U pulses."""
    wave = cfg.waveform
    return min(wave.minimum_voltage_v, -wave.amplitude_v), max(wave.maximum_voltage_v, wave.amplitude_v)


def check_waveform(shape: np.ndarray, cfg: ExperimentConfig) -> None:
    low, high = allowed_range(cfg)
    voltage = build_pund_waveform(shape, cfg.waveform)[0].voltage_v
    if voltage.min() < low - 1e-9 or voltage.max() > high + 1e-9:
        raise SampleProtection(f"Waveform reaches {voltage.min():.3f} / {voltage.max():.3f} V, allowed {low:g} / {high:g} V")


class Measuring:
    """One rise time's measurements: files, references, protection limits."""

    def __init__(self, cfg: ExperimentConfig, panel: ControlPanel):
        self.cfg, self.panel = cfg, panel
        self.recorder = ExplorationRecorder(cfg.waveform, cfg.bo)
        self.linear = linear_controls(cfg.waveform, cfg.bo.rise_points)
        self.log: list[dict] = []
        self.shapes_file = cfg.output_directory / f"shapes_{cfg.run_timestamp}.csv"

    def measure(self, shape: np.ndarray, phase: str) -> dict:
        check_waveform(shape, self.cfg)
        evaluation = len(self.recorder.data)
        measurement, reference, values = experiment._measure(self.cfg, self.panel, shape, phase == "linear reference")
        result = self.recorder.record(shape, values, phase)
        experiment._save(self.cfg, self.recorder, measurement, reference, evaluation, result)
        low, high = allowed_range(self.cfg)
        seen = measurement.voltage_measured_v
        if seen.min() < low - VOLTAGE_MARGIN_V or seen.max() > high + VOLTAGE_MARGIN_V:
            raise SampleProtection(f"Measured voltage {seen.min():.3f} / {seen.max():.3f} V is outside "
                                   f"{low:g} / {high:g} V by more than {VOLTAGE_MARGIN_V:g} V")
        self.panel.update(measurement, result, shape, evaluation)
        peak = current_peak_divisions(self.cfg, measurement.current_a)
        return {**result, "evaluation": evaluation, "current_peak_divisions": peak, "clipped": peak >= CLIP_DIVISIONS}

    def reference(self) -> None:
        self.measure(self.linear, "linear reference")
        data = self.recorder.data
        linear = data[data["phase"] == "linear reference"]
        if len(linear) < 2 * DRIFT_WINDOW:
            return
        for name in ("Work", "P_rise_charge", "U_charge"):
            start, now = linear[name].head(DRIFT_WINDOW).mean(), linear[name].tail(DRIFT_WINDOW).mean()
            if abs(now / start - 1.0) > MAX_DRIFT:
                raise SampleProtection(f"The linear rise's {name} moved {100 * (now / start - 1.0):+.1f} % since the "
                                       f"warm-up (limit {100 * MAX_DRIFT:g} %)")

    def batch(self, shapes: np.ndarray, purposes: list[str], predictions: dict | None) -> None:
        """Measure one batch; its rows (with predictions) are on disk before its first pulse."""
        rows = [{"shape": len(self.log) + i, "purpose": purpose,
                 **({k: v[i] for k, v in predictions.items()} if predictions else {}),
                 **{f"V{j}": value for j, value in enumerate(shape)}}
                for i, (shape, purpose) in enumerate(zip(shapes, purposes))]
        done = len(self.log)
        self.log += rows
        self.save()
        for row, shape in zip(rows, shapes):
            if self.panel.stop_requested:
                return
            result = self.measure(shape, "exploration")
            row |= {k: result[k] for k in ("evaluation", "current_peak_divisions", "clipped")}
            done += 1
            print(f"Shape {done} ({row['purpose']}): W/W_lin={result['Work_NORM']:.4f}"
                  + (f" (predicted {row['W_pred']:.4f})" if predictions else "")
                  + f", U ratio={result['U_charge_NORM']:.3f}, current peak {row['current_peak_divisions']:.2f} div"
                  + (" CLIPPED" if row["clipped"] else ""), flush=True)
            if done % REFERENCE_INTERVAL == 0 and not self.panel.stop_requested:
                self.reference()
        self.save()

    def save(self) -> None:
        pd.DataFrame(self.log).to_csv(self.shapes_file, index=False)

    def usable(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(shapes, W/W_lin, U ratio) of every unclipped shape, against the current references."""
        good = [row["evaluation"] for row in self.log if row.get("evaluation") is not None and not row["clipped"]]
        data = self.recorder.data.loc[good]
        return (data[self.recorder.input_names].to_numpy(dtype=float), data["Work_NORM"].to_numpy(dtype=float),
                data["U_charge_NORM"].to_numpy(dtype=float))


def run_one(cfg: ExperimentConfig, total: int, first: bool) -> bool:
    """Returns True if "Stop safely" was clicked."""
    cfg = experiment._with_measured_zero_offsets(cfg)
    save_run_config(cfg)
    append_run_log(cfg, sweep_label=cfg.sweep_tag)
    panel = ControlPanel(cfg)
    run = Measuring(cfg, panel)
    panel.show_next(run.linear, "Landscape: linear warm-up")
    try:
        experiment._warm_up(cfg, panel, run.linear, cfg.warmup_repeats + (cfg.initial_warmup_repeats if first else 0))
        sampler = LandscapeSampler(cfg.bo.rise_points, cfg.waveform.minimum_voltage_v,
                                   cfg.waveform.maximum_voltage_v, SEED)
        if not panel.stop_requested:
            run.reference()
            start = sampler.initial(min(INITIAL, total))
            run.batch(start, ["initial"] * len(start), None)
        while len(run.log) < total and not panel.stop_requested:
            sampler.set_data(*run.usable())
            left = total - len(run.log)
            size = LEARN + TEST + HIGHEST
            shapes, purposes = sampler.next_batch(LEARN, TEST, HIGHEST) if left >= size else sampler.next_batch(left, 0, 0)
            panel.set_status(f"Landscape: {len(run.log)}/{total} shapes")
            run.batch(shapes, purposes, sampler.predict(shapes))
        if not panel.stop_requested and len(run.log) % REFERENCE_INTERVAL:
            run.reference()
    finally:
        run.save()
        panel.finish(block=False)
    if panel.stop_requested:
        print(f"Stop requested -- {len(run.recorder.data)} measurements saved.")
    return panel.stop_requested


# --- tables and figures ---------------------------------------------------------

def load_results(folder: Path) -> tuple[pd.DataFrame, dict]:
    """(every measured shape, {rise time (s): its config})"""
    parts, cfgs = [], {}
    for run in sorted(p for p in folder.iterdir() if p.is_dir()):
        histories, shapes = list(run.glob("bo_history_*.csv")), list(run.glob("shapes_*.csv"))
        if not histories or not shapes:
            continue
        cfg = load_run(run)
        table = pd.read_csv(shapes[0])
        table = table[table["evaluation"].notna()] if "evaluation" in table else table.iloc[:0]
        history = pd.read_csv(histories[0])[["evaluation", "Work", "Work_NORM", "U_charge", "U_charge_NORM", "P_rise_charge"]]
        table = table.merge(history, on="evaluation")
        if table.empty:
            continue
        table.insert(0, "rise_time_s", cfg.waveform.rise_time_s)
        parts.append(table)
        cfgs[cfg.waveform.rise_time_s] = cfg
    if not parts:
        raise SystemExit(f"No measured landscape in {folder}")
    return pd.concat(parts, ignore_index=True), cfgs


def log_work(w):
    return np.log(np.maximum(np.asarray(w, dtype=float) + W_SHIFT, W_FLOOR))


def fit_model(cfg: ExperimentConfig, g: pd.DataFrame) -> LandscapeSampler:
    names = [f"V{i}" for i in range(cfg.bo.rise_points)]
    model = LandscapeSampler(cfg.bo.rise_points, cfg.waveform.minimum_voltage_v, cfg.waveform.maximum_voltage_v, SEED,
                             candidates=8, reference=8)
    model.set_data(g[names].to_numpy(float), g["Work_NORM"], g["U_charge_NORM"])
    return model


def accuracy(data: pd.DataFrame) -> pd.DataFrame:
    """Errors on the random test shapes, in groups of 5 batches (20 test shapes)."""
    rows = []
    for tau, g in data[data["purpose"] == "test"].groupby("rise_time_s"):
        g = g.sort_values("shape")
        for block in [g.iloc[i:i + 5 * TEST] for i in range(0, len(g), 5 * TEST)] + [g]:
            w = log_work(block["Work_NORM"]) - log_work(block["W_pred"])
            u = np.log(block["U_charge_NORM"]) - np.log(block["U_pred"])
            rows.append({"rise_time_us": tau * 1e6, "first_shape": block["shape"].min(), "last_shape": block["shape"].max(),
                         "test_shapes": len(block), "W_rms_log_error": np.sqrt((w ** 2).mean()),
                         "W_median_abs_error": (block["Work_NORM"] - block["W_pred"]).abs().median(),
                         "W_within_95pct": (np.abs(w) < 1.96 * block["W_sd_log"]).mean(),
                         "U_rms_log_error": np.sqrt((u ** 2).mean()),
                         "U_median_abs_error": (block["U_charge_NORM"] - block["U_pred"]).abs().median(),
                         "all_test_shapes": block is g})
    return pd.DataFrame(rows)


MAP_SHAPES, MAP_BINS = 60_000, 44


def half_averages(shapes: np.ndarray) -> np.ndarray:
    """Average voltage in the first and second half of each rise."""
    s = (np.arange(200) + 0.5) / 200
    basis = np.array([rise_voltage(row, s, "bernstein") for row in np.eye(shapes.shape[1])])
    return shapes @ np.stack([basis[:, :100].mean(axis=1), basis[:, 100:].mean(axis=1)], axis=1)


def whole_map(model: LandscapeSampler, cfg: ExperimentConfig) -> tuple[pd.DataFrame, np.ndarray, float]:
    """(one row per map cell, cell edges, share of the variation of log work the
    two averages hold). Every cell averages the model over MAP_SHAPES random
    allowed shapes, so nothing is a slice: the other shape details are averaged out."""
    wave = cfg.waveform
    shapes = draw_shapes(MAP_SHAPES, cfg.bo.rise_points, wave.minimum_voltage_v, wave.maximum_voltage_v, SEED + 9)
    parts = [model.predict(chunk) for chunk in np.array_split(shapes, 12)]
    prediction = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
    edges = np.linspace(wave.minimum_voltage_v, wave.maximum_voltage_v, MAP_BINS + 1)
    cell = np.clip(np.digitize(half_averages(shapes), edges) - 1, 0, MAP_BINS - 1)
    log_w = log_work(prediction["W_pred"])
    frame = pd.DataFrame({"first": cell[:, 0], "second": cell[:, 1], "log_w": log_w,
                          "log_u": np.log(prediction["U_pred"]), "model_sd": prediction["W_sd_log"]})
    groups = frame.groupby(["first", "second"])
    table = groups.agg(shapes=("log_w", "size"), log_w=("log_w", "mean"), spread=("log_w", "std"),
                       log_u=("log_u", "mean"), model_sd=("model_sd", "mean")).reset_index()
    held = 1.0 - ((log_w - groups["log_w"].transform("mean")) ** 2).sum() / ((log_w - log_w.mean()) ** 2).sum()
    middle = (edges[:-1] + edges[1:]) / 2
    return pd.DataFrame({"first_half_v": middle[table["first"]], "second_half_v": middle[table["second"]],
                         "shapes": table["shapes"], "W_typical": np.exp(table["log_w"]) - W_SHIFT,
                         "U_typical": np.exp(table["log_u"]), "W_spread_log": table["spread"],
                         "model_sd_log": table["model_sd"], "i": table["first"], "j": table["second"]}), edges, held


def plot(folder: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize
    from total_work_bo.plots.style import BLUE, INK, INK2, ORANGE, STYLE, WIDTH_IN, letter, save

    data, cfgs = load_results(folder)
    data.to_csv(folder / "landscape_data.csv", index=False)
    table = accuracy(data)
    table.to_csv(folder / "landscape_accuracy.csv", index=False)
    print(table.round(3).to_string(index=False))
    good = data[~data["clipped"].astype(bool)]
    print(f"Clipped measurements left out: {len(data) - len(good)} of {len(data)}")
    taus = sorted(cfgs)
    names = [c for c in data.columns if c[0] == "V" and c[1:].isdigit()]
    s = np.linspace(0.0, 1.0, 201)
    top_color, low_color = "#5b2a86", "#2f9e6e"
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(taus), 4, figsize=(WIDTH_IN, 2.1 * len(taus)), squeeze=False)
        for i, tau in enumerate(taus):
            g = good[good["rise_time_s"] == tau]
            a, b, c, d = axes[i]
            a.scatter(g["U_charge_NORM"], g["Work_NORM"], s=6, color=BLUE, alpha=0.6, lw=0)
            a.plot(1, 1, marker="s", ms=4, color=ORANGE, mec="white", mew=0.5, zorder=4)
            a.set(xlabel="U charge / linear", ylabel=r"$W/W_{\mathrm{lin}}$", ylim=(None, 1.08 * g["Work_NORM"].max()))
            test = g[g["purpose"] == "test"]
            if len(test):
                x, y = test["W_pred"] + W_SHIFT, np.maximum(test["Work_NORM"] + W_SHIFT, W_FLOOR)
                ends = (min(x.min(), y.min()) / 1.2, max(x.max(), y.max()) * 1.2)
                b.plot(ends, ends, color=INK2, lw=0.6)
                b.scatter(x, y, s=7, c=BLUE, lw=0, alpha=0.8)
                b.set(xscale="log", yscale="log", xlim=ends, ylim=ends)
                blocks = table[np.isclose(table["rise_time_us"], tau * 1e6) & ~table["all_test_shapes"].astype(bool)]
                c.plot((blocks["first_shape"] + blocks["last_shape"]) / 2, blocks["W_rms_log_error"], "-o", color=INK,
                       ms=3, lw=0.9, label="work")
                c.plot((blocks["first_shape"] + blocks["last_shape"]) / 2, blocks["U_rms_log_error"], "--s", color=BLUE,
                       ms=3, lw=0.9, label="U charge")
                c.legend(frameon=False)
            b.set(xlabel=r"Predicted $W/W_{\mathrm{lin}}$ + 0.1", ylabel=r"Measured $W/W_{\mathrm{lin}}$ + 0.1")
            c.set(xlabel="Shapes measured", ylabel="Relative error, new shapes",
                  xlim=(0, 1.05 * g["shape"].max()), ylim=(0, None))
            ranked = g.sort_values("Work_NORM")
            for part, color, label in ((ranked.tail(5), top_color, "5 highest work"), (ranked.head(5), low_color, "5 lowest work")):
                for k, shape in enumerate(part[names].to_numpy(float)):
                    d.plot(s, rise_voltage(shape, s, "bernstein"), color=color, lw=0.8, alpha=0.8, label=label if k == 0 else None)
            d.plot(s, cfgs[tau].waveform.amplitude_v * s, color=ORANGE, lw=1.0, ls=(0, (3, 2)), label="linear")
            d.set(xlabel=r"$t/\tau$", ylabel=r"$V_{\mathrm{P}}$ (V)", xlim=(0, 1))
            d.legend(loc="best", framealpha=0.85, edgecolor="none")
            for j, ax in enumerate((a, b, c, d)):
                ax.set_title(rf"$\tau$ = {tau * 1e6:g} µs", fontsize=7)
                letter(ax, "abcdefghijklmnopqrstuvwxyz"[4 * i + j], -0.3)
        fig.tight_layout()
        save(fig, "landscape_overview", folder)
        plt.close(fig)

        fig, axes = plt.subplots(len(taus), 3, figsize=(WIDTH_IN, 2.35 * len(taus)), squeeze=False)
        saved = []
        for i, tau in enumerate(taus):
            g = good[good["rise_time_s"] == tau]
            cells, edges, held = whole_map(fit_model(cfgs[tau], g), cfgs[tau])
            saved.append(cells.drop(columns=["i", "j"]).assign(rise_time_s=tau, variation_held=held))
            print(f"{tau * 1e6:g} us: the two half averages hold {100 * held:.0f} % of the variation of work over all shapes")
            linear = half_averages(linear_controls(cfgs[tau].waveform, cfgs[tau].bo.rise_points)[None])[0]
            maps = (("W_typical", "viridis_r", LogNorm(0.03, max(2.0, cells["W_typical"].max())), r"Typical $W/W_{\mathrm{lin}}$"),
                    ("U_typical", "RdPu", LogNorm(1.0, 8.5), "Typical U charge / linear"),
                    ("W_spread_log", "Purples", Normalize(0, None), "Effect of other shape details (sd of ln $W$)"))
            for j, (column, cmap, norm, label) in enumerate(maps):
                ax, grid = axes[i, j], np.full((MAP_BINS, MAP_BINS), np.nan)
                values = np.maximum(cells[column], 0.01) if column == "W_typical" else cells[column]
                grid[cells["j"], cells["i"]] = np.where(cells["shapes"] >= 3, values, np.nan)
                im = ax.pcolormesh(edges, edges, grid, cmap=cmap, norm=norm, rasterized=True)
                ax.plot(*linear, marker="s", ms=4, color=ORANGE, mec="white", mew=0.5)
                ax.set_facecolor("#ececec")
                ax.set(xlabel="Average voltage, first half (V)", ylabel="Average voltage, second half (V)")
                ax.set_title(label + rf", $\tau$ = {tau * 1e6:g} µs", fontsize=6.5)
                bar = fig.colorbar(im, ax=ax, pad=0.02, extend="neither" if j == 2 else "both")
                if j < 2:
                    ticks = [v for v in (0.03, 0.1, 0.3, 1, 2, 4, 8, 16) if norm.vmin <= v <= norm.vmax]
                    bar.set_ticks(ticks, labels=[f"{v:g}" for v in ticks])
                    bar.ax.minorticks_off()
                letter(ax, "abcdefghijklmnopqrstuvwxyz"[3 * i + j], -0.2)
        fig.tight_layout()
        save(fig, "landscape_map", folder)
        plt.close(fig)
    pd.concat(saved).to_csv(folder / "landscape_map.csv", index=False)
    for tau in taus:
        g = good[good["rise_time_s"] == tau]
        for word, row in (("Highest", g.loc[g["Work_NORM"].idxmax()]), ("Lowest", g.loc[g["Work_NORM"].idxmin()])):
            print(f"{tau * 1e6:g} us: {word} work {row['Work_NORM']:.3f} x linear ({row['Work'] * 1e12:.1f} pJ), "
                  f"U ratio {row['U_charge_NORM']:.2f}, coefficients {np.round(row[names].to_numpy(float), 2).tolist()}")


def main(sweep: Path, rise_times_s: list[float], total: int, low: float | None, high: float | None, check: bool) -> bool:
    """Returns True when every rise time was measured completely."""
    for cfg in configs(sweep, rise_times_s, Path("unused"), low, high):
        wave = cfg.waveform
        sampler = LandscapeSampler(cfg.bo.rise_points, wave.minimum_voltage_v, wave.maximum_voltage_v, SEED)
        possible = np.vstack([sampler.initial(INITIAL), sampler.candidates, sampler._tests[:total]])
        voltages = []
        for shape in possible:
            check_waveform(shape, cfg)
            voltages += [rise_voltage(shape, np.linspace(0, 1, 101), "bernstein")]
        print(f"{cfg.sweep_tag}: gap1 {wave.gap1_s * 1e9:g} ns, {total} shapes + ~{total // REFERENCE_INTERVAL + 1} linear "
              f"references; coefficients {wave.minimum_voltage_v:g} to {wave.maximum_voltage_v:g} V; {len(possible)} possible "
              f"shapes checked, rises from {np.min(voltages):.3f} to {np.max(voltages):.3f} V; reset -{wave.amplitude_v:g} V, "
              f"U {wave.amplitude_v:g} V")
    if check:
        return True
    now = dt.datetime.now()
    folder = DATA_ROOT / f"{now:%Y%m%d}" / f"full_landscape_gap1_20ns_bernstein8_{now:%H%M}"
    folder.mkdir(parents=True)
    print(f"Landscape folder: {folder}")
    for index, cfg in enumerate(configs(sweep, rise_times_s, folder, low, high)):
        print(f"\n=== {cfg.sweep_tag} ===")
        if run_one(cfg, total, first=index == 0):
            return False
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Measure the whole landscape over rise shapes.")
    parser.add_argument("folder", type=Path, help="BO sweep whose settings are used (with --plot: landscape folder)")
    parser.add_argument("--rise-times", type=float, nargs="+", default=[4e-7, 1e-5], help="seconds")
    parser.add_argument("--shapes", type=int, default=400, help="shapes per rise time, linear references not counted")
    parser.add_argument("--low", type=float, help="lowest coefficient (V); default: the sweep's BO range")
    parser.add_argument("--high", type=float, help="highest coefficient (V); default: the sweep's BO range")
    parser.add_argument("--check", action="store_true", help="plan and voltage check only, no instruments")
    parser.add_argument("--plot", action="store_true", help="tables and figures of a finished landscape, no instruments")
    args = parser.parse_args()
    if args.plot:
        plot(args.folder)
    else:
        try:
            raise SystemExit(0 if main(args.folder, args.rise_times, args.shapes, args.low, args.high, args.check) else 3)
        except SampleProtection as reason:
            print(f"STOPPED TO PROTECT THE SAMPLE: {reason}. The generator is off; everything measured is saved.")
            raise SystemExit(4)
