"""Measure a fixed list of rise shapes, to check the GP landscape of a finished
sweep (plots/protocol_entropy.py) against the device.

Step 1, plan (no instrument; needs protocol_entropy's results):
    python -m total_work_bo.check_shapes plan <sweep folder> [--levels 15] [--level-n 8]
  writes <sweep>/protocol_entropy/check_shapes_plan.csv with
    gp_min        for each n: the GP's lowest feasible, trusted shape (W*)
    level         for --level-n: --levels shapes drawn from the nested-sampling
                  points, at work levels W* + 0.004 ... W* + 0.05 (typical shapes
                  of each level, not the best ones)
    measured_best for each n: the best confirmed shape of the sweep (drift check
                  against its original confirmation)
  each with the GP's predicted W/W_lin, its sd and the predicted U ratio.

Step 2, measure (instruments; after any running sweep has finished):
    python -m total_work_bo.check_shapes measure <plan csv> [--rounds 5] [--warmup 150] [--dry-run]
  plays the shapes with the sweep's own waveform settings (its run_config's
  "waveform"; instrument and device settings from last_settings.json, checked
  against the sweep's): zero offsets, --warmup linear rises, then --rounds
  rounds of one linear rise plus every shape in a fresh random order, and a
  closing linear rise. Each shape is normalized against the linear rises around
  it (centered mean of 3, interpolated), as in the BO runs. Ctrl+C stops after
  the current measurement and still writes the summary. --dry-run builds every
  waveform and prints the plan and its duration without touching an instrument.
  Output, in <data root>/<today>/BO_total_work_<device>_<HHMM>_check_shapes/:
    check_<timestamp>.csv          one row per measurement (raw Work, U_charge)
    check_<timestamp>_normalized.csv   the same with W/W_lin, U ratio, feasible
    check_<timestamp>_summary.csv  one row per shape: measured mean, sd, s.e.m.
                                   next to the prediction, z = (meas - pred) / sd
    trace_/rise_ CSVs per measurement, warmup/, zero_offsets, run_config
"""

import argparse
import csv
import dataclasses
import datetime as dt
import glob
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

U_LIMIT = 1.02
OFFSET = 100.0  # protocol_entropy: f < OFFSET means feasible and trusted
SECONDS_PER_MEASUREMENT = 3.7


# --- plan ------------------------------------------------------------------

def _sweep_run_config(sweep: Path) -> dict:
    return json.load(open(sorted(glob.glob(str(sweep / "BO_*" / "run_config_*.json")))[0]))


def _surrogates(sweep: Path, results: dict) -> dict:
    """{(basis, n, tau): Surrogate} from protocol_entropy's cached full-data GP fits."""
    from .plots.protocol_entropy import Surrogate
    cache = pickle.loads((sweep / "protocol_entropy" / "gp_fits.pkl").read_bytes())
    out = {}
    for key, entry in cache.items():
        basis, n, tau = key[:3]
        if (basis, n, tau) in results:
            r = results[(basis, n, tau)]
            out[(basis, n, tau)] = Surrogate(*entry["all"], basis, n, r["low"], r["high"])
    return out


def _measured_best(sweep: Path) -> dict:
    """{n: (coefficients, confirmed W mean, run name)}: the lowest confirmed
    mean among every run's rank-1 candidate that met the charge limit."""
    best = {}
    for f in glob.glob(str(sweep / "BO_*" / "confirm_summary_*.csv")):
        s = pd.read_csv(f)
        s = s[s.meets_target.astype(bool)]
        if s.empty:
            continue
        top = s.sort_values("Work_NORM_mean").iloc[0]
        n = sum(1 for c in s.columns if c.startswith("V") and c[1:].isdigit() and pd.notna(top[c]))
        c = top[[f"V{k}" for k in range(n)]].to_numpy(float)
        if n not in best or top.Work_NORM_mean < best[n][1]:
            best[n] = (c, float(top.Work_NORM_mean), Path(f).parent.name)
    return best


def plan(sweep: Path, levels: int = 15, level_n: int = 8, seed: int = 0) -> Path:
    sweep = Path(sweep)
    results = pickle.load(open(sweep / "protocol_entropy" / "nested_results.pkl", "rb"))
    surrogates = _surrogates(sweep, results)
    rng = np.random.default_rng(seed)
    rows = []

    def add(label, group, basis, n, tau, c, source, measured_w=np.nan):
        f, w, u = surrogates[(basis, n, tau)].evaluate(c[None, :])
        sd = surrogates[(basis, n, tau)].sd_w(c[None, :])[0]
        row = dict(label=label, group=group, basis=basis, n=n, tau_us=tau, pred_W=w[0], pred_W_sd=sd,
                   pred_U=u[0], pred_trusted=bool(f[0] < 3 * OFFSET), original_W=measured_w, source=source)
        row.update({f"C{k}": v for k, v in enumerate(c)})
        rows.append(row)

    best = _measured_best(sweep)
    for (basis, n, tau), r in sorted(results.items(), key=lambda kv: kv[0][1]):
        res = r["fits"]["all"]
        ok = np.flatnonzero(res["f"] < OFFSET)
        i_min = ok[np.argmin(res["f"][ok])]
        w_star = res["f"][i_min]
        add(f"gp_min_n{n}", "gp_min", basis, n, tau, res["C"][i_min], "nested sampling minimum")
        if n == level_n and levels > 0:
            picked = set()
            for k, target in enumerate(w_star + np.linspace(0.004, 0.05, levels)):
                band = [i for i in ok if abs(res["f"][i] - target) < 0.002 and i not in picked]
                if not band:
                    band = [i for i in ok[np.argsort(np.abs(res["f"][ok] - target))][:20] if i not in picked]
                i = int(rng.choice(band))
                picked.add(i)
                add(f"level{k + 1:02d}_n{n}", "level", basis, n, tau, res["C"][i],
                    f"nested sampling point at W ~ {target:.4f}")
        if n in best:
            c, w_conf, run = best[n]
            add(f"measured_best_n{n}", "measured_best", basis, n, tau, c, f"confirmed best of {run}", w_conf)

    out = sweep / "protocol_entropy" / "check_shapes_plan.csv"
    table = pd.DataFrame(rows)
    table.to_csv(out, index=False)
    show = table[["label", "n", "pred_W", "pred_W_sd", "pred_U", "pred_trusted", "original_W"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n{len(table)} shapes -> {out}")
    return out


# --- measure ---------------------------------------------------------------

def _coefficients(row) -> np.ndarray:
    return np.array([row[f"C{k}"] for k in range(int(row["n"]))], dtype=float)


def _config(plan_path: Path):
    """load_config() with the sweep's waveform; warns where instrument or device
    settings differ from the sweep's."""
    from .config import DATA_ROOT, PUNDWaveformConfig
    from .settings_store import load_config
    saved = _sweep_run_config(plan_path.parent.parent)
    cfg = load_config()
    cfg = dataclasses.replace(cfg, waveform=PUNDWaveformConfig.from_saved(saved["waveform"]),
                              data_mother_path=DATA_ROOT / dt.datetime.now().strftime("%Y%m%d"),
                              sweep_tag="check_shapes")
    for section in ("instruments", "device"):
        now = dataclasses.asdict(getattr(cfg, section))
        for key, value in saved[section].items():
            if key in now and "zero_offset" not in key and now[key] != value:
                print(f"WARNING: {section}.{key} is {now[key]!r} now, {value!r} in the sweep")
    return cfg


def _schedule(shapes: pd.DataFrame, rounds: int, rng) -> list:
    """[(round, plan row index or None for a linear rise)]."""
    order = []
    for r in range(1, rounds + 1):
        order.append((r, None))
        order += [(r, int(i)) for i in rng.permutation(shapes.index)]
    order.append((rounds + 1, None))
    return order


def normalize(raw: pd.DataFrame) -> pd.DataFrame:
    """W/W_lin and U ratio against the linear rises around each row (centered
    mean of 3 consecutive linear rises, interpolated by measurement index)."""
    from .optimizer import _centered_mean
    lin = raw[raw.group == "linear"]
    at = raw["index"].to_numpy(float)
    w_ref = np.interp(at, lin["index"], _centered_mean(lin.Work.to_numpy(float), 3))
    u_ref = np.interp(at, lin["index"], _centered_mean(lin.U_charge.to_numpy(float), 3))
    out = raw.assign(W_lin=w_ref, U_lin=u_ref, W=raw.Work / w_ref, U=raw.U_charge / u_ref)
    return out.assign(feasible=out.U <= U_LIMIT)


def summarize(norm: pd.DataFrame, shapes: pd.DataFrame) -> pd.DataFrame:
    m = norm[norm.group != "linear"]
    g = m.groupby("label")
    s = pd.DataFrame({"n_meas": g.size(), "W_mean": g.W.mean(), "W_sd": g.W.std(), "U_mean": g.U.mean(),
                      "U_sd": g.U.std(), "feasible_fraction": g.feasible.mean()})
    s["W_sem"] = s.W_sd / np.sqrt(s.n_meas)
    s = shapes.set_index("label")[["group", "n", "pred_W", "pred_W_sd", "pred_U", "original_W"]].join(s, how="inner")
    s["W_minus_pred"] = s.W_mean - s.pred_W
    s["z"] = s.W_minus_pred / np.sqrt(s.pred_W_sd ** 2 + s.W_sem.fillna(0) ** 2)
    s["work_reduction_pct"] = 100 * (1 - s.W_mean)
    lin = norm[norm.group == "linear"]
    print(f"linear rises: {len(lin)}, Work spread (sd/mean) {lin.Work.std() / lin.Work.mean():.4f}, "
          f"U_charge spread {lin.U_charge.std() / lin.U_charge.mean():.4f}")
    return s.reset_index()


def measure(plan_path: Path, rounds: int = 5, warmup: int = 150, seed: int | None = None,
            dry_run: bool = False) -> Path | None:
    from .waveform import build_pund_waveform, linear_controls, rise_voltage
    plan_path = Path(plan_path)
    shapes = pd.read_csv(plan_path)
    cfg = _config(plan_path)
    linear = linear_controls(cfg.waveform, 8)
    for _, row in shapes.iterrows():  # every waveform within the bounds and the safety limit
        build_pund_waveform(_coefficients(row), cfg.waveform)
    rng = np.random.default_rng(seed)
    order = _schedule(shapes, rounds, rng)
    minutes = (len(order) + warmup) * SECONDS_PER_MEASUREMENT / 60
    print(f"{len(shapes)} shapes x {rounds} rounds + {rounds + 1} linear rises = {len(order)} measurements, "
          f"plus {warmup} warm-up rises: ~{minutes:.0f} min")
    print(f"waveform: {cfg.waveform.rise_basis}, rise {cfg.waveform.rise_time_s * 1e6:g} us, amplitude "
          f"{cfg.waveform.amplitude_v} V, bounds [{cfg.waveform.minimum_voltage_v}, {cfg.waveform.maximum_voltage_v}] V")
    if dry_run:
        print("dry run: every waveform builds; no instrument touched")
        return None

    from .experiment import _with_measured_zero_offsets
    from .measurement import apply_rise_and_measure
    from .storage import _write_traces, save_run_config, save_warmup_measurement
    cfg = _with_measured_zero_offsets(cfg)
    save_run_config(cfg)
    shapes.to_csv(cfg.output_directory / f"check_{cfg.run_timestamp}_plan.csv", index=False)
    raw_path = cfg.output_directory / f"check_{cfg.run_timestamp}.csv"
    columns = ["index", "logged_at", "round", "label", "group", "n", "Work", "U_charge", "P_rise_charge",
               "max_knot_error_v", "trace_file", "rise_file", "coefficients"]
    try:
        print(f"Applying the linear rise {warmup} time(s) before measuring ...")
        for k in range(1, warmup + 1):
            save_warmup_measurement(apply_rise_and_measure(linear, cfg), k, cfg)
            if k % 50 == 0:
                print(f"  warm-up {k}/{warmup}")
        with raw_path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(columns)
            last_w = None
            for index, (rnd, i) in enumerate(order):
                if i is None:
                    label, group, c = "linear", "linear", linear
                else:
                    row = shapes.loc[i]
                    label, group, c = row.label, row.group, _coefficients(row)
                m = apply_rise_and_measure(c, cfg)
                trace, rise = _write_traces(m, cfg.output_directory, f"{cfg.run_timestamp}_m{index:04d}")
                commanded = rise_voltage(c, np.linspace(0.0, 1.0, c.size), cfg.waveform.rise_basis)
                error = float(np.abs(m.measured_control_voltages_v - commanded).max())
                v = m.values
                writer.writerow([index, dt.datetime.now().isoformat(timespec="seconds"), rnd, label, group, c.size,
                                 v["Work"], v["U_charge"], v["P_rise_charge"], error, trace.name, rise.name,
                                 json.dumps([float(x) for x in c])])
                handle.flush()
                if group == "linear":
                    last_w = v["Work"]
                    print(f"[{index + 1}/{len(order)}] round {rnd}: linear rise, Work {v['Work']:.5g} J")
                else:
                    print(f"[{index + 1}/{len(order)}] round {rnd}: {label}, W/W_lin ~ {v['Work'] / last_w:.4f} "
                          f"(predicted {shapes.loc[i, 'pred_W']:.4f})")
    except KeyboardInterrupt:
        print("\nStopped -- summarizing what was measured.")
    raw = pd.read_csv(raw_path) if raw_path.exists() else pd.DataFrame()
    if (raw.get("group") == "linear").sum() < 2:
        print("Fewer than 2 linear rises measured -- no summary.")
        return raw_path
    norm = normalize(raw)
    norm.to_csv(raw_path.with_name(f"check_{cfg.run_timestamp}_normalized.csv"), index=False)
    summary = summarize(norm, shapes)
    summary.to_csv(raw_path.with_name(f"check_{cfg.run_timestamp}_summary.csv"), index=False)
    cols = ["label", "pred_W", "pred_W_sd", "W_mean", "W_sem", "z", "U_mean", "feasible_fraction", "original_W"]
    print(summary[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved to {cfg.output_directory}")
    return raw_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Measure fixed rise shapes to check a sweep's GP landscape.")
    sub = parser.add_subparsers(dest="step", required=True)
    p = sub.add_parser("plan", help="choose the shapes (no instrument)")
    p.add_argument("sweep_folder", type=Path)
    p.add_argument("--levels", type=int, default=15, help="shapes at work levels W* + 0.004 ... + 0.05")
    p.add_argument("--level-n", type=int, default=8, help="rise points of the level shapes")
    p.add_argument("--seed", type=int, default=0)
    m = sub.add_parser("measure", help="measure the planned shapes")
    m.add_argument("plan_csv", type=Path)
    m.add_argument("--rounds", type=int, default=5)
    m.add_argument("--warmup", type=int, default=150, help="linear rises before measuring")
    m.add_argument("--seed", type=int, default=None, help="shuffle seed (default: random)")
    m.add_argument("--dry-run", action="store_true", help="build every waveform, touch no instrument")
    args = parser.parse_args()
    if args.step == "plan":
        plan(args.sweep_folder, args.levels, args.level_n, args.seed)
    else:
        measure(args.plan_csv, args.rounds, args.warmup, args.seed, args.dry_run)
