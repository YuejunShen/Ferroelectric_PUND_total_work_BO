"""Lowest Work for a given amount of switching: one BO run per target.

    python run_switching_cost.py <BO sweep folder> --u0 <u0_summary.csv ...> --rise-times 1e-5 ...
        [--targets 75 25 90 50] [--steps 250] [--known <landscape_switching_cost.csv>] [--check]

The amount switched is what is still switched when U arrives, relative to the
linear rise's: (U0 - U) / (U0 - U_linear), U0 = the U charge with P at 0 V
(measure_u0.py). "At least f" is the U limit

    U / U_linear <= U0/U_linear - f (U0/U_linear - 1)

and BO minimizes Work under it, as in a normal run (same settings as the
sweep, same confirmation). Differences:
- The constraint GP models log(U / U_linear) (constraint_log_offset 1), so it
  resolves the whole range from nothing to everything switched.
- The first initial shapes are the cheapest known ones around the target
  (--known, and this folder's earlier runs at the same rise time); the others
  are random as usual. Random shapes at long rise times
  switch nearly everything or nothing, so few would lie near the target.
- Sample protection as in run_landscape.py: every waveform is checked before it
  is sent, and the run stops (exit code 4) if the measured voltage leaves the
  range by more than 0.1 V or the linear rise drifts by more than 10 %.

--check: the limits and seed shapes only, no instruments. Exit code 3: "Stop safely".
"""
import argparse
import dataclasses
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from run_landscape import (DRIFT_WINDOW, MAX_DRIFT, VOLTAGE_MARGIN_V, SampleProtection, allowed_range, check_waveform,
                           configs)
from total_work_bo import experiment
from total_work_bo.config import DATA_ROOT
from total_work_bo.optimizer import BayesianRiseOptimizer

SEEDS_NEAR, SEEDS_ABOVE = 8, 4
INITIAL_SHAPES = 40
SEED = 20261225
_plain_measure = experiment._measure


def u_limit(u0_ratio: float, fraction: float) -> float:
    return u0_ratio - fraction * (u0_ratio - 1.0)


def known_shapes(known: Path | None, folder: Path, cfg) -> pd.DataFrame:
    """Measured shapes at this rise time: the --known table and this folder's earlier runs."""
    columns = [f"V{i}" for i in range(cfg.bo.rise_points)] + ["Work_NORM", "U_charge_NORM"]
    parts = [pd.DataFrame(columns=columns, dtype=float)]
    if known is not None:
        d = pd.read_csv(known)
        parts.append(d.loc[np.isclose(d["rise_time_us"], cfg.waveform.rise_time_s * 1e6, rtol=1e-3), columns])
    for history in folder.glob(f"BO_*_rise_time_s{cfg.waveform.rise_time_s:.4g}/bo_history_*.csv"):
        d = pd.read_csv(history)
        parts.append(d.loc[d["phase"].isin(["random initial", "BO optimization"]), columns])
    return pd.concat([p for p in parts if len(p)] or parts, ignore_index=True)


def seed_shapes(d: pd.DataFrame, u0_ratio: float, fraction: float) -> np.ndarray:
    """The cheapest known shapes just around the target, then the cheapest above it."""
    names = [name for name in d if name.startswith("V")]
    d = d.drop_duplicates(names)
    switched = (u0_ratio - d["U_charge_NORM"]) / (u0_ratio - 1.0)
    near = d[switched.between(fraction - 0.10, min(fraction + 0.20, 0.97))].nsmallest(SEEDS_NEAR, "Work_NORM")
    above = d[switched >= fraction].drop(near.index, errors="ignore").nsmallest(SEEDS_ABOVE, "Work_NORM")
    return pd.concat([near, above])[names].to_numpy(dtype=float)


def seeded_optimizer(seeds: np.ndarray):
    class SeededOptimizer(BayesianRiseOptimizer):
        """The first random initial shapes are the seeds."""

        def _spread_shape(self, index, low, high):
            if index < len(seeds):
                return np.clip(seeds[index], low, high)
            return super()._spread_shape(index, low, high)

    return SeededOptimizer


def protected_measure():
    linear_values: list[dict] = []

    def measure(cfg, panel, protocol, linear):
        check_waveform(np.asarray(protocol, dtype=float), cfg)
        measurement, reference, values = _plain_measure(cfg, panel, protocol, linear)
        low, high = allowed_range(cfg)
        seen = measurement.voltage_measured_v
        if seen.min() < low - VOLTAGE_MARGIN_V or seen.max() > high + VOLTAGE_MARGIN_V:
            raise SampleProtection(f"Measured voltage {seen.min():.3f} / {seen.max():.3f} V is outside "
                                   f"{low:g} / {high:g} V by more than {VOLTAGE_MARGIN_V:g} V")
        if linear:
            linear_values.append(values)
            if len(linear_values) >= 2 * DRIFT_WINDOW:
                for name in ("Work", "P_rise_charge", "U_charge"):
                    start, now = (np.mean([v[name] for v in part])
                                  for part in (linear_values[:DRIFT_WINDOW], linear_values[-DRIFT_WINDOW:]))
                    if abs(now / start - 1.0) > MAX_DRIFT:
                        raise SampleProtection(f"The linear rise's {name} moved {100 * (now / start - 1.0):+.1f} % since "
                                               f"the warm-up (limit {100 * MAX_DRIFT:g} %)")
        return measurement, reference, values

    return measure


def target_config(sweep: Path, rise_time_s: float, folder: Path, limit: float, percent: float, index: int, steps: int,
                  warmup: int):
    cfg = next(configs(sweep, [rise_time_s], folder, None, None))
    original = cfg.bo
    return dataclasses.replace(
        cfg, warmup_repeats=warmup, sweep_tag=f"switched_{percent:g}pct_rise_time_s{rise_time_s:.4g}",
        bo=dataclasses.replace(original, initial_random_measurements=INITIAL_SHAPES, random_design="spread",
                               bo_steps=steps, confirm_top=5, confirm_repeats=5, charge_relative_tolerance=limit - 1.0,
                               constraint_transform="log_deficit", constraint_log_offset=1.0, random_seed=SEED + index))


def main() -> int:
    parser = argparse.ArgumentParser(description="BO for the lowest Work at given amounts of switching.")
    parser.add_argument("sweep", type=Path, help="BO sweep whose settings are used")
    parser.add_argument("--u0", type=Path, nargs="+", required=True, help="u0_summary.csv file(s) of measure_u0.py")
    parser.add_argument("--rise-times", type=float, nargs="+", default=[1e-5], help="seconds, in measuring order")
    parser.add_argument("--targets", type=float, nargs="+", default=[75, 25, 90, 50], help="%% switched, in measuring order")
    parser.add_argument("--steps", type=int, default=250, help="BO steps per target")
    parser.add_argument("--known", type=Path, help="switching_cost_shapes.csv with measured shapes for the start")
    parser.add_argument("--warmup", type=int, nargs=2, default=[150, 50],
                        help="linear rises before each rise time's first target, and before its other targets")
    parser.add_argument("--check", action="store_true", help="limits and seed shapes only, no instruments")
    args = parser.parse_args()
    if not all(0 < t < 100 for t in args.targets):
        parser.error("targets must lie between 0 and 100 %")
    table = pd.concat([pd.read_csv(path) for path in args.u0], ignore_index=True)
    ratios = {}
    for tau in args.rise_times:
        rows = table[np.isclose(table["rise_time_us"], tau * 1e6, rtol=1e-3)]
        if len(rows) != 1:
            raise SystemExit(f"{len(rows)} U0 values for {tau:g} s, need one")
        ratios[tau] = float(rows["U0_over_linear"].iloc[0])
    now = dt.datetime.now()
    folder = DATA_ROOT / f"{now:%Y%m%d}" / f"switching_cost_gap1_20ns_bernstein8_{now:%H%M}"
    log = []
    for tau in args.rise_times:
        for index, percent in enumerate(args.targets):
            limit = u_limit(ratios[tau], percent / 100.0)
            cfg = target_config(args.sweep, tau, folder, limit, percent, index, args.steps, args.warmup[index > 0])
            seeds = seed_shapes(known_shapes(args.known, folder, cfg), ratios[tau], percent / 100.0)
            for seed in seeds:
                check_waveform(seed, cfg)
            print(f"\n=== {tau * 1e6:g} us, at least {percent:g} % switched: U <= {limit:.4f} x linear, {len(seeds)} seed "
                  f"shapes, {cfg.warmup_repeats} + {cfg.bo.total_measurements} + {cfg.bo.confirmation_measurements} "
                  f"measurements ===", flush=True)
            if args.check:
                continue
            folder.mkdir(parents=True, exist_ok=True)
            log.append({"run_folder": cfg.output_directory.name, "rise_time_us": tau * 1e6, "target_pct": percent,
                        "U_limit_over_linear": limit, "U0_over_linear": ratios[tau], "seed_shapes": len(seeds)})
            pd.DataFrame(log).to_csv(folder / "targets.csv", index=False)
            print(f"Folder: {folder}")
            experiment.BayesianRiseOptimizer = seeded_optimizer(seeds)
            experiment._measure = protected_measure()
            if experiment.run_once(cfg, sweep_label=cfg.sweep_tag, block_on_finish=False):
                return 3
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SampleProtection as reason:
        print(f"STOPPED TO PROTECT THE SAMPLE: {reason}. The generator is off; everything measured before is saved.")
        raise SystemExit(4)
