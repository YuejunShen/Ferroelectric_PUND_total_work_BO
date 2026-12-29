"""BO sweep for the lowest work without leakage, integral(V * (I_P - I_leak(V)) dt).

    python run_leakage_subtracted.py <BO sweep folder> --curve <leakage_curve.csv> [--repeats 3]
        [--rise-times 4e-7 ...] [--resume <folder> --start-run N] [--check]

The settings are those of an earlier total-work sweep (each rise time's own
run_config_*.json: same pulse, voltage range, Q_U limit, steps, confirmation);
only the objective changes. Default rise times: all of that sweep's. Repeats are
the outer loop, so every rise time is measured once before the second round.

Constraints: U_charge as before, and Work_leak <= BOConfig.leakage_work_limit
times the linear rise's (see total_work_bo/leakage.py and schemes.py).
bo_history columns: Work (optimized, leakage left out), Work_total, Work_leak.

Sample protection as in run_landscape.py: every waveform is checked before it is
sent; the run stops (exit code 4) if the measured voltage leaves the range by
more than 0.1 V or the linear rise's Work_total, P or U charge moves by more
than 10 % from its value after the warm-up.

--check: print the plan and expected time, no instruments. Exit code 3: "Stop safely".
"""
import argparse
import dataclasses
import datetime as dt
from pathlib import Path

import numpy as np

from resume_run import load_run
from run_exploration import sweep_runs
from run_landscape import DRIFT_WINDOW, MAX_DRIFT, VOLTAGE_MARGIN_V, SampleProtection, allowed_range, check_waveform
from total_work_bo import experiment
from total_work_bo.config import DATA_ROOT, BOConfig
from total_work_bo.leakage import load_curve
from total_work_bo.plots import post_sweep
from total_work_bo.sweep_spec import estimate_run_seconds

PROTECTED = ("Work_total", "P_rise_charge", "U_charge")
_plain_measure = experiment._measure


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
                for name in PROTECTED:
                    start, now = (np.mean([v[name] for v in part])
                                  for part in (linear_values[:DRIFT_WINDOW], linear_values[-DRIFT_WINDOW:]))
                    if abs(now / start - 1.0) > MAX_DRIFT:
                        raise SampleProtection(f"The linear rise's {name} moved {100 * (now / start - 1.0):+.1f} % since "
                                               f"the warm-up (limit {100 * MAX_DRIFT:g} %)")
        return measurement, reference, values

    return measure


def run_config(sweep: Path, tau: float, repeat: int, folder: Path, curve: Path):
    """The earlier sweep's settings at this rise time, with the leakage left out of Work."""
    runs = sweep_runs(sweep, tau).sort_values("sweep_tag")
    cfg = load_run(sweep / runs.iloc[0]["run_folder"])
    if cfg.waveform.scheme != "pu":
        raise SystemExit('The sweep must use the "pu" scheme')
    return dataclasses.replace(
        cfg, data_mother_path=folder, run_timestamp=dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
        sweep_tag=f"rise_time_s{tau:.4g}_rep{repeat}",
        waveform=dataclasses.replace(cfg.waveform, leakage_curve_file=str(curve)),
        instruments=dataclasses.replace(cfg.instruments, current_zero_offset_a=None, voltage_zero_offset_v=None),
        bo=dataclasses.replace(cfg.bo, random_seed=BOConfig().random_seed))


def main() -> int:
    parser = argparse.ArgumentParser(description="BO sweep for the lowest work without leakage.")
    parser.add_argument("sweep", type=Path, help="earlier total-work sweep whose settings are used")
    parser.add_argument("--curve", type=Path, required=True, help="leakage_curve.csv")
    parser.add_argument("--rise-times", type=float, nargs="+", help="seconds (default: all of the sweep's)")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--resume", type=Path, help="this sweep's folder, to go on in it")
    parser.add_argument("--start-run", type=int, default=1, help="run number to start at (with --resume)")
    parser.add_argument("--check", action="store_true", help="plan and expected time only, no instruments")
    args = parser.parse_args()
    curve = args.curve.resolve()
    load_curve(str(curve))
    taus = args.rise_times or sorted({load_run(p.parent).waveform.rise_time_s
                                      for p in args.sweep.glob("BO_*_rep1/run_config_*.json")})
    now = dt.datetime.now()
    folder = args.resume or (DATA_ROOT / f"{now:%Y%m%d}"
                             / f"leakage_subtracted_rise_time_logspace{len(taus)}_gap1_20ns_bernstein8_{now:%H%M}")
    plan = [(tau, repeat) for repeat in range(1, args.repeats + 1) for tau in taus]
    seconds, first, figures = 0.0, True, None
    for number, (tau, repeat) in enumerate(plan, start=1):
        if number < args.start_run:
            continue
        cfg = run_config(args.sweep, tau, repeat, folder, curve)
        if args.check:
            seconds += estimate_run_seconds(cfg, initial_warmup=first)
            w = cfg.waveform
            print(f"Run {number}: {cfg.sweep_tag}, gap1 {w.gap1_s * 1e9:g} ns, {w.minimum_voltage_v:g} to "
                  f"{w.maximum_voltage_v:g} V, U <= {1 + cfg.bo.charge_relative_tolerance:g} x linear, leakage <= "
                  f"{cfg.bo.leakage_work_limit:g} x linear, {cfg.bo.bo_steps} BO steps; {seconds / 3600:.1f} h so far")
            first = False
            continue
        print(f"\n=== Run {number}/{len(plan)}: {cfg.sweep_tag} ===", flush=True)
        experiment._measure = protected_measure()
        try:
            stopped = experiment.run_once(cfg, sweep_label=cfg.sweep_tag, repeat_index=repeat, block_on_finish=False,
                                          initial_warmup=first)
        except SampleProtection as reason:
            print(f"\nSAMPLE PROTECTION: {reason}. Stopped, the output is off.", flush=True)
            return 4
        first = False
        if stopped:
            print("Stop requested -- ending the sweep.")
            return 3
        if number != len(plan):
            figures = post_sweep.launch(folder, figures)
    if args.check:
        print(f"Folder: {folder}")
        return 0
    post_sweep.finish(folder, figures)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
