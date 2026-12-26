"""Measure U0, the U charge when P has switched nothing, and how much switches by itself at 0 V.

    python measure_u0.py <BO sweep folder> [--rise-times 4e-7 1e-5] [--repeats 6] [--warmup 20 100] [--check]

With the sweep's settings (reset, gaps, U pulse, averaging), three P shapes are
measured in turn, so all see the same drift: the linear rise, P held at the
reset voltage (keeps everything as the reset left it: U0) and P held at 0 V.
Then, for any shape,

    remaining switched fraction = (U0 - U) / (U0 - U_linear)

i.e. the polarization still switched when U arrives, as a fraction of the
linear rise's. P at 0 V is NOT the "nothing switched" reference: part of the
polarization switches by itself at 0 V, more at longer rise times
(self_switched_fraction). The dielectric and leakage charge of U is the same in
all as long as it does not depend on the polarization state.

--check: the waveforms' voltages only, no instruments. Sample protection as in
run_landscape.py (exit code 4). Writes u0_summary.csv into
<DATA_ROOT>/<date>/u0_reference_<time>/.
"""
import argparse
import dataclasses
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from run_landscape import Measuring, SampleProtection, check_waveform, configs
from total_work_bo import experiment
from total_work_bo.config import DATA_ROOT
from total_work_bo.control_panel import ControlPanel
from total_work_bo.storage import append_run_log, save_run_config
from total_work_bo.waveform import build_pund_waveform, linear_controls

ZERO_PHASE, RESET_PHASE = "P at 0 V", "P at reset voltage"


def held_shapes(cfg) -> dict:
    n = cfg.bo.rise_points
    return {RESET_PHASE: np.full(n, -cfg.waveform.amplitude_v), ZERO_PHASE: np.zeros(n)}


def check(cfg) -> None:
    for name, shape in (*held_shapes(cfg).items(), ("linear", linear_controls(cfg.waveform, cfg.bo.rise_points))):
        check_waveform(shape, cfg)
        arb, timing = build_pund_waveform(shape, cfg.waveform)
        time_s = np.arange(len(arb.voltage_v)) / cfg.waveform.sample_rate_hz
        p = (time_s > timing.p_rise_start_s) & (time_s < timing.p_rise_start_s + timing.rise_time_s)
        print(f"  {cfg.waveform.rise_time_s * 1e6:g} us, {name}: whole period {arb.voltage_v.min():.3f} to "
              f"{arb.voltage_v.max():.3f} V, during P {arb.voltage_v[p].min():.3f} to {arb.voltage_v[p].max():.3f} V")


def run_one(cfg, repeats: int, warmup: int) -> tuple[dict, bool]:
    """(summary row, True if "Stop safely" was clicked)"""
    cfg = experiment._with_measured_zero_offsets(cfg)
    save_run_config(cfg)
    append_run_log(cfg, sweep_label=cfg.sweep_tag)
    panel = ControlPanel(cfg)
    run = Measuring(cfg, panel)
    panel.show_next(run.linear, "U0: linear warm-up")
    try:
        experiment._warm_up(cfg, panel, run.linear, warmup)
        for repeat in range(repeats):
            if panel.stop_requested:
                break
            for phase, shape in held_shapes(cfg).items():
                run.reference()
                result = run.measure(shape, phase)
                print(f"{repeat + 1}/{repeats}: {phase}: U = {result['U_charge']:.5f} C/m2 "
                      f"({result['U_charge_NORM']:.3f} x linear), current peak {result['current_peak_divisions']:.2f} div"
                      f"{' CLIPPED' if result['clipped'] else ''}", flush=True)
        if not panel.stop_requested:
            run.reference()
    finally:
        panel.finish(block=False)
    data = run.recorder.data
    row = {"rise_time_us": cfg.waveform.rise_time_s * 1e6, "gap1_s": cfg.waveform.gap1_s, "gap2_s": cfg.waveform.gap2_s}
    for name, phase in (("U0", RESET_PHASE), ("U_P_at_0V", ZERO_PHASE), ("U_linear", "linear reference")):
        u = data.loc[data["phase"] == phase, "U_charge"] if len(data) else pd.Series(dtype=float)
        row |= {f"{name}_C_m2": u.mean(), f"{name}_sd": u.std(), f"{name}_n": len(u)}
    row["switched_by_linear_C_m2"] = row["U0_C_m2"] - row["U_linear_C_m2"]
    row["self_switched_fraction"] = (row["U0_C_m2"] - row["U_P_at_0V_C_m2"]) / row["switched_by_linear_C_m2"]
    row["U0_over_linear"] = row["U0_C_m2"] / row["U_linear_C_m2"]
    return row, panel.stop_requested


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure the U charge with P held at the reset voltage and at 0 V.")
    parser.add_argument("sweep", type=Path, help="BO sweep whose settings are used")
    parser.add_argument("--rise-times", type=float, nargs="+", default=[4e-7, 1e-5], help="seconds")
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--warmup", type=int, nargs=2, default=[20, 100],
                        help="linear rises before each rise time, and more before the first one")
    parser.add_argument("--check", action="store_true", help="waveform voltages only, no instruments")
    args = parser.parse_args()
    now = dt.datetime.now()
    folder = DATA_ROOT / f"{now:%Y%m%d}" / f"u0_reference_{now:%H%M}"
    plan = [dataclasses.replace(cfg, sweep_tag=cfg.sweep_tag.replace("landscape", "u0"))
            for cfg in configs(args.sweep, args.rise_times, folder, None, None)]
    for cfg in plan:
        check(cfg)
    if args.check:
        return 0
    folder.mkdir(parents=True)
    print(f"U0 folder: {folder}")
    rows = []
    for index, cfg in enumerate(plan):
        print(f"\n=== {cfg.sweep_tag} ===", flush=True)
        row, stopped = run_one(cfg, args.repeats, args.warmup[0] + (args.warmup[1] if index == 0 else 0))
        rows.append(row)
        pd.DataFrame(rows).to_csv(folder / "u0_summary.csv", index=False)
        if stopped:
            return 3
    print(pd.DataFrame(rows).round(5).to_string(index=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SampleProtection as reason:
        print(f"STOPPED TO PROTECT THE SAMPLE: {reason}. The generator is off; everything measured is saved.")
        raise SystemExit(4)
