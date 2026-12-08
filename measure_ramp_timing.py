"""Check the timing of the fast edges: the linear-rise PUND period measured
with other_ramp_time_s (reset edges, P and U falls) at each of RAMPS_S.

For every fast edge it compares the measured 50 % crossing of the voltage
(scope input, time from the trigger, as the analysis uses it) with the
commanded one: the AWG samples held for one sample period each (the STEP
filter switches at sample boundaries). A delay that is the same for every
edge and ramp is a fixed lag between the sync trigger and the output; the
analysis windows (pund_timing) assume none. Also prints Work and U_charge per
ramp, and opens an interactive window: per edge, the measured voltage and
current of every ramp, the commanded samples, and the analysis window edges.

    python measure_ramp_timing.py                 # measure, save, show
    python measure_ramp_timing.py --plot <folder> # show a saved measurement again

Needs the instruments to itself (no run going). Nothing in the package changes.
"""

import argparse
import dataclasses
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from total_work_bo.config import ExperimentConfig
from total_work_bo.settings_store import load_config
from total_work_bo.instruments import measure_zero_offsets
from total_work_bo.measurement import apply_rise_and_measure
from total_work_bo.waveform import build_pund_waveform, linear_controls, pund_timing

RAMPS_S = (10e-9, 20e-9, 40e-9)
REPEATS = 3  # rounds; each round measures every ramp once (interleaved, so drift cancels)
WARMUP = 20  # linear rises (first ramp) before the first saved measurement
SEARCH_S = 150e-9  # half-width of the window searched for each measured crossing


def _config(base: ExperimentConfig, ramp_s: float) -> ExperimentConfig:
    waveform = dataclasses.replace(base.waveform, other_ramp_time_s=ramp_s, rise_basis="points", scheme="pu")
    return dataclasses.replace(base, waveform=waveform)


def _commanded(cfg: ExperimentConfig) -> tuple[np.ndarray, np.ndarray]:
    arb, _ = build_pund_waveform(linear_controls(cfg.waveform, 2), cfg.waveform)
    return np.arange(arb.voltage_v.size) / arb.sample_rate_hz, np.asarray(arb.voltage_v, dtype=float)


def _edges(cfg: ExperimentConfig) -> dict[str, tuple[float, float, float]]:
    """name -> (time the edge starts, value before, value after), nominal."""
    w, t = cfg.waveform, pund_timing(cfg.waveform)
    a, r = w.amplitude_v, w.other_ramp_time_s
    p_end = t.p_rise_start_s + w.rise_time_s
    u_end = t.u_rise_start_s + w.u_rise_s + w.pulse_width_s
    return {"reset fall": (w.pre_baseline_s, 0.0, -a),
            "reset rise": (w.pre_baseline_s + r + w.reset_pulse_width_s, -a, 0.0),
            "P fall": (p_end, a, 0.0),
            "U fall": (u_end, a, 0.0),
            "next reset fall": (t.period_duration_s + w.pre_baseline_s, 0.0, -a)}


def _crossing(time_s, values, level, start_s, stop_s, falling) -> float:
    """First time values crosses level in [start_s, stop_s] (linear interpolation), NaN if none."""
    inside = np.flatnonzero((time_s >= start_s) & (time_s <= stop_s))
    if inside.size < 2:
        return np.nan
    t, v = time_s[inside], values[inside] - level
    hits = np.flatnonzero((v[:-1] > 0) & (v[1:] <= 0) if falling else (v[:-1] < 0) & (v[1:] >= 0))
    if hits.size == 0:
        return np.nan
    k = hits[0]
    return float(t[k] - v[k] * (t[k + 1] - t[k]) / (v[k + 1] - v[k]))


def _commanded_crossing(cmd_t, cmd_v, rate, level, start_s, stop_s, falling) -> float:
    """The sample boundary where the held AWG value crosses level."""
    held_t = np.repeat(cmd_t, 2)[1:]
    held_t = np.append(held_t, cmd_t[-1] + 1.0 / rate)
    held_v = np.repeat(cmd_v, 2)
    return _crossing(held_t, held_v, level, start_s, stop_s, falling)


def measure(base: ExperimentConfig) -> Path:
    folder = base.data_mother_path / f"ramp_timing_{dt.datetime.now():%H%M%S}"
    folder.mkdir(parents=True, exist_ok=True)
    print("Measuring the scope's zero offsets (AWG on at 0 V) ...")
    offsets = measure_zero_offsets(base, captures=base.zero_offset_captures, verbose=False)
    base = dataclasses.replace(base, instruments=dataclasses.replace(
        base.instruments, current_zero_offset_a=offsets["current_zero_offset_a"],
        voltage_zero_offset_v=offsets["voltage_zero_offset_v"]))
    print(f"I0 = {offsets['current_zero_offset_a'] * 1e6:+.3f} uA, V0 = {offsets['voltage_zero_offset_v'] * 1e3:+.3f} mV")
    (folder / "zero_offsets.json").write_text(json.dumps(offsets, indent=2))
    configs = {ramp: _config(base, ramp) for ramp in RAMPS_S}
    for ramp, cfg in configs.items():
        cmd_t, cmd_v = _commanded(cfg)
        pd.DataFrame({"time_s": cmd_t, "voltage_v": cmd_v}).to_csv(folder / f"commanded_ramp{ramp * 1e9:g}ns.csv", index=False)
    linear = linear_controls(base.waveform, 2)
    print(f"Warm-up: {WARMUP} linear rises ...")
    for _ in range(WARMUP):
        apply_rise_and_measure(linear, configs[RAMPS_S[0]])
    rows = []
    for repeat in range(1, REPEATS + 1):
        for ramp, cfg in configs.items():
            m = apply_rise_and_measure(linear, cfg)
            pd.DataFrame({"time_s": m.time_s, "voltage_v": m.voltage_v, "voltage_measured_v": m.voltage_measured_v,
                          "current_a": m.current_a}).to_csv(folder / f"trace_ramp{ramp * 1e9:g}ns_rep{repeat}.csv",
                                                            index=False)
            rows.append({"ramp_ns": ramp * 1e9, "repeat": repeat, **m.values})
            print(f"round {repeat}, ramp {ramp * 1e9:g} ns: Work {m.values['Work'] * 1e12:.2f} pJ, "
                  f"U_charge {m.values['U_charge']:.5f} C/m^2")
    pd.DataFrame(rows).to_csv(folder / "values.csv", index=False)
    (folder / "settings.json").write_text(json.dumps({"ramps_s": RAMPS_S, "repeats": REPEATS, "warmup": WARMUP,
                                                      "waveform": dataclasses.asdict(base.waveform)}, indent=2))
    return folder


def analyse(folder: Path, base: ExperimentConfig) -> pd.DataFrame:
    rows = []
    values = pd.read_csv(folder / "values.csv")
    for ramp_ns in sorted(values["ramp_ns"].unique()):
        cfg = _config(base, ramp_ns * 1e-9)
        cmd = pd.read_csv(folder / f"commanded_ramp{ramp_ns:g}ns.csv")
        cmd_t, cmd_v = cmd["time_s"].to_numpy(), cmd["voltage_v"].to_numpy()
        for path in sorted(folder.glob(f"trace_ramp{ramp_ns:g}ns_rep*.csv")):
            trace = pd.read_csv(path)
            t, v = trace["time_s"].to_numpy(), trace["voltage_measured_v"].to_numpy()
            for name, (edge_s, before, after) in _edges(cfg).items():
                level, falling = 0.5 * (before + after), after < before
                commanded = _commanded_crossing(cmd_t, cmd_v, cfg.waveform.sample_rate_hz, level,
                                                edge_s - SEARCH_S, edge_s + SEARCH_S, falling)
                if np.isnan(commanded):  # the next period's reset: the commanded period repeats
                    period = pund_timing(cfg.waveform).period_duration_s
                    commanded = period + _commanded_crossing(cmd_t, cmd_v, cfg.waveform.sample_rate_hz, level,
                                                             edge_s - period - SEARCH_S, edge_s - period + SEARCH_S, falling)
                measured = _crossing(t, v, level, commanded - SEARCH_S, commanded + SEARCH_S, falling)
                rows.append({"ramp_ns": ramp_ns, "trace": path.stem, "edge": name, "nominal_start_ns": edge_s * 1e9,
                             "commanded_50pct_ns": commanded * 1e9, "measured_50pct_ns": measured * 1e9,
                             "delay_ns": (measured - commanded) * 1e9})
    edges = pd.DataFrame(rows)
    edges.to_csv(folder / "edge_timing.csv", index=False)
    table = edges.groupby(["edge", "ramp_ns"], sort=False)["delay_ns"].agg(["mean", "std", "count"]).round(2)
    print("\nMeasured minus commanded 50 % crossing (ns); + = later than commanded:")
    print(table.unstack("ramp_ns").to_string())
    summary = values.groupby("ramp_ns")[["Work", "U_charge", "P_rise_charge"]].agg(["mean", "std"])
    summary[("Work", "mean")] *= 1e12
    summary[("Work", "std")] *= 1e12
    print("\nWork (pJ), U_charge, P_rise_charge (C/m^2) per ramp:")
    print(summary.round(5).to_string())
    return edges


def show(folder: Path, base: ExperimentConfig, edges: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    names = [name for name in _edges(_config(base, RAMPS_S[0])) if edges[edges.edge == name]["measured_50pct_ns"].notna().any()]
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
    ramps = sorted(edges["ramp_ns"].unique())
    figure, axes = plt.subplots(2, len(names), figsize=(4.2 * len(names), 7.5), sharex="col")
    for column, name in enumerate(names):
        ax_v, ax_i = axes[0, column], axes[1, column]
        for ramp_ns, color in zip(ramps, colors):
            cfg = _config(base, ramp_ns * 1e-9)
            timing, w = pund_timing(cfg.waveform), cfg.waveform
            commanded = float(edges[(edges.edge == name) & (edges.ramp_ns == ramp_ns)]["commanded_50pct_ns"].iloc[0])
            cmd = pd.read_csv(folder / f"commanded_ramp{ramp_ns:g}ns.csv")
            cmd_t = cmd["time_s"].to_numpy() * 1e9
            if name == "next reset fall":
                cmd_t = cmd_t + timing.period_duration_s * 1e9
            ax_v.step(cmd_t, cmd["voltage_v"], where="post", color=color, linestyle=":", linewidth=1.2)
            for index, path in enumerate(sorted(folder.glob(f"trace_ramp{ramp_ns:g}ns_rep*.csv"))):
                trace = pd.read_csv(path)
                label = f"ramp {ramp_ns:g} ns" if index == 0 else None
                ax_v.plot(trace["time_s"] * 1e9, trace["voltage_measured_v"], color=color, linewidth=1.3, label=label)
                ax_i.plot(trace["time_s"] * 1e9, trace["current_a"] * 1e3, color=color, linewidth=1.0, label=label)
            ax_v.axvline(commanded, color=color, linewidth=0.8, alpha=0.6)
            # Analysis window edges near this edge (same color: this ramp's timing).
            for boundary in (timing.p_rise_start_s, timing.p_rise_start_s + w.rise_time_s, timing.u_rise_start_s,
                             timing.u_rise_start_s + w.u_rise_s):
                for axis in (ax_v, ax_i):
                    axis.axvline(boundary * 1e9, color=color, linestyle="--", linewidth=0.8, alpha=0.5)
        centre = float(edges[edges.edge == name]["commanded_50pct_ns"].mean())
        ax_v.set_xlim(centre - 120, centre + 160)
        ax_v.set(title=name, ylabel="Voltage at scope (V)" if column == 0 else None)
        ax_i.set(xlabel="Time from trigger (ns)", ylabel="Current (mA)" if column == 0 else None)
        for axis in (ax_v, ax_i):
            axis.grid(True, color="0.9")
    axes[0, 0].legend(fontsize=8, loc="best")
    figure.suptitle("Solid: measured (3 repeats). Dotted: commanded AWG samples. Thin solid line: commanded 50 % crossing.\n"
                    "Dashed: analysis window edges (P rise start/end, U rise start/end). Zoom with the toolbar.",
                    fontsize=9)
    figure.tight_layout()
    figure.savefig(folder / "ramp_timing.png", dpi=120)
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plot", type=Path, help="Folder of an earlier measurement: analyse and show it only")
    args = parser.parse_args()
    base = load_config()
    folder = args.plot if args.plot else measure(base)
    print(f"Data: {folder}")
    show(folder, base, analyse(folder, base))


if __name__ == "__main__":
    main()
