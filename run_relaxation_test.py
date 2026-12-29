"""Relaxation test ("pu" scheme, no BO): the PUND charges vs the gaps, at
several amplitudes. Edit the settings below, then run this file. It drives
the AWG and the scope: never start it while a BO run or sweep is running.

Starts from config.py plus last_settings.json (settings_gui.py), like every
launcher. gap1 (reset -> P) and gap2 (P -> U) are always set to the same
value. Each of ROUNDS rounds steps through every amplitude in AMPLITUDES_V in
turn (reset, end of P's linear rise and U's flat top together, as
waveform.amplitude_v) -- 1.0, 1.2, ... 2.0 V, then 1.0, 1.2, ... again -- so
slow drift is spread over all amplitudes instead of mapping onto the
amplitude axis. Each amplitude block: a linear warm-up at that amplitude
(WARMUP_REPEATS, plus initial_warmup_repeats in the very first block; at the
settings' own gaps, saved to warmup/ if save_warmup), then every gap in GAPS_S
once, in a new random order each time (so drift doesn't map onto the gap axis
either). Each gap is rounded to whole AWG samples (the analysis windows use
the nominal times).

Quantities, per measurement (analysis.py; all C/m^2):
    U_charge      = integral(I_U dt) / area over U's rise: capacitive + whatever
                    relaxed back during gap2 and is switched again by U
    P_rise_charge = integral(I_P dt) / area over P's rise: capacitive + switching
                    (grows with gap1 if the reset state relaxes during it)
    delta_P       = P_rise_charge - U_charge: the switched polarization still
                    there when U comes, as in the old setup's integral(I1 - I2).
                    The capacitive parts cancel only when U rises like P
                    (u_rise_s == rise_time_s); a warning is printed otherwise.

Scope range (total_work_bo/scope_range.py), per amplitude: the voltage
channel puts +/-amplitude at 3 of the 4 divisions; the current channel is
ranged once (first round) so the whole trace's largest |current| -- the
reset's edge spike, several times P's peak, so P and U are never zoomed into
a clipped reset -- sits at ~3 divisions, and kept for the later rounds, so all gaps of
one amplitude share one scale. A measurement that clips anyway is repeated at
a larger scale, which that amplitude then keeps. The zero offsets are measured
at the start of every block. current_scale_v_per_div / peak_divisions are logged.
Writes relaxation_log_<timestamp>.csv (one row per measurement), the
trace/rise CSVs, relaxation_delta_p_vs_gap_{logx,logy,loglog}.png and
relaxation_charges_vs_gap.png (mean +/- std over rounds, one curve per
amplitude). Replot an existing log:

    python run_relaxation_test.py --replot H:\\...\\relaxation_log_<timestamp>.csv

Measure other amplitudes than AMPLITUDES_V (everything else unchanged):

    python run_relaxation_test.py --amplitudes 0.9 1.1 1.3
"""

import argparse
import csv
import dataclasses
import datetime as dt
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter, LogLocator, NullFormatter

from total_work_bo.config import ExperimentConfig
from total_work_bo.instruments import ArbGenerator
from total_work_bo.measurement import apply_rise_and_measure
from total_work_bo.scope_range import (ACCEPT_DIVISIONS, CLIP_DIVISIONS, ZeroOffsets, current_peak_divisions,
                                       next_current_scale, voltage_scale, with_scales)
from total_work_bo.settings_store import load_config
from total_work_bo.stop_window import StopRequested, StopWindow
from total_work_bo.storage import _write_traces, save_run_config, save_warmup_measurement
from total_work_bo.sweep_spec import MEASURE_BASE_S, MEASURE_PER_PERIOD_US_S, OFFSETS_S
from total_work_bo.waveform import build_pund_waveform, linear_controls, pund_timing

# gap1 = gap2 values to test. Upper limit: the whole waveform must fit in
# maximum_arb_points at sample_rate_hz (1e6 points at 100 MSa/s = 10 ms). The
# scope captures at scope_time_step_s (1 ns: 2e6 points, ~200 MB of trace CSV
# for a 1 ms gap).
GAPS_S = np.logspace(np.log10(10e-9), np.log10(1e-3), num=20)
ROUNDS = 3
# Amplitudes to scan, in this order within every round (each block: warm-up + all gaps once).
AMPLITUDES_V: list[float] = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
# Linear rises before each amplitude block (None: config's warmup_repeats).
WARMUP_REPEATS: int | None = None
# Rise applied in every measurement: None = the linear rise (to each
# amplitude), or a list of rise_points controls (e.g. a confirmed best
# protocol's V0..Vn, in the settings' rise_basis), applied unchanged at every amplitude.
PROTOCOL_V: list[float] | None = None
TEST_NAME = "relaxation_test"
# Pulse timing of the old trigger-sync run_relaxation_test.py (its config.py),
# applied over the settings' waveform for this test only (the BO settings are
# untouched): P and U flat tops 2 us, reset flat top 4 us, 10 ns edges, 2 us
# baselines. {} = the settings' own (BO) pulse.
WAVEFORM_OVERRIDES: dict[str, float] = {"p_flat_top_s": 2e-6, "pulse_width_s": 2e-6, "reset_pulse_width_s": 4e-6,
                                        "other_ramp_time_s": 10e-9, "pre_baseline_s": 2e-6, "post_baseline_s": 2e-6}
# Hard ceiling on |V| for the whole test, below the settings' safety_max_voltage_v
# if that is higher: every waveform above it is refused before it is played.
MAX_VOLTAGE_V = 2.0


def _apply(controls: np.ndarray, cfg: ExperimentConfig):
    """One measurement; the AWG goes off as soon as the scope has acquired
    (not after the data transfer), to keep the time under voltage short."""
    return apply_rise_and_measure(controls, cfg, output_off_before_transfer=True)


def _with(cfg: ExperimentConfig, amplitude_v: float, gap_s: float | None = None) -> ExperimentConfig:
    """cfg at this amplitude and (unless None) with gap1 = gap2 = gap_s."""
    gaps = {} if gap_s is None else {"gap1_s": gap_s, "gap2_s": gap_s}
    return dataclasses.replace(cfg, waveform=dataclasses.replace(cfg.waveform, amplitude_v=amplitude_v, **gaps))


def _linear(cfg: ExperimentConfig) -> np.ndarray:
    return linear_controls(cfg.waveform, cfg.bo.rise_points)


def _protocol(cfg: ExperimentConfig) -> np.ndarray:
    return _linear(cfg) if PROTOCOL_V is None else np.asarray(PROTOCOL_V, dtype=float)


def _seconds(cfg: ExperimentConfig) -> float:
    """Expected wall time of one measurement (sweep_spec.py's timing model)."""
    return MEASURE_BASE_S + MEASURE_PER_PERIOD_US_S * pund_timing(cfg.waveform).period_duration_s * 1e6


def _range_current(cfg: ExperimentConfig, shortest_gap_s: float, current_v_per_div: float,
                   voltage_v_per_div: float) -> float:
    """Current V/div for this amplitude (scope_range.py): until the larger
    whole-trace peak (the reset's edge spike, not P or U) of the warm-up
    period and of the measured protocol at the shortest gap -- where P starts
    right on the reset's falling edge -- sits in ACCEPT_DIVISIONS, so every
    gap of the amplitude fits one scale from the start."""
    for _ in range(6):
        peaks = []
        for gaps in ({}, {"gap_s": shortest_gap_s}):
            trial = with_scales(_with(cfg, cfg.waveform.amplitude_v, **gaps), current_v_per_div, voltage_v_per_div)
            controls = _protocol(trial) if gaps else _linear(trial)
            peaks.append(current_peak_divisions(trial, _apply(controls, trial).current_a))
        peak = max(peaks)
        new = next_current_scale(current_v_per_div, peak)
        print(f"  current range: peak {peaks[0]:.2f} (warm-up) / {peaks[1]:.2f} (shortest gap) div at "
              f"{current_v_per_div:g} V/div"
              + ("" if new is None else f" -> {new:g} V/div"))
        if new is None:
            break
        current_v_per_div = new
    return current_v_per_div


def run_relaxation(cfg: ExperimentConfig) -> Path:
    if cfg.waveform.scheme != "pu":
        raise ValueError("The relaxation test needs scheme 'pu' (it has gap2 and U)")
    if max(AMPLITUDES_V) > MAX_VOLTAGE_V:
        raise ValueError(f"An amplitude exceeds MAX_VOLTAGE_V = {MAX_VOLTAGE_V} V")
    cfg = dataclasses.replace(cfg, waveform=dataclasses.replace(
        cfg.waveform, safety_max_voltage_v=min(cfg.waveform.safety_max_voltage_v, MAX_VOLTAGE_V),
        **WAVEFORM_OVERRIDES))
    if WAVEFORM_OVERRIDES:
        print(f"Waveform for this test: {WAVEFORM_OVERRIDES}")
    if not np.isclose(cfg.waveform.u_rise_s, cfg.waveform.rise_time_s):
        print(f"WARNING: U rises over {cfg.waveform.u_rise_s * 1e6:g} us but P over "
              f"{cfg.waveform.rise_time_s * 1e6:g} us: delta_P keeps a capacitive offset.")
    sample_rate = cfg.waveform.sample_rate_hz
    gaps = sorted({round(gap * sample_rate) / sample_rate for gap in GAPS_S})
    warmup_repeats = cfg.warmup_repeats if WARMUP_REPEATS is None else WARMUP_REPEATS
    seconds = 0.0
    for amplitude in AMPLITUDES_V:  # fail now, not hours in, on a bad amplitude or too long a waveform
        at_amplitude = _with(cfg, amplitude)
        build_pund_waveform(_linear(at_amplitude), at_amplitude.waveform)
        seconds += warmup_repeats * _seconds(at_amplitude) + OFFSETS_S
        for gap in gaps:
            at_gap = _with(cfg, amplitude, gap)
            build_pund_waveform(_protocol(at_amplitude), at_gap.waveform)
            seconds += _seconds(at_gap)
    seconds = ROUNDS * seconds + cfg.initial_warmup_repeats * _seconds(_with(cfg, AMPLITUDES_V[0]))
    save_run_config(cfg)
    log_path = cfg.output_directory / f"relaxation_log_{cfg.run_timestamp}.csv"
    print(f"Relaxation test: amplitudes {AMPLITUDES_V} V, gap1 = gap2 = "
          f"{[f'{gap * 1e9:g} ns' for gap in gaps]}, {ROUNDS} round(s), {warmup_repeats} warm-up rises per block. "
          f"Expected ~{seconds / 3600:.1f} h. Log: {log_path}")
    rng = np.random.default_rng(cfg.bo.random_seed)
    zero = ZeroOffsets(cfg, cfg.output_directory / f"zero_offsets_{cfg.run_timestamp}.json")
    current_scales: dict[float, float] = {}  # amplitude -> current V/div, kept over the rounds
    last_scale = cfg.instruments.current_scale_v_per_div  # first guess for the next amplitude's ranging
    warmup = 0  # numbers the warm-up files across all amplitudes
    stop_window = StopWindow("Relaxation test")
    try:
        with log_path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["amplitude_v", "round", "gap_s", "logged_at", "Work", "U_charge", "P_rise_charge",
                             "delta_P", "current_scale_v_per_div", "voltage_scale_v_per_div", "peak_divisions",
                             "trace_file", "rise_file"])
            for round_index in range(1, ROUNDS + 1):
                for amplitude in AMPLITUDES_V:
                    print(f"\nRound {round_index}/{ROUNDS}, {amplitude:g} V:")
                    base = _with(cfg, amplitude)
                    volts = voltage_scale(amplitude)
                    if amplitude not in current_scales:
                        current_scales[amplitude] = _range_current(base, gaps[0], last_scale, volts)
                        stop_window.check()
                    last_scale = current_scales[amplitude]
                    # Fresh zero offsets every block: they follow the scales and drift over hours.
                    offsets = zero.get(current_scales[amplitude], volts, fresh=True)
                    at_amplitude = with_scales(base, current_scales[amplitude], volts, offsets)
                    # The very first block also gets the start-of-program warm-up.
                    repeats = warmup_repeats + (cfg.initial_warmup_repeats if warmup == 0 else 0)
                    for repeat in range(1, repeats + 1):
                        measurement = _apply(_linear(at_amplitude), at_amplitude)
                        warmup += 1
                        if cfg.save_warmup:
                            save_warmup_measurement(measurement, warmup, at_amplitude)
                        if repeat % 25 == 0 or repeat == repeats:
                            print(f"  warm-up {repeat}/{repeats}: U_charge={measurement.values['U_charge']:.6g} C/m^2")
                        stop_window.check()
                    for gap in rng.permutation(gaps):
                        at_gap = with_scales(_with(cfg, amplitude, gap), current_scales[amplitude], volts, offsets)
                        measurement = _apply(_protocol(at_amplitude), at_gap)
                        peak = current_peak_divisions(at_gap, measurement.current_a)
                        # Clipped (e.g. P's start adding to the reset's edge at the shortest gaps): wider,
                        # and once the true peak is known, back to TARGET_DIVISIONS for it. The amplitude
                        # keeps the new scale, so its gaps still share one scale from here on.
                        widened = False
                        for _ in range(6):
                            if not (peak >= CLIP_DIVISIONS or (widened and peak < ACCEPT_DIVISIONS[0])):
                                break
                            new = next_current_scale(current_scales[amplitude], peak)
                            if new is None:
                                print(f"  WARNING: peak {peak:.2f} div at the end of the allowed V/div range")
                                break
                            print(f"  {'clipped' if peak >= CLIP_DIVISIONS else 'peak low after widening'} "
                                  f"({peak:.2f} div) -> {new:g} V/div, measuring again")
                            widened = widened or peak >= CLIP_DIVISIONS
                            current_scales[amplitude] = new
                            offsets = zero.get(new, volts, fresh=True)
                            at_amplitude = with_scales(base, new, volts, offsets)
                            at_gap = with_scales(_with(cfg, amplitude, gap), new, volts, offsets)
                            measurement = _apply(_protocol(at_amplitude), at_gap)
                            peak = current_peak_divisions(at_gap, measurement.current_a)
                        values = measurement.values
                        delta_p = values["P_rise_charge"] - values["U_charge"]
                        trace_path, rise_path = _write_traces(
                            measurement, cfg.output_directory,
                            f"{cfg.run_timestamp}_amp{amplitude:g}V_gap{gap * 1e9:.0f}ns_round{round_index:02d}")
                        writer.writerow([amplitude, round_index, gap, dt.datetime.now().isoformat(timespec="seconds"),
                                         values["Work"], values["U_charge"], values["P_rise_charge"], delta_p,
                                         current_scales[amplitude], volts, peak, trace_path.name, rise_path.name])
                        handle.flush()
                        print(f"  gap {gap * 1e9:g} ns: U_charge={values['U_charge']:.6g}, "
                              f"P_rise_charge={values['P_rise_charge']:.6g}, delta_P={delta_p:.6g} C/m^2, "
                              f"Work={values['Work']:.6g} J, peak {peak:.2f} div")
                        stop_window.check()
    except StopRequested:
        print("Stop requested -- ended cleanly after the last measurement.")
    except KeyboardInterrupt:
        print("\nRelaxation test stopped by user (Ctrl+C).")
    finally:
        stop_window.close()
        ArbGenerator(cfg).output(False)
        print("AWG output confirmed off.")
    return log_path


# Axis versions of the delta_P plot: (log x?, log y?, title note). Written as
# relaxation_delta_p_vs_gap_<name>.png. A straight line means, in logx: a
# logarithmic decay; logy: an exponential decay; loglog: a power law.
PLOT_SCALES = {"logx": (True, False, "log gap, linear ΔP"),
               "logy": (False, True, "linear gap, log ΔP"),
               "loglog": (True, True, "log gap, log ΔP")}


def _amplitude_colors(amplitudes) -> dict:
    """One blue, light (lowest amplitude) to dark (highest): amplitude is an ordered magnitude."""
    shades = matplotlib.colormaps["Blues"](np.linspace(0.45, 1.0, len(amplitudes)))
    return dict(zip(amplitudes, shades))


def _curves(axis, log: pd.DataFrame, column: str) -> None:
    """column vs gap: mean +/- std over rounds, one curve per amplitude."""
    amplitudes = sorted(log["amplitude_v"].unique())
    colors = _amplitude_colors(amplitudes)
    for amplitude in amplitudes:
        subset = log[log["amplitude_v"] == amplitude]
        stats = subset.groupby("gap_s")[column].agg(["mean", "std"]).reset_index()
        axis.errorbar(stats["gap_s"] * 1e6, stats["mean"], yerr=stats["std"].fillna(0.0), color=colors[amplitude],
                      marker="o", markersize=6, linewidth=1.5, capsize=3,
                      label=f"{amplitude:g} V ({subset['round'].nunique()} rounds)")
    axis.grid(True, which="both", alpha=0.3)


def plot_delta_p(log_path: Path, scale: str = "logx") -> Path:
    """delta_P vs gap with the axes of PLOT_SCALES[scale]."""
    log_x, log_y, note = PLOT_SCALES[scale]
    log = pd.read_csv(log_path)
    figure, axis = plt.subplots(figsize=(9, 5))
    _curves(axis, log, "delta_P")
    if log_y:
        # delta_P spans less than a decade: plain-number ticks at 1, 1.5, 2, ... x 10^n.
        axis.set_yscale("log")
        axis.yaxis.set_major_locator(LogLocator(subs=(1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)))
        axis.yaxis.set_major_formatter(FormatStrFormatter("%.3g"))
        axis.yaxis.set_minor_formatter(NullFormatter())
    if log_x:
        axis.set_xscale("log")
    axis.set(xlabel="Gap reset→P = P→U (µs)", ylabel="ΔP = P − U = ∫(I_P − I_U)dt / area (C/m²)",
             title=f"PUND relaxation: ΔP vs gap ({note})")
    axis.legend(title="Amplitude, mean ± std", loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=9)
    figure.tight_layout()
    output_path = log_path.with_name(f"relaxation_delta_p_vs_gap_{scale}.png")
    figure.savefig(output_path, dpi=200)
    plt.close(figure)
    return output_path


def plot_charges(log_path: Path) -> Path:
    """U_charge and P_rise_charge vs gap (log x), side by side."""
    log = pd.read_csv(log_path)
    figure, axes = plt.subplots(1, 2, figsize=(13.5, 5))
    for axis, column, label in ((axes[0], "U_charge", "U_charge = ∫I_U dt / area over U's rise (C/m²)"),
                                (axes[1], "P_rise_charge", "P_rise_charge = ∫I_P dt / area over P's rise (C/m²)")):
        _curves(axis, log, column)
        axis.set_xscale("log")
        axis.set(xlabel="Gap reset→P = P→U (µs)", ylabel=label)
    axes[0].set_title("U: relaxed back during gap2 (+ capacitive)")
    axes[1].set_title("P: switched by P's rise (+ capacitive)")
    axes[1].legend(title="Amplitude, mean ± std", loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=9)
    figure.tight_layout()
    output_path = log_path.with_name("relaxation_charges_vs_gap.png")
    figure.savefig(output_path, dpi=200)
    plt.close(figure)
    return output_path


def plot_all(log_path: Path) -> None:
    for scale in PLOT_SCALES:
        print(f"Plot ({scale}): {plot_delta_p(log_path, scale)}")
    print(f"Plot (charges): {plot_charges(log_path)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replot", type=Path, help="existing relaxation_log_*.csv to plot (no measurement)")
    parser.add_argument("--amplitudes", type=float, nargs="+", metavar="V", help="amplitudes instead of AMPLITUDES_V")
    args = parser.parse_args()
    if args.amplitudes:
        if min(args.amplitudes) <= 0:
            parser.error("amplitudes must be positive")
        AMPLITUDES_V[:] = args.amplitudes
    if args.replot:
        plot_all(args.replot)
        return
    cfg = load_config()
    cfg = dataclasses.replace(cfg, data_mother_path=cfg.data_mother_path / TEST_NAME, sweep_tag="relaxation")
    log_path = run_relaxation(cfg)
    if log_path.exists():
        plot_all(log_path)


if __name__ == "__main__":
    main()
