"""Upload one period, capture it on the scope, and reduce it."""

from dataclasses import dataclass
import time

import numpy as np

from .analysis import on_p_rise, p_rise_work_and_charge, period_work, reset_charge, u_rise_charge
from .config import ExperimentConfig
from .leakage import load_curve
from .instruments import ArbGenerator, configured_scope, read_scope_channel
from .waveform import ArbWaveform, PundTiming, build_pund_waveform, build_reset_reference_waveform


@dataclass(frozen=True)
class Measurement:
    # Whole captured trace, t = 0 at the AWG trigger-out edge.
    time_s: np.ndarray
    current_a: np.ndarray  # scope's zero offset (InstrumentConfig.current_zero_offset_a) already subtracted
    # The voltage used for the work integrals: raw, or with the sense-resistor
    # IR drop removed (DeviceConfig.correct_voltage_for_sense_resistor). The
    # raw voltage and the IR drop are always kept, so the correction is auditable.
    voltage_v: np.ndarray
    voltage_measured_v: np.ndarray
    voltage_resistor_v: np.ndarray
    # P's rise window, RISE_TRACE_POINTS samples.
    rise_time_s: np.ndarray
    rise_voltage_v: np.ndarray
    rise_voltage_measured_v: np.ndarray
    rise_voltage_resistor_v: np.ndarray
    rise_current_a: np.ndarray  # I_P; only the scope's zero offset (current_zero_offset_a) subtracted
    # The scheme's measured quantities by history column (schemes.Scheme.measured).
    values: dict[str, float]
    # What BO asked for (Xopt's input) ...
    proposed_control_voltages_v: np.ndarray
    # ... and the measured rise voltage at the same knot times. They differ by
    # AWG quantization, edge filtering, cabling; with rise_basis="bernstein"
    # the proposed values are coefficients, not voltages at these times.
    measured_control_voltages_v: np.ndarray


def _trigger_time(time_s: np.ndarray, trigger_v: np.ndarray, level: float) -> float:
    """The AWG buffer restart: where the trigger-out first reaches level
    (linearly interpolated), or the trace's start if it starts there -- the
    scope triggers on this edge, so a capture spanning several periods must
    not skip to the next period's edge."""
    above = np.flatnonzero(trigger_v >= level)
    if above.size == 0:
        raise RuntimeError("Could not locate the trigger-out edge")
    i = int(above[0])
    if i == 0:
        return float(time_s[0])
    fraction = (level - trigger_v[i - 1]) / (trigger_v[i] - trigger_v[i - 1])
    return float(time_s[i - 1] + fraction * (time_s[i] - time_s[i - 1]))


def apply_rise_and_measure(control_voltages_v: np.ndarray, cfg: ExperimentConfig, *,
                           output_off_before_transfer: bool = False) -> Measurement:
    """One period of cfg.waveform.scheme with P's rise from the BO controls.
    output_off_before_transfer: switch the AWG off as soon as the scope has
    acquired, not after the (seconds-long) data transfer -- less time under
    voltage. Off by default so the BO runs keep their pulse history."""
    arb, timing = build_pund_waveform(control_voltages_v, cfg.waveform)
    return _measure(arb, timing, np.asarray(control_voltages_v, dtype=float).copy(), cfg,
                    output_off_before_transfer=output_off_before_transfer)


def apply_reset_reference_and_measure(cfg: ExperimentConfig) -> Measurement:
    """"cycle"'s reference period (P replaced by a positive reset). Its
    Period_work is twice the reset's dissipation; its Reset_charge is a full switch."""
    arb, timing = build_reset_reference_waveform(cfg.waveform)
    return _measure(arb, timing, np.full(2, cfg.waveform.amplitude_v), cfg)


def _measure(arb: ArbWaveform, timing: PundTiming, controls: np.ndarray, cfg: ExperimentConfig,
             output_off_before_transfer: bool = False) -> Measurement:
    periods = cfg.scope_capture_periods
    if periods < 1:
        raise ValueError("scope_capture_periods must be at least 1")
    if cfg.instruments.current_zero_offset_a is None or cfg.instruments.voltage_zero_offset_v is None:
        raise RuntimeError("Scope zero offsets not measured for this run (experiment.run_once measures them first)")
    cycle = cfg.waveform.scheme == "cycle"
    generator = ArbGenerator(cfg)
    generator.upload(arb)
    channels = cfg.instruments
    try:
        with configured_scope(cfg, (periods + cycle) * arb.duration_s) as scope:
            # Arm first; the AWG sync output marks the buffer restart (t = 0).
            scope.write(":DIGITIZE " + ",".join(
                f"CHANNEL{ch}" for ch in (channels.current_channel, channels.voltage_channel, channels.trigger_channel)))
            generator.output(True)
            time.sleep(cfg.output_on_wait_s)
            scope.query("*OPC?")
            if output_off_before_transfer:  # the scope holds the acquired record
                generator.output(False)
            time_i, raw_i = read_scope_channel(scope, channels.current_channel)
            time_v, raw_v = read_scope_channel(scope, channels.voltage_channel)
            time_trigger, trigger_v = read_scope_channel(scope, channels.trigger_channel)
    finally:
        generator.output(False)
    if not (time_i.size == time_v.size == time_trigger.size):
        raise RuntimeError("Scope returned unequal current, voltage and trigger lengths")

    current =raw_i * cfg.device.effective_current_gain_a_per_v - channels.current_zero_offset_a
    voltage_measured = raw_v * channels.voltage_scale_factor - channels.voltage_zero_offset_v
    voltage_resistor = current * cfg.device.current_sense_resistor_ohm
    voltage = voltage_measured - voltage_resistor if cfg.device.correct_voltage_for_sense_resistor else voltage_measured
    relative_time = time_i - _trigger_time(time_trigger, trigger_v, channels.trigger_level_v)

    rise_time_s, rise_voltage_v = on_p_rise(relative_time, voltage, timing, periods)
    _, rise_voltage_measured_v = on_p_rise(relative_time, voltage_measured, timing, periods)
    _, rise_voltage_resistor_v = on_p_rise(relative_time, voltage_resistor, timing, periods)
    _, rise_current_a = on_p_rise(relative_time, current, timing, periods)
    area = cfg.device.electrode_area_m2
    if cycle:
        values = {"Period_work": period_work(relative_time, voltage, current, timing, periods),
                  "Reset_charge": reset_charge(relative_time, current, timing, periods) / area}
    else:
        work_j, p_rise_charge = p_rise_work_and_charge(relative_time, voltage, current, timing, area, periods,
                                                       cfg.waveform.work_to_gap2_end)
        values = {"Work": work_j, "U_charge": u_rise_charge(relative_time, current, timing, periods) / area,
                  "P_rise_charge": p_rise_charge}
        if cfg.waveform.leakage_curve_file:
            leak = load_curve(cfg.waveform.leakage_curve_file)(voltage)
            work_leak, _ = p_rise_work_and_charge(relative_time, voltage, leak, timing, area, periods,
                                                  cfg.waveform.work_to_gap2_end)
            values.update(Work=work_j - work_leak, Work_total=work_j, Work_leak=work_leak)

    knot_times = np.linspace(0.0, cfg.waveform.rise_time_s, controls.size)
    return Measurement(
        time_s=relative_time, current_a=current, voltage_v=voltage,
        voltage_measured_v=voltage_measured, voltage_resistor_v=voltage_resistor,
        rise_time_s=rise_time_s, rise_voltage_v=rise_voltage_v,
        rise_voltage_measured_v=rise_voltage_measured_v, rise_voltage_resistor_v=rise_voltage_resistor_v,
        rise_current_a=rise_current_a, values=values, proposed_control_voltages_v=controls,
        measured_control_voltages_v=np.interp(knot_times, rise_time_s, rise_voltage_v),
    )
