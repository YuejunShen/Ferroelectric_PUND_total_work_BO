"""Thin VISA drivers for the Agilent ARB generator and Infiniium scope."""

from contextlib import contextmanager

import numpy as np

from .config import ExperimentConfig
from .waveform import ArbWaveform, normalize_for_generator

try:
    import pyvisa
except ImportError:  # waveform/analysis/optimizer stay usable without lab drivers
    pyvisa = None


def _resource_manager():
    if pyvisa is None:
        raise RuntimeError("pyvisa is required to communicate with the instruments")
    return pyvisa.ResourceManager()


def _check_errors(fg, context: str) -> None:
    """Drain the AWG error queue; raise if anything was queued, so a rejected
    waveform or setting never runs silently on the device."""
    errors = []
    while True:
        response = fg.query("SYST:ERR?").strip()
        if int(response.split(",", 1)[0]) == 0:
            break
        errors.append(response)
    if errors:
        raise RuntimeError(f"AWG error after '{context}': {'; '.join(errors)}")


class ArbGenerator:
    # Name of the waveform in the 33511B's volatile memory (max 12 characters).
    ARB_NAME = "PUND_RISE"
    MINIMUM_ARB_POINTS = 8

    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg

    def upload(self, waveform: ArbWaveform) -> None:
        # True ARB mode (see Control_by_instrument/Keysight_33511B_ARB_PUND.py):
        # samples go up as binary float32 in [-1, 1] and play back point by
        # point at exactly waveform.sample_rate_hz, so the period is
        # voltage_v.size / sample_rate_hz with no resampling by the instrument.
        # Vpp and offset follow the complete waveform range. The plateau samples
        # are transformed by the same affine mapping, so they still decode to
        # -amplitude_v and amplitude_v for every BO rise protocol.
        normalized, vpp, offset = normalize_for_generator(waveform.voltage_v)
        if normalized.size < self.MINIMUM_ARB_POINTS:
            raise ValueError(f"ARB waveform needs at least {self.MINIMUM_ARB_POINTS} points")
        rm = _resource_manager()
        fg = rm.open_resource(self.cfg.instruments.function_generator_address)
        fg.timeout = self.cfg.instruments.function_generator_timeout_ms
        fg.write_termination = fg.read_termination = "\n"
        try:
            fg.write("*RST")
            fg.write("*CLS")
            fg.write("SOURCE:DATA:VOLATILE:CLEAR")
            _check_errors(fg, "SOURCE:DATA:VOLATILE:CLEAR")
            fg.write_binary_values(f"SOURCE:DATA:ARBITRARY {self.ARB_NAME},",
                                   normalized.astype(np.float32), datatype="f", is_big_endian=True)
            fg.write("*WAI")
            _check_errors(fg, f"SOURCE:DATA:ARBITRARY {self.ARB_NAME} (upload)")
            for command in (f"FUNC:ARB {self.ARB_NAME}",
                            "FUNC ARB",
                            # Filter before the sample rate: OFF lowers the maximum rate.
                            f"FUNC:ARB:FILT {self.cfg.waveform.arb_filter}",
                            f"FUNC:ARB:SRATE {waveform.sample_rate_hz:.12g}",
                            "OUTP:SYNC ON",
                            "VOLT:UNIT VPP",
                            f"VOLT {vpp:.12g}",
                            f"VOLT:OFFS {offset:.12g}"):
                fg.write(command)
                _check_errors(fg, command)
            fg.query("*OPC?")
        finally:
            fg.close()
            # ResourceManager instances may share one VISA session. Closing it
            # here can invalidate an oscilloscope acquisition running elsewhere.

    def output(self, enabled: bool) -> None:
        rm = _resource_manager()
        fg = rm.open_resource(self.cfg.instruments.function_generator_address)
        fg.timeout = self.cfg.instruments.function_generator_timeout_ms
        fg.write_termination = fg.read_termination = "\n"
        try:
            fg.write("OUTP ON" if enabled else "OUTP OFF")
            if not enabled:
                # Read the state back so "off" is confirmed by the instrument,
                # not just assumed from a write that may have been dropped.
                state = fg.query("OUTP?").strip()
                if state not in ("0", "OFF"):
                    raise RuntimeError(f"AWG output still on after OUTP OFF (OUTP? returned {state!r})")
        finally:
            fg.close()

    def output_enabled(self) -> bool:
        """Query (without changing) whether the AWG output is currently on."""
        rm = _resource_manager()
        fg = rm.open_resource(self.cfg.instruments.function_generator_address)
        fg.timeout = self.cfg.instruments.function_generator_timeout_ms
        fg.write_termination = fg.read_termination = "\n"
        try:
            return fg.query("OUTP?").strip() not in ("0", "OFF")
        finally:
            fg.close()


@contextmanager
def configured_scope(cfg: ExperimentConfig, capture_duration_s: float):
    rm = _resource_manager()
    scope = rm.open_resource(cfg.instruments.oscilloscope_address)
    scope.timeout = cfg.instruments.oscilloscope_timeout_ms
    scope.write_termination = scope.read_termination = "\n"
    points = int(round(capture_duration_s / cfg.instruments.scope_time_step_s)) + 1
    try:
        # Device clear first: a session cut off mid-transfer (a killed process)
        # leaves the scope's interface hung, and every write then times out.
        scope.clear()
        scope.write("*RST;*CLS")
        for channel in (cfg.instruments.current_channel, cfg.instruments.voltage_channel,
                        cfg.instruments.trigger_channel):
            scope.write(f":CHANNEL{channel}:DISPLAY ON")
        scope.write(f":CHANNEL{cfg.instruments.current_channel}:IMPEDANCE FIFTY")
        scope.write(f":CHANNEL{cfg.instruments.current_channel}:SCALE {cfg.instruments.current_scale_v_per_div}")
        scope.write(f":CHANNEL{cfg.instruments.voltage_channel}:SCALE {cfg.instruments.voltage_scale_v_per_div}")
        scope.write(f":CHANNEL{cfg.instruments.trigger_channel}:SCALE {cfg.instruments.trigger_scale_v_per_div}")
        scope.write(f":CHANNEL{cfg.instruments.current_channel}:OFFSET {cfg.instruments.current_offset_v}")
        scope.write(f":CHANNEL{cfg.instruments.voltage_channel}:OFFSET {cfg.instruments.voltage_offset_v}")
        scope.write(f":CHANNEL{cfg.instruments.trigger_channel}:OFFSET {cfg.instruments.trigger_offset_v}")
        scope.write(f":TIMEBASE:SCALE {capture_duration_s / 10.0}")
        scope.write(":TIMEBASE:REFERENCE LEFT")
        scope.write(":TIMEBASE:POSITION 0")
        scope.write(":WAVEFORM:FORMAT ASCII")
        scope.write(":ACQUIRE:SRATE:AUTO OFF")
        scope.write(f":ACQUIRE:SRATE {1.0 / cfg.instruments.scope_time_step_s}")
        scope.write(f":ACQUIRE:POINTS {points}")
        scope.write(f":WAVEFORM:POINTS {points}")
        scope.write(":ACQUIRE:MODE HRESOLUTION")
        if cfg.instruments.average_enabled:
            scope.write(":ACQUIRE:AVERAGE ON")
            scope.write(f":ACQUIRE:AVERAGE:COUNT {cfg.instruments.average_count}")
        else:
            scope.write(":ACQUIRE:AVERAGE OFF")
        scope.write(":TRIGGER:MODE EDGE")
        scope.write(f":TRIGGER:EDGE:SOURCE CHANNEL{cfg.instruments.trigger_channel}")
        scope.write(":TRIGGER:EDGE:SLOPE POSITIVE")
        scope.write(f":TRIGGER:LEVEL CHANNEL{cfg.instruments.trigger_channel},{cfg.instruments.trigger_level_v}")
        scope.write(":TRIGGER:SWEEP TRIGGERED")
        yield scope
    finally:
        try:
            scope.write(":RUN")
        except (pyvisa.errors.InvalidSession, pyvisa.errors.VisaIOError):
            # Never replace the actual acquisition error with a cleanup error.
            pass
        try:
            scope.close()
        except (pyvisa.errors.InvalidSession, pyvisa.errors.VisaIOError):
            pass
        finally:
            rm.close()


def read_scope_channel(scope, channel: int) -> tuple[np.ndarray, np.ndarray]:
    scope.write(f":WAVEFORM:SOURCE CHANNEL{channel}")
    scope.write(":WAVEFORM:FORMAT ASCII")
    dt = float(scope.query(":WAVEFORM:XINCREMENT?"))
    origin = float(scope.query(":WAVEFORM:XORIGIN?"))
    values = np.fromstring(scope.query(":WAVEFORM:DATA?").strip(), sep=",")
    return origin + np.arange(values.size) * dt, values


def measure_zero_offsets(cfg: ExperimentConfig, captures: int = 10, settle_s: float = 2.0,
                         capture_duration_s: float = 10e-6, verbose: bool = True) -> dict[str, float]:
    """The scope's DC offsets with the AWG on and playing 0 V (the device
    connected and driven as in a run, at 0 V), at the run's channel settings,
    triggered by the AWG sync like a run. Raw readings: the config's own zero
    offsets are not applied. The output is switched off afterwards. Returns
    current_zero_offset_a, current_std_a, voltage_zero_offset_v, voltage_std_v."""
    import time
    inst = cfg.instruments
    gain = cfg.device.effective_current_gain_a_per_v
    rate = cfg.waveform.sample_rate_hz
    generator = ArbGenerator(cfg)
    generator.upload(ArbWaveform(voltage_v=np.zeros(int(round(capture_duration_s * rate))), sample_rate_hz=rate))
    currents_a, voltages_v = [], []
    try:
        generator.output(True)
        time.sleep(settle_s)  # any relaxation current of the device dies out at 0 V
        with configured_scope(cfg, capture_duration_s) as scope:
            for k in range(captures):
                scope.write(":DIGITIZE " + ",".join(f"CHANNEL{ch}" for ch in (
                    inst.current_channel, inst.voltage_channel, inst.trigger_channel)))
                scope.query("*OPC?")
                _, raw_i = read_scope_channel(scope, inst.current_channel)
                _, raw_v = read_scope_channel(scope, inst.voltage_channel)
                currents_a.append(float(np.mean(raw_i)) * gain)
                voltages_v.append(float(np.mean(raw_v)) * inst.voltage_scale_factor)
                if verbose:
                    print(f"  offset capture {k + 1}/{captures}: I = {currents_a[-1] * 1e6:+.3f} uA, "
                          f"V = {voltages_v[-1] * 1e3:+.3f} mV")
    finally:
        generator.output(False)
    return {"current_zero_offset_a": float(np.mean(currents_a)),
            "current_std_a": float(np.std(currents_a, ddof=1)) if captures > 1 else 0.0,
            "voltage_zero_offset_v": float(np.mean(voltages_v)),
            "voltage_std_v": float(np.std(voltages_v, ddof=1)) if captures > 1 else 0.0}
