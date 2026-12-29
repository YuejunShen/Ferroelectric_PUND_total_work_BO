"""All settings of the total-work rise-shape optimization (frozen dataclasses)."""

import dataclasses
from dataclasses import dataclass, field
import datetime as dt
import os
import time
from pathlib import Path, PureWindowsPath

# Top data folder on the lab PC: one subfolder per day, plus the run log. Change here if the data drive changes.
LAB_DATA_ROOT = r"H:\Ferroelectric_BTO_optimization"
# The data folder used: the lab one, or BTO_DATA_ROOT if set (e.g. a slim copy on a laptop, see slim_data.py).
DATA_ROOT = Path(os.environ.get("BTO_DATA_ROOT") or LAB_DATA_ROOT)


def data_path(path) -> Path:
    """A path saved in the data (absolute, under LAB_DATA_ROOT), under DATA_ROOT instead."""
    text = str(path)
    if text.lower().startswith(LAB_DATA_ROOT.lower()):
        return DATA_ROOT.joinpath(*PureWindowsPath(text[len(LAB_DATA_ROOT):].lstrip("\\/")).parts)
    return Path(text)


@dataclass(frozen=True)
class InstrumentConfig:
    function_generator_address: str = "USB0::0x0957::0x2707::MY57301577::INSTR"
    oscilloscope_address: str = "USB0::0x0957::0x9005::MY50140103::INSTR"
    function_generator_timeout_ms: int = 100_000
    oscilloscope_timeout_ms: int = 100_000
    current_channel: int = 1
    voltage_channel: int = 2
    trigger_channel: int = 3
    voltage_scale_factor: float = 1.0
    current_scale_v_per_div: float = 0.02
    voltage_scale_v_per_div: float = 1
    current_offset_v: float = 0.0  # scope channel offset setting, not a correction
    # Scope zero offsets, subtracted from every trace. Measured at each run's
    # start (AWG on at 0 V); never set by hand.
    current_zero_offset_a: float | None = None
    voltage_zero_offset_v: float | None = None
    # Warn if a run's offsets differ from these by > 2 uA / 2 mV.
    expected_current_zero_offset_a: float = 6.0e-6
    expected_voltage_zero_offset_v: float = 5.0e-3
    voltage_offset_v: float = 0.0
    trigger_scale_v_per_div: float = 1.0
    trigger_offset_v: float = 0.0
    trigger_level_v: float = 0.5
    average_enabled: bool = True
    average_count: int = 256
    scope_time_step_s: float = 1e-9


@dataclass(frozen=True)
class DeviceConfig:
    device_name: str = "BTO_PLD219_2"
    electrode_area_m2: float = (20e-6) ** 2
    current_preamplifier_gain_a_per_v: float = 1.0 / 50.0
    use_current_amplifier: bool = False
    correct_voltage_for_sense_resistor: bool = True  # remove the IR drop from V
    current_sense_resistor_ohm: float = 50.0

    @property
    def effective_current_gain_a_per_v(self) -> float:
        return self.current_preamplifier_gain_a_per_v * (2.0 if self.use_current_amplifier else 1.0)


@dataclass(frozen=True)
class PUNDWaveformConfig:
    """One period (scheme, see schemes.py):
    "cycle": pre-baseline -> reset (-amplitude) -> gap1 -> P -> post-baseline
    "pu":    pre-baseline -> reset (-amplitude) -> gap1 -> P -> gap2 -> U -> post-baseline
    P = BO-shaped rise (rise_time_s), then p_flat_top_s at its end value (default
    0: no flat top), then down to 0.
    U = linear rise 0 -> amplitude (u_rise_s: u_rise_time_s, or rise_time_s with
    u_rise_follows_p) -> flat top (pulse_width_s) -> fall."""
    scheme: str = "pu"
    sample_rate_hz: float = 100e6
    arb_filter: str = "STEP"  # "STEP" (no overshoot, ~20 ns edges), "NORM", "OFF" (max 62.5 MSa/s)
    pulse_width_s: float = 2e-6  # U flat top
    reset_pulse_width_s: float = 4e-6  # reset flat top
    rise_time_s: float = 1e-6  # tau: P's shaped rise
    # P held at its rise's end value before falling (0 = no flat top, as in the BO
    # runs; run_relaxation_test.py sets 2 us to match the old trigger-sync PUND).
    p_flat_top_s: float = 0.0
    u_rise_time_s: float = 1e-6  # U's linear rise (and the U_charge window)
    u_rise_follows_p: bool = False  # True: U rises over rise_time_s (tau) instead; u_rise_time_s unused
    # Reset edges and P/U falls. U_charge depends on it: compare runs with the same value.
    other_ramp_time_s: float = 20e-9
    pre_baseline_s: float = 0.0
    post_baseline_s: float = 20e-9
    gap1_s: float = 20e-9  # reset -> P
    gap2_s: float = 20e-9  # "pu": P -> U
    work_to_gap2_end: bool = False  # "pu" Work window: False = P's rise; True = P's start to U's start
    # "pu": leakage_curve.csv (total_work_bo/leakage.py). Work then leaves out the leakage: integral(V * (I_P - I_leak(V)) dt). Empty: total work.
    leakage_curve_file: str = ""
    amplitude_v: float = 1.2  # U flat top (+), reset (-), end of the linear rise (+)
    rise_basis: str = "points"  # "points" (linear interpolation) or "bernstein" (polynomial)
    linear_minimum_voltage_v: float = 0.0  # start of the linear rise
    minimum_voltage_v: float = -1.2  # BO lower bound
    maximum_voltage_v: float = 1.3  # BO upper bound
    safety_max_voltage_v: float = 2.0  # hard ceiling, independent of the BO bounds
    maximum_arb_points: int = 1_000_000

    def __post_init__(self):
        if self.amplitude_v <= 0.0:
            raise ValueError("amplitude_v must be positive")
        if self.scheme not in ("pu", "cycle"):
            raise ValueError(f"scheme must be 'pu' or 'cycle', got {self.scheme!r}")
        if self.rise_basis not in ("points", "bernstein"):
            raise ValueError(f"Unknown rise_basis {self.rise_basis!r}")
        if self.work_to_gap2_end and self.scheme != "pu":
            raise ValueError("work_to_gap2_end needs scheme 'pu' (only it has gap2)")
        if self.leakage_curve_file and self.scheme != "pu":
            raise ValueError("leakage_curve_file needs scheme 'pu'")
        if self.p_flat_top_s < 0.0:
            raise ValueError("p_flat_top_s must not be negative")
        if self.other_ramp_time_s <= 0.0 or self.reset_pulse_width_s <= 0.0 or self.u_rise_time_s <= 0.0:
            raise ValueError("other_ramp_time_s, reset_pulse_width_s and u_rise_time_s must be positive")
        highest = max(self.amplitude_v, self.maximum_voltage_v)
        lowest = min(self.linear_minimum_voltage_v, self.minimum_voltage_v, -self.amplitude_v)
        if highest > self.safety_max_voltage_v or -lowest > self.safety_max_voltage_v:
            raise ValueError("linear/BO/reset/amplitude voltage exceeds safety_max_voltage_v")

    @property
    def u_rise_s(self) -> float:
        """U's rise time actually played (and its U_charge window)."""
        return self.rise_time_s if self.u_rise_follows_p else self.u_rise_time_s

    @classmethod
    def from_saved(cls, saved: dict) -> "PUNDWaveformConfig":
        """Rebuild from a run_config_*.json "waveform" entry (unknown keys
        dropped; older runs: "pu", U rise over rise_time_s)."""
        names = {f.name for f in dataclasses.fields(cls)}
        known = {key: value for key, value in saved.items() if key in names}
        if "rise_time_s" in known:
            known.setdefault("u_rise_time_s", known["rise_time_s"])
        return cls(**{"scheme": "pu", **known})


@dataclass(frozen=True)
class BOConfig:
    rise_points: int = 10  # BO controls describing P's rise
    linear_repeats: int = 10  # linear rises in the initial phase (the first reference)
    initial_random_measurements: int = 30
    random_design: str = "spread"  # "uniform" or "spread" (average voltages span the BO range)
    # Extra random shapes while no row is feasible; then the bound moves to the closest reached.
    max_extra_random_measurements: int = 300
    bo_steps: int = 250
    # Confirmation: re-measure the confirm_top best feasible protocols
    # confirm_repeats times each and rank by mean Work. 0 = skip.
    confirm_top: int = 5
    confirm_repeats: int = 5
    # Every candidate repeat follows its own linear reference; all confirmation
    # rows share one pooled reference: those plus this many of the last BO-phase ones.
    confirm_reference_pool: int = 10
    reference_interval: int = 10  # one linear rise per this many BO steps (drift correction; 0 = off)
    reference_window: int = 5  # linear rises averaged into each reference point
    # Feasible: "pu" U_charge <= reference * (1 + this); "cycle" Reset_charge >= reference * (1 - this).
    charge_relative_tolerance: float = 0.02
    # Only with waveform.leakage_curve_file: feasible shapes also leak at most this many times the linear rise's
    # leakage work. Subtracting a much larger leakage leaves its error behind, which BO would mistake for low work.
    leakage_work_limit: float = 1.1
    constraint_transform: str = "log_deficit"  # what the GP models: "linear" (NORM) or "log_deficit"
    constraint_log_offset: float = 0.01
    random_seed: int = field(default_factory=lambda: time.time_ns() % (2**32))
    n_restarts: int = 5
    max_iter: int = 100
    use_low_noise_prior: bool = True  # GP assumes near-noiseless data
    max_time_s: float | None = None  # None avoids Botorch's Windows threadpoolctl timeout wrapper

    def __post_init__(self):
        if self.rise_points < 2:
            raise ValueError("rise_points must be at least 2")
        if self.linear_repeats < 1:
            raise ValueError("linear_repeats must be at least 1")
        if self.random_design not in ("uniform", "spread"):
            raise ValueError(f"random_design must be 'uniform' or 'spread', got {self.random_design!r}")
        if self.max_extra_random_measurements < 0:
            raise ValueError("max_extra_random_measurements must be >= 0")
        if self.confirm_top < 0 or self.confirm_repeats < 1:
            raise ValueError("confirm_top must be >= 0 and confirm_repeats >= 1")
        if self.confirm_reference_pool < 0:
            raise ValueError("confirm_reference_pool must be >= 0")
        if self.charge_relative_tolerance < 0:  # "cycle" also needs < 1, see ExperimentConfig
            raise ValueError("charge_relative_tolerance must be >= 0")
        if self.leakage_work_limit <= 0:
            raise ValueError("leakage_work_limit must be positive")
        if self.constraint_transform not in ("linear", "log_deficit"):
            raise ValueError(f"constraint_transform must be 'linear' or 'log_deficit', got {self.constraint_transform!r}")
        if self.constraint_log_offset <= 0:
            raise ValueError("constraint_log_offset must be positive")
        if self.reference_interval < 0:
            raise ValueError("reference_interval must be >= 0 (0 = no drift correction)")
        if self.reference_window < 1:
            raise ValueError("reference_window must be at least 1")

    @property
    def reference_measurements(self) -> int:
        """Linear references interleaved into the BO phase (one after each full block)."""
        return self.bo_steps // self.reference_interval if self.reference_interval else 0

    @property
    def confirmation_references(self) -> int:
        """Linear references in the confirmation phase: one before every candidate repeat, plus a closing one."""
        return self.confirm_repeats * self.confirm_top + 1 if self.confirm_top else 0

    @property
    def confirmation_measurements(self) -> int:
        """Confirmation-phase measurements: candidate repeats plus their linear references."""
        return self.confirm_repeats * self.confirm_top + self.confirmation_references

    @property
    def total_measurements(self) -> int:
        return (self.linear_repeats + self.initial_random_measurements + self.bo_steps
                + self.reference_measurements)


@dataclass(frozen=True)
class ExperimentConfig:
    instruments: InstrumentConfig = field(default_factory=InstrumentConfig)
    waveform: PUNDWaveformConfig = field(default_factory=PUNDWaveformConfig)
    bo: BOConfig = field(default_factory=BOConfig)
    device: DeviceConfig = field(default_factory=DeviceConfig)
    run_timestamp: str = field(
        default_factory=lambda: dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    data_mother_path: Path = field(
        default_factory=lambda: DATA_ROOT / dt.datetime.now().strftime("%Y%m%d")
    )
    scope_capture_periods: int = 1  # AWG periods per capture
    output_on_wait_s: float = 0.05
    warmup_repeats: int = 150  # linear rises before each run
    initial_warmup_repeats: int = 500  # extra linear rises once per program launch
    zero_offset_captures: int = 10  # scope captures for the per-run zero offsets
    save_warmup: bool = True  # keep warm-up measurements in warmup/ (~1.2 MB each)
    enable_control_panel: bool = True
    # True: panel stays clickable (worker thread), but can crash Tk in long sweeps.
    responsive_control_panel: bool = False
    sweep_tag: str = ""  # set by run_parameter_sweep.py

    def __post_init__(self):
        # "pu" allows more: U_charge <= several x linear asks for partial switching (run_switching_cost.py).
        if self.waveform.scheme == "cycle" and self.bo.charge_relative_tolerance >= 1:
            raise ValueError("charge_relative_tolerance must be below 1 for the 'cycle' scheme")

    @property
    def output_directory(self) -> Path:
        time_of_day = self.run_timestamp.split("_")[1][:4]
        suffix = f"_{self.sweep_tag}" if self.sweep_tag else ""
        return self.data_mother_path / f"BO_total_work_{self.device.device_name}_{time_of_day}{suffix}"

    @property
    def history_file(self) -> Path:
        return self.output_directory / f"bo_history_{self.run_timestamp}.csv"
