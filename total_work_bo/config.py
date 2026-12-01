"""All settings of the total-work rise-shape optimization (frozen dataclasses)."""

import dataclasses
from dataclasses import dataclass, field
import datetime as dt
import time
from pathlib import Path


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
    current_offset_v: float = 0.0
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
    # True: subtract the sense-resistor IR drop from the measured voltage (used for Work).
    correct_voltage_for_sense_resistor: bool = True
    current_sense_resistor_ohm: float = 50.0

    @property
    def effective_current_gain_a_per_v(self) -> float:
        return self.current_preamplifier_gain_a_per_v * (2.0 if self.use_current_amplifier else 1.0)


@dataclass(frozen=True)
class PUNDWaveformConfig:
    """One period (scheme, see schemes.py):
    "cycle": pre-baseline -> reset (-amplitude) -> gap1 -> P -> post-baseline
    "pu":    pre-baseline -> reset (-amplitude) -> gap1 -> P -> gap2 -> U -> post-baseline
    P = BO-shaped rise (rise_time_s), then straight down to 0 (no flat top).
    U = linear rise 0 -> amplitude (rise_time_s) -> flat top (pulse_width_s) -> fall."""
    scheme: str = "cycle"
    sample_rate_hz: float = 100e6
    # AWG ARB filter (FUNC:ARB:FILT): "STEP" (33511B default, no overshoot, slowest
    # edges ~20 ns), "NORM" (fastest edges ~10 ns, some overshoot), "OFF" (no
    # filter, ~10 ns edges; the AWG then refuses sample_rate_hz above 62.5e6).
    arb_filter: str = "STEP"
    pulse_width_s: float = 2e-6  # "pu": U flat top (balances the negative reset; not analysed)
    reset_pulse_width_s: float = 4e-6  # reset flat top (and the positive reset of "cycle"'s reference)
    rise_time_s: float = 1e-6  # tau: P's shaped rise and U's linear rise
    other_ramp_time_s: float = 10e-9  # reset rise/fall and P/U falls
    # 0 V before the reset / after the last pulse. "cycle": the post-baseline
    # is the gap P -> next reset. The 20 ns gaps around "cycle"'s reset let
    # the AWG edges (~20 ns with the STEP filter) settle at 0 V, so the reset
    # charge picks up none of P's capacitive charge (~10 pF x the protocol's
    # start/end voltage, a few % of the switching charge). ("pu" runs used 2 us / 2 us.)
    pre_baseline_s: float = 0.0
    post_baseline_s: float = 20e-9
    gap1_s: float = 20e-9  # reset -> P
    gap2_s: float = 20e-9  # "pu": P -> U
    # One amplitude for the whole PUND: U's flat top (+), the reset pulse (-)
    # and the end of the linear rise (+). Must fully pole the device.
    amplitude_v: float = 1.2
    rise_basis: str = "points"  # "points" (linear interpolation) or "bernstein" (polynomial)
    linear_minimum_voltage_v: float = 0.0  # start of the linear rise
    minimum_voltage_v: float = -1.0  # BO lower bound
    maximum_voltage_v: float = 1.3  # BO upper bound
    safety_max_voltage_v: float = 2.0  # hard ceiling, independent of the BO search bounds
    maximum_arb_points: int = 1_000_000

    def __post_init__(self):
        if self.amplitude_v <= 0.0:
            raise ValueError("amplitude_v must be positive")
        if self.scheme not in ("pu", "cycle"):
            raise ValueError(f"scheme must be 'pu' or 'cycle', got {self.scheme!r}")
        if self.rise_basis not in ("points", "bernstein"):
            raise ValueError(f"Unknown rise_basis {self.rise_basis!r}")
        if self.other_ramp_time_s <= 0.0 or self.reset_pulse_width_s <= 0.0:
            raise ValueError("other_ramp_time_s and reset_pulse_width_s must be positive")
        highest = max(self.amplitude_v, self.maximum_voltage_v)
        lowest = min(self.linear_minimum_voltage_v, self.minimum_voltage_v, -self.amplitude_v)
        if highest > self.safety_max_voltage_v or -lowest > self.safety_max_voltage_v:
            raise ValueError("linear/BO/reset/amplitude voltage exceeds safety_max_voltage_v")

    @classmethod
    def from_saved(cls, saved: dict) -> "PUNDWaveformConfig":
        """Rebuild from a run_config_*.json "waveform" entry (unknown keys
        dropped; runs saved before "scheme" existed are "pu")."""
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{"scheme": "pu", **{key: value for key, value in saved.items() if key in names}})


@dataclass(frozen=True)
class BOConfig:
    rise_points: int = 10  # number of BO controls describing P's rise
    # Linear rises in the initial phase: the first measurement, the rest at
    # random among the random shapes. Their mean is the first reference.
    linear_repeats: int = 10
    initial_random_measurements: int = 30
    # "uniform": every control random in the BO range (average voltage clusters mid-range)
    # "spread":  random shapes whose average voltages span the whole BO range, more often high, in random order
    random_design: str = "spread"
    # While no row meets the constraint, Xopt cannot run constrained EI, so
    # extra random shapes are measured (on top of bo_steps), at most this
    # many; then the bound is moved to the closest value reached.
    max_extra_random_measurements: int = 300
    bo_steps: int = 250
    # After BO: re-measure the confirm_top lowest-Work distinct feasible
    # protocols confirm_repeats times each (one linear reference per round,
    # candidates shuffled) and rank them by mean Work -- a single noisy
    # minimum is biased low. Adds confirm_repeats * (confirm_top + 1) + 1
    # measurements. 0 = skip.
    confirm_top: int = 5
    confirm_repeats: int = 5
    # Drift correction: one extra linear rise after every this many BO steps
    # (on top of bo_steps); each row is normalized against the linear rises
    # around it. 0 = off (reference fixed by the initial linear rises).
    reference_interval: int = 10
    reference_window: int = 5  # linear rises averaged into each reference point (centered)
    # Feasible (BO constraint, "feasible" column, confirmation candidates and
    # ranking), see schemes.py:
    # "pu":    U_charge <= linear-rise reference * (1 + this). On BTO_PLD219_2
    #   (1 us, 1.2 V, U rise ~14 pC) U_charge spreads by ~1 % over a run, and
    #   1 % of the polarization left unswitched raises it by ~16 %; 0.02 allows
    #   ~0.3 %. The reference grows with rise_time_s (leakage), so the same
    #   fraction is a larger absolute allowance at long tau.
    # "cycle": Reset_charge >= full-switch reference * (1 - this). The reset
    #   charge (~200 pC switching + leakage over the reset's flat top) is
    #   larger, so 0.02 allows ~2-3 % of the switching unswitched; not yet
    #   checked on hardware -- the spread of Reset_charge_NORM over a run's
    #   linear rises shows the noise to set it against.
    charge_relative_tolerance: float = 0.02
    # What the GP models for the constraint (NORM = the constraint quantity
    # over its reference, ~1 when fully switched):
    # "linear": NORM itself.
    # "log_deficit": log(max(distance beyond 1 + c, c / 10)), c =
    #   constraint_log_offset ("pu": NORM - 1, "cycle": 1 - NORM) -- stretches
    #   the region near full switching, where feasible and infeasible differ by ~1 %.
    constraint_transform: str = "log_deficit"
    constraint_log_offset: float = 0.01
    random_seed: int = field(default_factory=lambda: time.time_ns() % (2**32))
    n_restarts: int = 5
    max_iter: int = 100
    use_low_noise_prior: bool = True  # True: GP assumes near-noiseless data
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
        if not 0 <= self.charge_relative_tolerance < 1:
            raise ValueError("charge_relative_tolerance must be in [0, 1)")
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
        default_factory=lambda: Path(r"D:\Ferroelectric_BTO_optimization") / dt.datetime.now().strftime("%Y%m%d")
    )
    # AWG periods averaged per measurement. "cycle" captures one period more:
    # its windows (whole period, reset pulse) cross the period boundary.
    scope_capture_periods: int = 1
    output_on_wait_s: float = 0.05
    warmup_repeats: int = 150  # linear rises before measuring, to settle the device
    # Extra linear rises once per program launch, before the first run's
    # warmup_repeats -- wakes up a device left undriven for days.
    initial_warmup_repeats: int = 500
    # True: keep every warm-up measurement (trace/rise CSVs + a table) in the
    # run folder's warmup/ subfolder, ~1.2 MB each.
    save_warmup: bool = True
    enable_control_panel: bool = True
    # True: measurements/BO steps run on a worker thread so the panel stays
    # clickable, but Tk then shares the process with a second thread
    # (tcl86t.dll crash in a long sweep). False: everything on the main
    # thread; "Stop safely" still works between measurements. Keep False
    # for long unattended sweeps.
    responsive_control_panel: bool = False
    sweep_tag: str = ""  # set by run_parameter_sweep.py

    @property
    def output_directory(self) -> Path:
        time_of_day = self.run_timestamp.split("_")[1][:4]
        suffix = f"_{self.sweep_tag}" if self.sweep_tag else ""
        return self.data_mother_path / f"BO_total_work_{self.device.device_name}_{time_of_day}{suffix}"

    @property
    def history_file(self) -> Path:
        return self.output_directory / f"bo_history_{self.run_timestamp}.csv"
