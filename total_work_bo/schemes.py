"""The two pulse schemes (PUNDWaveformConfig.scheme): what each one measures,
which quantity the constraint is on, and the history columns it records.

"pu": reset -> P (arb rise, then down to 0) -> U (linear rise + flat top).
    Work = integral(V * I_P dt) over P's rise (switching + capacitive + leakage).
    Constraint: U_charge = integral(I_U dt) / area over U's rise
    <= linear-rise reference * (1 + charge_relative_tolerance)  (extra = P left unswitched).

"pu" with waveform.leakage_curve_file (leakage.py): the same, but Work =
    integral(V * (I_P - I_leak(V)) dt). Work_total = Work + Work_leak is what
    "pu" alone calls Work. Second constraint, against the subtraction's error:
    Work_leak <= linear-rise reference * BOConfig.leakage_work_limit.

"cycle": reset -> P (arb rise, then down to 0), nothing else, repeated. Each
    period ends in the state it started in, so the work over one period,
    integral(V * I dt), is all dissipated. The reset's share is measured with
    a symmetric reference period (P replaced by a positive reset; half its
    work), measured right before every linear rise.
    Work = period work - reset dissipation: the dissipation of the arb protocol.
    Constraint: Reset_charge = -integral(I dt) / area over the reset pulse
    >= full-switch reference * (1 - charge_relative_tolerance), the reference
    being the reset charge in the symmetric period (a guaranteed full switch).
"""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Scheme:
    # Scalar quantities apply_rise_and_measure returns (history columns).
    measured: tuple[str, ...]
    constraint: str  # the measured quantity the constraint is on
    upper: bool  # True: NORM <= 1 + tolerance; False: NORM >= 1 - tolerance
    target: str  # column: the constraint's reference value for each row
    limit: str  # column: target * (1 +/- tolerance)
    scale: str  # column: the value the constraint is normalized by (= target)
    history: tuple[str, ...]  # bo_history columns after V0..Vn, Measured_V0..Vn
    referenced: tuple[str, ...]  # history columns that move with the reference
    work_label: str
    constraint_label: str

    @property
    def norm(self) -> str:
        return f"{self.constraint}_NORM"

    @property
    def log(self) -> str:
        """Column the GP models with constraint_transform="log_deficit"."""
        return f"{self.constraint}_LOG"

    def feasible_text(self, tolerance: float) -> str:
        return f"{self.constraint} {'<=' if self.upper else '>='} reference * {self.limit_factor(tolerance):g}"

    def limit_factor(self, tolerance: float) -> float:
        return 1.0 + tolerance if self.upper else 1.0 - tolerance


_COMMON_TAIL = ("WORK_SCALE", "feasible", "phase", "phase_evaluation", "candidate")

SCHEMES = {
    "pu": Scheme(
        measured=("Work", "U_charge", "P_rise_charge"),
        constraint="U_charge", upper=True, target="U_target", limit="U_limit", scale="U_SCALE",
        history=("Work", "Work_NORM", "U_charge", "U_charge_NORM", "U_target", "U_limit",
                 "P_rise_charge", "U_SCALE", *_COMMON_TAIL),
        referenced=("Work_NORM", "U_charge_NORM", "U_target", "U_limit", "U_SCALE", "WORK_SCALE", "feasible"),
        work_label="Work = Integral V*I_P dt over P rise (J)",
        constraint_label="U charge, U rise (C/m^2)",
    ),
    "cycle": Scheme(
        measured=("Period_work", "Reset_charge"),
        constraint="Reset_charge", upper=False, target="Reset_charge_target", limit="Reset_charge_limit",
        scale="Reset_charge_SCALE",
        # Reset_ref_work / Reset_ref_charge: the symmetric reference period
        # measured right before a linear rise (blank on other rows); its
        # whole trace is reset_ref_trace_file.
        history=("Work", "Work_NORM", "Period_work", "Reset_dissipation", "Reset_charge", "Reset_charge_NORM",
                 "Reset_charge_target", "Reset_charge_limit", "Reset_ref_work", "Reset_ref_charge",
                 "reset_ref_trace_file", "Reset_charge_SCALE", *_COMMON_TAIL),
        referenced=("Work", "Work_NORM", "Reset_dissipation", "Reset_charge_NORM", "Reset_charge_target",
                    "Reset_charge_limit", "Reset_charge_SCALE", "WORK_SCALE", "feasible"),
        work_label="Work = period work - reset dissipation (J)",
        constraint_label="Reset charge (C/m^2)",
    ),
}

_pu = SCHEMES["pu"]
_PU_LEAKAGE = replace(
    _pu, measured=(*_pu.measured, "Work_total", "Work_leak"),
    history=(*_pu.history[:-len(_COMMON_TAIL)], "Work_total", "Work_leak", "Work_leak_NORM", *_COMMON_TAIL),
    referenced=(*_pu.referenced, "Work_leak_NORM"),
    work_label="Work = Integral V*(I_P - I_leak) dt over P rise (J)",
)


def scheme_of(waveform_cfg) -> Scheme:
    """The scheme of a PUNDWaveformConfig, with or without leakage subtraction."""
    return _PU_LEAKAGE if waveform_cfg.leakage_curve_file else SCHEMES[waveform_cfg.scheme]
