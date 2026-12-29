"""Xopt constrained Expected Improvement: minimize Work_NORM (the protocol's
Work over the linear rise's) subject to the scheme's charge constraint
(schemes.py): "pu" U_charge_NORM <= 1 + tolerance, "cycle"
Reset_charge_NORM >= 1 - tolerance. With waveform.leakage_curve_file, Work
leaves out the leakage and Work_leak_NORM <= leakage_work_limit is a second constraint."""

from contextlib import nullcontext
from dataclasses import dataclass, field
import sys

import numpy as np
import pandas as pd
from packaging.version import Version

from .config import BOConfig, PUNDWaveformConfig
from .schemes import scheme_of
from .waveform import linear_controls

try:
    import xopt
    from xopt.generators.bayesian import ExpectedImprovementGenerator
    from xopt.vocs import VOCS
except ImportError:
    xopt = None

if sys.platform == "win32" and xopt is not None:
    # BoTorch asks threadpoolctl to enumerate loaded BLAS DLLs before fitting;
    # that Windows call is intermittently unavailable on the lab PC. Only the
    # thread-count wrapper is disabled; the optimization is unchanged.
    import botorch.optim.utils.timeout as _botorch_timeout

    _botorch_timeout.threadpool_limits = lambda *args, **kwargs: nullcontext()

# "linear rise": initial phase; "linear reference": drift references in the
# BO phase; "confirmation reference": one before every candidate repeat.
LINEAR_PHASES = ("linear rise", "linear reference", "confirmation reference")
# The linear rises behind the initial and BO phases' rolling reference.
SEARCH_LINEAR_PHASES = ("linear rise", "linear reference")
# Re-measurements after BO (see BOConfig.confirm_top); not BO results themselves.
CONFIRMATION_PHASES = ("confirmation", "confirmation reference")


def _centered_mean(values, window):
    """Mean of the window values centered on each one, truncated at the ends."""
    half = window // 2
    return np.array([values[max(0, i - half):i - half + window].mean() for i in range(values.size)])


@dataclass
class BayesianRiseOptimizer:
    waveform_cfg: PUNDWaveformConfig
    bo_cfg: BOConfig
    data: pd.DataFrame = field(default_factory=pd.DataFrame, init=False)
    # BO's bound on the constraint's NORM: limit_factor(tolerance), moved by
    # _relax_constraint if no shape reaches it.
    norm_threshold: float | None = field(default=None, init=False)
    _generator: object | None = field(default=None, init=False, repr=False)
    _rng: np.random.Generator = field(init=False, repr=False)
    # random_design="spread": shuffled target average voltages, one per random shape.
    _spread_means_v: np.ndarray | None = field(default=None, init=False, repr=False)
    # True where an initial-phase evaluation is a linear rise: evaluation 0,
    # plus linear_repeats - 1 random slots among the random shapes.
    _linear_slots: np.ndarray = field(init=False, repr=False)
    # BO-phase evaluations measured as extra random shapes (no feasible row yet).
    _extra_random: set = field(default_factory=set, init=False, repr=False)
    _threshold_cap: float | None = field(default=None, init=False, repr=False)
    # (evaluation index, Work, constraint target, reset dissipation) of the
    # linear-rise reference; see _fit_reference.
    _reference: tuple | None = field(default=None, init=False, repr=False)
    # (Work, constraint target, reset dissipation) shared by every confirmation
    # row once a confirmation reference exists; see _fit_reference.
    _pooled: tuple | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if xopt is None:
            raise RuntimeError("Xopt is required: pip install xopt")
        if Version(xopt.__version__) < Version("3.2.1"):
            raise RuntimeError(f"Xopt {xopt.__version__} is unsupported; use .\\run_in_xopt_env.ps1")
        self.scheme = scheme_of(self.waveform_cfg)
        self._leakage = bool(self.waveform_cfg.leakage_curve_file)
        self._cycle = self.waveform_cfg.scheme == "cycle"
        self.limit_factor = self.scheme.limit_factor(self.bo_cfg.charge_relative_tolerance)
        self.input_names = [f"V{i}" for i in range(self.bo_cfg.rise_points)]
        self._rng = np.random.default_rng(self.bo_cfg.random_seed)
        n_initial = self.bo_cfg.linear_repeats + self.bo_cfg.initial_random_measurements
        self._linear_slots = np.zeros(n_initial, dtype=bool)
        self._linear_slots[0] = True
        later = self._rng.choice(np.arange(1, n_initial), self.bo_cfg.linear_repeats - 1, replace=False)
        self._linear_slots[later] = True

    # --- proposing -------------------------------------------------------

    def next_is_linear(self) -> bool:
        """True if the next main-loop measurement (propose()) is a linear rise."""
        count = len(self.data)
        if count < self._linear_slots.size:
            return bool(self._linear_slots[count])
        return self._is_reference(count)

    def propose(self) -> np.ndarray:
        count = len(self.data)
        low, high = self.waveform_cfg.minimum_voltage_v, self.waveform_cfg.maximum_voltage_v
        if self.next_is_linear():
            return self._linear_shape()
        if count < self._linear_slots.size:
            if self.bo_cfg.random_design == "spread":
                return self._spread_shape(int(np.count_nonzero(~self._linear_slots[:count])), low, high)
            return self._rng.uniform(low, high, self.bo_cfg.rise_points)
        if not self._has_feasible():
            # Constrained EI needs at least one feasible row; Xopt raises otherwise.
            if len(self._extra_random) >= self.bo_cfg.max_extra_random_measurements:
                self._relax_constraint()
                return self._generate()
            self._extra_random.add(count)
            print(f"No feasible point yet -- extra random measurement "
                  f"{len(self._extra_random)}/{self.bo_cfg.max_extra_random_measurements}")
            if self.bo_cfg.random_design == "spread":
                # Same level distribution as the spread design, denser toward high voltage.
                return self._shape_with_mean(low + (high - low) * np.sqrt(self._rng.uniform()), low, high)
            return self._rng.uniform(low, high, self.bo_cfg.rise_points)
        return self._generate()

    def _generate(self) -> np.ndarray:
        inputs = self._generator.generate(1)[0]
        return np.array([inputs[name] for name in self.input_names], dtype=float)

    def _linear_shape(self) -> np.ndarray:
        return linear_controls(self.waveform_cfg, self.bo_cfg.rise_points)

    def _is_reference(self, evaluation: int) -> bool:
        """A BO-phase evaluation that is a drift-reference linear rise (one
        after every reference_interval BO steps)."""
        interval = self.bo_cfg.reference_interval
        after_initial = evaluation - self._linear_slots.size
        return interval > 0 and after_initial >= 0 and (after_initial + 1) % (interval + 1) == 0

    def _spread_shape(self, index, low, high):
        """Random shape whose average voltage is the index-th of N levels
        across [low, high], denser toward high voltage, shuffled so slow drift
        is not correlated with voltage. Uniform random controls average out
        to ~mid-range in many dimensions; this instead shows the GP shapes
        from barely switching to fully switched."""
        n_random = self.bo_cfg.initial_random_measurements
        if self._spread_means_v is None:
            levels = low + (high - low) * np.sqrt((np.arange(n_random) + 0.5) / n_random)
            self._spread_means_v = self._rng.permutation(levels)
        return self._shape_with_mean(self._spread_means_v[index], low, high)

    def _shape_with_mean(self, target, low, high):
        """Random shape with average control exactly target: deviations are
        shrunk, never clipped, so it stays in bounds. For "bernstein" the
        control average is exactly the rise's time-average voltage."""
        deviation = self._rng.uniform(low, high, self.bo_cfg.rise_points)
        deviation -= deviation.mean()
        room_up = (high - target) / deviation.max() if deviation.max() > 0 else np.inf
        room_down = (target - low) / -deviation.min() if deviation.min() < 0 else np.inf
        # The clip only removes floating-point overshoot (~1e-16 V) at a bound.
        return np.clip(target + deviation * min(1.0, room_up, room_down), low, high)

    # --- the constraint and the Xopt generator -----------------------------

    def _meets(self, norm, threshold):
        """NORM on the feasible side of threshold (the scheme's direction)."""
        return norm <= threshold if self.scheme.upper else norm >= threshold

    def _log_distance(self, norm):
        """log(max(d + c, c / 10)), d = how far NORM is beyond 1 in the
        infeasible direction ("pu" NORM - 1, "cycle" 1 - NORM): increasing
        toward infeasible, stretched near full switching, flat once comfortably feasible."""
        c = self.bo_cfg.constraint_log_offset
        distance = np.asarray(norm, dtype=float) - 1.0
        return np.log(np.maximum((distance if self.scheme.upper else -distance) + c, c / 10.0))

    def _make_generator(self):
        variables = {name: [self.waveform_cfg.minimum_voltage_v, self.waveform_cfg.maximum_voltage_v]
                     for name in self.input_names}
        if self.bo_cfg.constraint_transform == "log_deficit":
            constraint = {self.scheme.log: ["LESS_THAN", float(self._log_distance(self.norm_threshold))]}
        else:
            constraint = {self.scheme.norm: ["LESS_THAN" if self.scheme.upper else "GREATER_THAN",
                                             self.norm_threshold]}
        if self._leakage:
            constraint["Work_leak_LOG"] = ["LESS_THAN", float(self._log_leak(self.bo_cfg.leakage_work_limit))]
        vocs = VOCS(variables=variables, objectives={"Work_NORM": "MINIMIZE"},
                    constraints=constraint, observables=["Work", self.scheme.constraint])
        generator = ExpectedImprovementGenerator(vocs=vocs)
        generator.gp_constructor.use_low_noise_prior = self.bo_cfg.use_low_noise_prior
        generator.numerical_optimizer.n_restarts = self.bo_cfg.n_restarts
        generator.numerical_optimizer.max_iter = self.bo_cfg.max_iter
        generator.numerical_optimizer.max_time = self.bo_cfg.max_time_s
        generator.add_data(self.data)
        self._generator = generator

    def _has_feasible(self) -> bool:
        return bool((self._meets(self.data[self.scheme.norm], self.norm_threshold) & self._leaks_little(self.data)).any())

    def _leaks_little(self, data: pd.DataFrame):
        """Leakage work within leakage_work_limit (always, without leakage subtraction)."""
        return data["Work_leak_NORM"] <= self.bo_cfg.leakage_work_limit if self._leakage else True

    @staticmethod
    def _log_leak(norm):
        """What the GP models for the leakage constraint: Work_leak_NORM spans several decades."""
        return np.log(np.maximum(np.asarray(norm, dtype=float), 0.0) + 0.01)

    def _relax_constraint(self):
        """No shape met the bound even after the extra random shapes: move it
        to the closest NORM reached, so constrained EI can run."""
        searched = self.data[~self.data["phase"].isin(LINEAR_PHASES + CONFIRMATION_PHASES)][self.scheme.norm]
        self._threshold_cap = float(searched.min() if self.scheme.upper else searched.max())
        self.norm_threshold = self._capped(self.norm_threshold)
        print(f"No shape met the BO bound after {len(self._extra_random)} extra random shapes -- moving it to "
              f"the closest reached, {self.scheme.norm} {'<=' if self.scheme.upper else '>='} {self.norm_threshold:.5f}")
        self._make_generator()

    def _capped(self, threshold: float) -> float:
        if self._threshold_cap is None:
            return threshold
        return max(threshold, self._threshold_cap) if self.scheme.upper else min(threshold, self._threshold_cap)

    # --- recording measurements --------------------------------------------

    def observe(self, protocol, values: dict) -> dict:
        """Record one measurement of the run; returns its history row. values:
        the scheme's measured quantities ("cycle" linear rises also
        Reset_ref_work and Reset_ref_charge, from the reference period measured
        just before). The GP is fit against the proposed controls."""
        protocol = np.asarray(protocol, dtype=float)
        if protocol.shape != (self.bo_cfg.rise_points,):
            raise ValueError("Proposed control count does not match Xopt")
        n_initial = self._linear_slots.size
        evaluation = len(self.data)
        if evaluation < n_initial and self._linear_slots[evaluation]:
            phase = "linear rise"
            phase_evaluation = int(np.count_nonzero(self._linear_slots[:evaluation]))
        elif evaluation < n_initial:
            phase = "random initial"
            phase_evaluation = int(np.count_nonzero(~self._linear_slots[:evaluation])) + 1
        else:
            if self._is_reference(evaluation):
                phase = "linear reference"
            elif evaluation in self._extra_random:
                phase = "random initial"
            else:
                phase = "BO optimization"
            phase_evaluation = int(np.count_nonzero(self.data["phase"] == phase)) + 1
        self._append(protocol, values, phase, phase_evaluation)
        if evaluation == n_initial - 1 or phase == "linear reference":
            # Initial phase over, or the drift reference moved: a fresh
            # generator gets every (re)normalized row.
            self._make_generator()
        elif evaluation >= n_initial:
            self._generator.add_data(self.data.loc[[evaluation]])
        return self.data.loc[evaluation].to_dict()

    def _append(self, protocol, values, phase, phase_evaluation, candidate=None):
        needed = set(self.scheme.measured)
        if self._cycle and phase in LINEAR_PHASES:
            needed |= {"Reset_ref_work", "Reset_ref_charge"}
        if missing := needed - set(values):
            raise ValueError(f"{phase} row lacks {sorted(missing)}")
        row = dict(zip(self.input_names, protocol))
        row.update({name: float(values[name]) for name in needed})
        row.update({"phase": phase, "phase_evaluation": phase_evaluation, "candidate": candidate})
        self.data = pd.concat([self.data, pd.DataFrame([row], index=[len(self.data)])])
        if phase in LINEAR_PHASES:
            self._fit_reference()
        # A new linear rise moves the reference of earlier rows too.
        self.data = self._normalized(self.data)

    @property
    def extra_random_measurements(self) -> int:
        """Extra random shapes measured so far (on top of BOConfig.total_measurements)."""
        return len(self._extra_random)

    # --- linear-rise reference ---------------------------------------------

    def _fit_reference(self):
        """Linear-rise Work, constraint target and ("cycle") reset dissipation
        as functions of evaluation index.
        "pu": Work and U_charge of the linear rises.
        "cycle": reset dissipation = half the reference period's work; Work =
        the linear rise's period work minus it; target = the reference
        period's reset charge (full switch).
        reference_interval = 0: the mean of every linear rise so far.
        Otherwise a centered mean of reference_window consecutive linear
        rises, interpolated between them and held flat after the newest, so
        each row is compared with the device as it was when measured.
        Confirmation rows instead share one pooled reference: the mean of every
        confirmation reference and the last confirm_reference_pool BO-phase
        linear rises, so no single reference's noise moves a candidate's ratio."""
        linear = self.data[self.data["phase"].isin(SEARCH_LINEAR_PHASES)]
        work, target, reset = self._reference_values(linear)
        confirm = self.data[self.data["phase"] == "confirmation reference"]
        self._pooled = None
        if not confirm.empty:
            pool = self.bo_cfg.confirm_reference_pool
            pooled = pd.concat([linear.tail(pool) if pool else linear.iloc[:0], confirm])
            self._pooled = tuple(float(values.mean()) for values in self._reference_values(pooled))
        if self.bo_cfg.reference_interval == 0:
            evaluations = np.zeros(1)
            work, target, reset = (np.array([values.mean()]) for values in (work, target, reset))
        else:
            evaluations = linear.index.to_numpy(dtype=float)
            work, target, reset = (_centered_mean(values, self.bo_cfg.reference_window)
                                   for values in (work, target, reset))
        self._reference = (evaluations, work, target, reset)
        self.norm_threshold = self._capped(self.limit_factor)

    def _reference_values(self, linear: pd.DataFrame) -> tuple:
        """(Work, constraint target, reset dissipation) of linear-rise rows.
        "pu": Work and U_charge (and Work_leak in the third place, with leakage
        subtraction). "cycle": reset dissipation = half the
        reference period's work; Work = period work minus it; target = the
        reference period's reset charge."""
        if self._cycle:
            reset = linear["Reset_ref_work"].to_numpy(dtype=float) / 2.0
            return (linear["Period_work"].to_numpy(dtype=float) - reset,
                    linear["Reset_ref_charge"].to_numpy(dtype=float), reset)
        work = linear["Work"].to_numpy(dtype=float)
        third = linear["Work_leak"].to_numpy(dtype=float) if self._leakage else np.zeros_like(work)
        return work, linear["U_charge"].to_numpy(dtype=float), third

    def _normalized(self, data: pd.DataFrame) -> pd.DataFrame:
        """data with Work ("cycle": period work - reset dissipation) and the
        constraint normalized against each row's own reference. "feasible"
        uses the tolerance itself; BO's bound only differs once moved by _relax_constraint."""
        evaluations, work_reference, target_reference, reset_reference = self._reference
        at = data.index.to_numpy(dtype=float)
        work_target = np.interp(at, evaluations, work_reference)
        target = np.interp(at, evaluations, target_reference)
        reset = np.interp(at, evaluations, reset_reference)
        if self._pooled is not None:
            confirming = data["phase"].isin(CONFIRMATION_PHASES).to_numpy()
            work_target[confirming], target[confirming], reset[confirming] = self._pooled
        if self._cycle:
            data = data.assign(Reset_dissipation=reset, Work=data["Period_work"].to_numpy(dtype=float) - reset)
        work_scale = np.where(work_target != 0.0, np.abs(work_target), 1.0)
        scale = np.where(target != 0.0, np.abs(target), 1.0)
        norm = data[self.scheme.constraint].to_numpy(dtype=float) / scale
        s = self.scheme
        if self._leakage:  # "reset" holds the linear rise's Work_leak
            leak = data["Work_leak"].to_numpy(dtype=float) / reset
            data = data.assign(Work_leak_NORM=leak, Work_leak_LOG=self._log_leak(leak))
        return data.assign(**{
            "Work_NORM": data["Work"].to_numpy(dtype=float) / work_scale,
            s.norm: norm, s.target: target, s.limit: target * self.limit_factor,
            s.log: self._log_distance(norm), s.scale: scale, "WORK_SCALE": work_scale,
            "feasible": self._meets(norm, self.limit_factor) & np.asarray(self._leaks_little(data)),
        })

    # --- confirmation ------------------------------------------------------

    def confirmation_candidates(self) -> pd.DataFrame:
        """Up to confirm_top distinct feasible protocols (linear rises
        excluded), lowest Work first, numbered 1, 2, ... in "candidate", with
        the row each came from in "source_evaluation"."""
        rows = self.data[~self.data["phase"].isin(LINEAR_PHASES + CONFIRMATION_PHASES)]
        rows = rows[rows["feasible"].astype(bool)].sort_values("Work_NORM").assign(
            selected_by=self.scheme.feasible_text(self.bo_cfg.charge_relative_tolerance))
        rows = rows[~rows[self.input_names].round(6).duplicated()].head(self.bo_cfg.confirm_top)
        return rows.assign(source_evaluation=rows.index,
                           candidate=np.arange(1, len(rows) + 1)).reset_index(drop=True)

    def confirmation_plan(self, candidates: pd.DataFrame) -> list:
        """(protocol, candidate number or None for a linear rise) in measuring
        order: confirm_repeats rounds of every candidate in a freshly shuffled
        order (so neither drift nor the previous pulse favors one), each right
        after its own linear rise (so references and candidates alternate and
        see the same drift and pulse history), then a closing linear rise."""
        protocols = candidates[self.input_names].to_numpy(dtype=float)
        plan = []
        for _ in range(self.bo_cfg.confirm_repeats):
            for index in self._rng.permutation(len(candidates)):
                plan.append((self._linear_shape(), None))
                plan.append((protocols[index], int(candidates["candidate"].iloc[index])))
        plan.append((self._linear_shape(), None))
        return plan

    def observe_confirmation(self, protocol, values: dict, candidate: int | None) -> dict:
        """Record one confirmation measurement (candidate None: its linear
        reference). The BO generator is not updated any more."""
        phase = "confirmation reference" if candidate is None else "confirmation"
        phase_evaluation = int(np.count_nonzero(self.data["phase"] == phase)) + 1
        self._append(np.asarray(protocol, dtype=float), values, phase, phase_evaluation, candidate)
        return self.data.iloc[-1].to_dict()

    def confirmation_summary(self, candidates: pd.DataFrame) -> pd.DataFrame:
        """One row per candidate: its BO measurement next to the mean and
        spread of its repeats, ranked by mean Work_NORM -- those whose mean
        constraint NORM is within the limit first. Call after the last
        measurement (rows are renormalized against the final reference)."""
        norm = self.scheme.norm
        repeats = self.data[self.data["phase"] == "confirmation"]
        repeats = repeats.assign(candidate=repeats["candidate"].astype(int))
        source = self.data.loc[candidates["source_evaluation"]]
        summary = candidates[["candidate", "source_evaluation", "selected_by", *self.input_names]].assign(
            bo_Work_NORM=source["Work_NORM"].to_numpy(), **{f"bo_{norm}": source[norm].to_numpy()})
        grouped = repeats.groupby("candidate")
        stats = pd.DataFrame({
            "n": grouped.size(),
            "Work_NORM_mean": grouped["Work_NORM"].mean(),
            "Work_NORM_std": grouped["Work_NORM"].std(),
            f"{norm}_mean": grouped[norm].mean(),
            f"{norm}_std": grouped[norm].std(),
            "feasible_fraction": grouped["feasible"].mean(),
        })
        summary = summary.join(stats, on="candidate")
        summary["Work_NORM_sem"] = summary["Work_NORM_std"] / np.sqrt(summary["n"])
        summary["work_reduction_pct"] = 100.0 * (1.0 - summary["Work_NORM_mean"])
        summary[f"{norm}_limit"] = self.limit_factor
        summary["meets_target"] = self._meets(summary[f"{norm}_mean"], self.limit_factor)
        summary = summary.sort_values(["meets_target", "Work_NORM_mean"], ascending=[False, True])
        return summary.assign(rank=np.arange(1, len(summary) + 1)).reset_index(drop=True)
