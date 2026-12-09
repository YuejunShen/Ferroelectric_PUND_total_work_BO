"""Grid sweep over ExperimentConfig fields (settings in run_parameter_sweep.py)."""

import dataclasses
import itertools
from pathlib import Path

import numpy as np

from .config import ExperimentConfig
from .settings_store import load_config
from .experiment import run_once
from .plots import post_sweep
from .plots.sweep_summary import summarize_sweep
from .waveform import build_pund_waveform, build_reset_reference_waveform, linear_controls


def _set_nested(cfg, dotted_path: str, value):
    """dataclasses.replace through a dotted path, e.g. "bo.rise_points"."""
    head, _, rest = dotted_path.partition(".")
    if not rest:
        return dataclasses.replace(cfg, **{head: value})
    return dataclasses.replace(cfg, **{head: _set_nested(getattr(cfg, head), rest, value)})


def _values(values) -> list:
    """A list, tuple or numpy array means "sweep over these"; anything else is one fixed value."""
    if isinstance(values, (list, tuple, np.ndarray)):
        return [value.item() if isinstance(value, np.generic) else value for value in values]
    return [values]


def _combinations(sweep: dict) -> list[dict]:
    """Cartesian product of the list-valued entries; fixed entries pass through."""
    return [dict(zip(sweep, combo)) for combo in itertools.product(*(_values(v) for v in sweep.values()))]


@dataclasses.dataclass(frozen=True)
class Sweep:
    settings: dict  # dotted config path -> value or list of values
    repeats: int
    folder: Path
    # Not None: each run's BO upper bound is amplitude_v + this (unless
    # "waveform.maximum_voltage_v" is in settings).
    bo_max_above_amplitude_v: float | None = None

    def _label(self, combo: dict, repeat: int) -> str:
        """Run-folder tag: the swept fields only (4 significant digits) and the repeat."""
        parts = [f"{path.split('.')[-1]}{value:.4g}" if isinstance(value, float) else f"{path.split('.')[-1]}{value}"
                 for path, value in combo.items() if len(_values(self.settings[path])) > 1]
        if self.repeats > 1:
            parts.append(f"rep{repeat}")
        return "_".join(parts)

    def build(self, combo: dict, repeat: int) -> ExperimentConfig:
        cfg = dataclasses.replace(load_config(), data_mother_path=self.folder)  # GUI settings, then SETTINGS
        for path, value in combo.items():
            cfg = _set_nested(cfg, path, value)
        if self.bo_max_above_amplitude_v is not None and "waveform.maximum_voltage_v" not in combo:
            cfg = _set_nested(cfg, "waveform.maximum_voltage_v", cfg.waveform.amplitude_v + self.bo_max_above_amplitude_v)
        return dataclasses.replace(cfg, sweep_tag=self._label(combo, repeat))

    def runs(self):
        """(cfg, combo, repeat) in run order. Repeats are the outer loop: the
        whole grid once, then again. Each cfg (and its run_timestamp) is
        created only when iterated, i.e. right before the run starts."""
        for repeat in range(1, self.repeats + 1):
            for combo in _combinations(self.settings):
                yield self.build(combo, repeat), combo, repeat

    def validate(self) -> None:
        """Build every setting's config and linear-rise waveform now, so an
        out-of-range value fails before the sweep instead of hours into it."""
        for combo in _combinations(self.settings):
            cfg = self.build(combo, repeat=1)
            build_pund_waveform(linear_controls(cfg.waveform, cfg.bo.rise_points), cfg.waveform)
            if cfg.waveform.scheme == "cycle":
                build_reset_reference_waveform(cfg.waveform)

    @property
    def total_runs(self) -> int:
        return len(_combinations(self.settings)) * self.repeats


def run_sweep(sweep: Sweep, start_run: int = 1, skip_runs: set[int] = frozenset()) -> None:
    """Every run of the sweep (from start_run on, minus skip_runs). After each
    run the sweep's figures (plots/post_sweep.py: every figure of the sweep)
    are remade in the background; after the last, once more in the foreground."""
    sweep.validate()
    print(f"Sweep: {sweep.total_runs} run(s) total. Output folder: {sweep.folder}")
    todo = [i for i in range(1, sweep.total_runs + 1) if i >= start_run and i not in skip_runs]
    first = True  # the first run actually started gets the start-of-program warm-up
    figures = None  # background figure update
    for index, (cfg, combo, repeat) in enumerate(sweep.runs(), start=1):
        if index not in todo:
            continue
        print(f"\n=== Run {index}/{sweep.total_runs}: {cfg.sweep_tag} ===")
        stopped = run_once(cfg, sweep_label=cfg.sweep_tag, sweep_overrides=combo, repeat_index=repeat,
                           block_on_finish=False, initial_warmup=first)
        first = False
        if stopped:
            print(f"\nStop requested during run {index}/{sweep.total_runs} -- ending the sweep.")
            break
        if index != todo[-1]:
            figures = post_sweep.launch(sweep.folder, figures)
    try:
        post_sweep.finish(sweep.folder, figures)
    except Exception as exc:
        print(f"\nCould not make the sweep figures ({exc}); summary only.")
        summarize_sweep(sweep.folder)
