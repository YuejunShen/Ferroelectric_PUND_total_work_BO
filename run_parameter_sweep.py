"""Grid sweep: edit the settings below, then run this file.

SETTINGS maps a dotted ExperimentConfig path (e.g. "waveform.rise_time_s",
"bo.rise_points") to one value (fixed for every run) or a list/array of
values (swept). Every combination of the swept values runs REPEATS times,
repeats as the outer loop, each into its own run folder under SWEEP_FOLDER.
At the end the sweep summary tables and plots are written there
(total_work_bo/plots/sweep_summary.py, also runnable as plot_sweep_results.py).

python run_parameter_sweep.py --gui runs the sweep set in settings_gui.py's
Sweep tab instead (last_sweep.json); then the settings below are not used.
"""

import datetime as dt
import sys
from pathlib import Path

import numpy as np

from total_work_bo.config import ExperimentConfig
from total_work_bo.sweep import Sweep, run_sweep

SETTINGS = {
    "bo.rise_points": 8,
    "waveform.rise_basis": "bernstein",
    # Whole samples at 100 MSa/s (multiples of 10 ns), or the waveform is refused.
    "waveform.rise_time_s": np.round(np.logspace(np.log10(1e-6), np.log10(100e-6), num=10), 8),
    "waveform.amplitude_v": 1.2,
}
REPEATS = 5
# Each run's BO upper bound = amplitude_v + this (None: config.py's maximum_voltage_v).
BO_MAX_ABOVE_AMPLITUDE_V: float | None = 0.25
SWEEP_NAME = "total_work_rise_time_scan"
# Resume a stopped sweep: START_RUN = the "=== Run N/total ===" number to
# start at, RESUME_FOLDER = that sweep's folder. New sweep: 1 and None.
START_RUN = 1
RESUME_FOLDER: Path | None = None
# Run numbers to leave out (e.g. finished runs copied in from elsewhere). New sweep: set().
SKIP_RUNS: set[int] = set()
# <data_mother_path>\<SWEEP_NAME>_<HHMM>: two sweeps on one day stay apart.
SWEEP_FOLDER = RESUME_FOLDER or ExperimentConfig().data_mother_path / f"{SWEEP_NAME}_{dt.datetime.now():%H%M}"

if __name__ == "__main__":
    if "--gui" in sys.argv[1:]:  # the sweep from settings_gui.py's Sweep tab (last_sweep.json)
        from total_work_bo.sweep_spec import build, load_spec
        run_sweep(*build(load_spec()))
    else:
        run_sweep(Sweep(SETTINGS, REPEATS, SWEEP_FOLDER, BO_MAX_ABOVE_AMPLITUDE_V), START_RUN, SKIP_RUNS)
