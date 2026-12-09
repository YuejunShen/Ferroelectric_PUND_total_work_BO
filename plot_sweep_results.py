r"""Sweep summary (tables and plots) of an existing sweep folder; see
total_work_bo/plots/sweep_summary.py for what is written. No hardware needed.

    python plot_sweep_results.py --sweep-folder "H:\Ferroelectric_BTO_optimization\20261130\rise_time_amplitude_scan_1547"
    python plot_sweep_results.py --sweep-folder ... --x amplitude_v --series rise_time_s
"""

import argparse
from pathlib import Path

from total_work_bo.plots.sweep_summary import SETTINGS, summarize_sweep

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sweep-folder", type=Path, required=True)
    parser.add_argument("--x", choices=SETTINGS, help="x axis (default: a swept numeric setting)")
    parser.add_argument("--series", choices=SETTINGS, help="one color/column per value (default: the other swept setting)")
    args = parser.parse_args()
    summarize_sweep(args.sweep_folder, args.x, args.series)
