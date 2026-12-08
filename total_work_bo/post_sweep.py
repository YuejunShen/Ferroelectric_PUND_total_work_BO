"""Every figure of a sweep folder, remade after each run of the sweep (sweep.py):

- the sweep summary (sweep_summary.py): sweep_*.png and tables
- the paper figures (paper_figures.py): paper_fig1_summary, paper_fig2_traces
- the protocol landscape (landscape.py): <sweep folder>/landscape/

    python -m total_work_bo.post_sweep <sweep folder> [--no-landscape] [--refit]

During a sweep this runs as a separate below-normal-priority process, so the
next run starts at once; its output goes to <sweep folder>/post_processing.log.
If it is still busy when the next run ends, that run's update is skipped (the
one after it includes everything). After the last run it runs once more and
the sweep waits for it. The paper figures and the landscape need a "pu" sweep
over rise time only; for other sweeps only the summary is made.
"""

import argparse
import os
import subprocess
import sys
import traceback
from pathlib import Path

LOG_NAME = "post_processing.log"
_PACKAGE_ROOT = Path(__file__).resolve().parent.parent  # where "python -m total_work_bo..." works


def make_all(folder, landscape: bool = True, refit: bool = False) -> None:
    """Summary, paper figures and landscape for folder; a failing part is reported, the rest still run."""
    from . import paper_figures, landscape as landscape_module
    from .sweep_summary import summarize_sweep

    folder = Path(folder)
    parts = [("sweep summary", lambda: summarize_sweep(folder)),
             ("paper figures", lambda: paper_figures.make(folder))]
    if landscape:
        parts.append(("landscape", lambda: landscape_module.make(folder, refit)))
    for name, part in parts:
        print(f"\n--- {name} ---", flush=True)
        try:
            part()
        except Exception:
            print(f"{name} failed:")
            traceback.print_exc()


def _command(folder) -> list[str]:
    return [sys.executable, "-m", "total_work_bo.post_sweep", str(folder)]


def _environment() -> dict:
    return dict(os.environ, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")


def launch(folder, previous: subprocess.Popen | None = None) -> subprocess.Popen | None:
    """Start make_all(folder) in the background; returns the process. While the
    previous one is still running nothing new starts (returns previous)."""
    if previous is not None and previous.poll() is None:
        print("Figures: the previous update is still running -- the next run's update will include this run.")
        return previous
    try:
        with open(Path(folder) / LOG_NAME, "w", encoding="utf-8") as log:
            process = subprocess.Popen(_command(folder), cwd=_PACKAGE_ROOT, env=_environment(), stdout=log,
                                       stderr=subprocess.STDOUT,
                                       creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
    except OSError as exc:
        print(f"Figures: could not start the update ({exc})")
        return previous
    print(f"Figures: summary, paper figures and landscape being remade in the background ({LOG_NAME}).")
    return process


def finish(folder, previous: subprocess.Popen | None = None) -> None:
    """End of a sweep: wait for a running update, then make everything once more (in the foreground)."""
    if previous is not None and previous.poll() is None:
        print("Figures: waiting for the running update ...")
        previous.wait()
    print("Figures: final update (summary, paper figures, landscape) ...")
    result = subprocess.run(_command(folder), cwd=_PACKAGE_ROOT, env=_environment())
    if result.returncode:
        print(f"Figures: final update ended with code {result.returncode}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Remake every figure of a sweep folder.")
    parser.add_argument("sweep_folder", type=Path)
    parser.add_argument("--no-landscape", action="store_true", help="skip the landscape (its GP fits are the slow part)")
    parser.add_argument("--refit", action="store_true", help="landscape: fit every GP again")
    args = parser.parse_args()
    make_all(args.sweep_folder, landscape=not args.no_landscape, refit=args.refit)
