"""Every figure of a sweep folder (list: plots/__init__.py), remade after each
run of a sweep (sweep.py) and from the command line:

    python -m total_work_bo.plots <sweep folder> [--no-landscape] [--refit]

During a sweep this runs as a separate below-normal-priority process, so the
next run starts at once; its output goes to <sweep folder>/post_processing.log.
If it is still busy when the next run ends, that run's update is skipped (the
one after it includes everything). After the last run it runs once more and
the sweep waits for it.
"""

import os
import subprocess
import sys
import traceback
from pathlib import Path

LOG_NAME = "post_processing.log"
_PROJECT_ROOT = Path(__file__).resolve().parents[2]  # where "python -m total_work_bo..." works


def make_all(folder, landscape: bool = True, refit: bool = False) -> None:
    """Every figure for folder; a failing part is reported, the rest still run."""
    from . import candidates, paper_figures, landscape as landscape_module
    from .sweep_summary import summarize_sweep

    folder = Path(folder)
    parts = [("sweep summary", lambda: summarize_sweep(folder)),
             ("paper figures", lambda: paper_figures.make(folder)),
             ("candidates (spread and shapes)", lambda: candidates.make(folder))]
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
    return [sys.executable, "-m", "total_work_bo.plots", str(folder)]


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
            process = subprocess.Popen(_command(folder), cwd=_PROJECT_ROOT, env=_environment(), stdout=log,
                                       stderr=subprocess.STDOUT,
                                       creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
    except OSError as exc:
        print(f"Figures: could not start the update ({exc})")
        return previous
    print(f"Figures: every sweep figure being remade in the background ({LOG_NAME}).")
    return process


def finish(folder, previous: subprocess.Popen | None = None) -> None:
    """End of a sweep: wait for a running update, then make everything once more (in the foreground)."""
    if previous is not None and previous.poll() is None:
        print("Figures: waiting for the running update ...")
        previous.wait()
    print("Figures: final update of every sweep figure ...")
    result = subprocess.run(_command(folder), cwd=_PROJECT_ROOT, env=_environment())
    if result.returncode:
        print(f"Figures: final update ended with code {result.returncode}")
