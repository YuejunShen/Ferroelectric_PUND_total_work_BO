"""Slim copy of the data folder, for making the figures on another computer.

Copies everything under the data folder except the bulky per-measurement
files, in the same folder layout, so the plotting scripts run unchanged on the
copy (there, set the environment variable BTO_DATA_ROOT to the copy's folder;
config.data_path moves the lab paths saved in the data under it):
  kept      bo_history, confirm_summary, run_config, zero offsets, warm-up
            tables, sweep CSVs, figure data, figures, logs (~150 MB in all)
  rise_*    only the confirmation phase's: candidates and their linear
            references (plots/candidates.py, paper_figures.py, sweep_summary.py)
  trace_*   --traces none (default); best-setting: the rank-1 candidate's
            repeats and the confirmation references of the runs the figures
            draw traces of (sweep_best_per_setting.csv's, and per rise time the
            lowest confirmed Work: paper_figures fig 2, si_traces,
            measurement_scheme); best: the same for every run; confirm:
            every confirmation-phase measurement
  left out  warm-up traces and rises, the other rise_/trace_ files, videos
            (--videos) and cached fits *.pkl (--caches; refitted when missing)
Every run also gets trace_times.csv, each measurement's trace-file time, which
si_bo_budget, si_bo_steps and si_design_choices use for elapsed time when the
traces themselves are not there (trace_times below).
Files already in the copy with the same size and time are skipped: run it
again after new sweeps and only what is new is copied.

python -m total_work_bo.slim_data <output folder> [sweep folder or name ...]
       [--traces none|best-setting|best|confirm] [--videos] [--caches] [--dry-run]
No sweep given: everything under the data folder (config.DATA_ROOT).
"""

import argparse
import csv
import os
import shutil
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_ROOT

TRACE_TIMES = "trace_times.csv"
CONFIRMATION_PHASES = ("confirmation", "confirmation reference")
SKIP_DIRS = {"control_code", "__pycache__", ".git"}


def trace_times(run: Path, trace_files) -> np.ndarray:
    """Modification times (s) of a run's trace files: the files themselves,
    else the trace_times.csv the slim copy has in their place."""
    names = [Path(str(p).replace("\\", "/")).name for p in trace_files]
    if all((run / n).exists() for n in names):
        return np.array([os.path.getmtime(run / n) for n in names])
    saved = pd.read_csv(run / TRACE_TIMES).set_index("trace_file")["mtime_s"]
    return saved.loc[names].to_numpy(dtype=float)


def _kind(name: str) -> str:
    if name.startswith(("warmup_trace_", "warmup_rise_")):
        return "warm-up traces"
    if name.startswith(("trace_", "resetref_")):
        return "traces"
    if name.startswith("rise_"):
        return "rises"
    if name.endswith(".mp4"):
        return "videos"
    if name.endswith(".pkl"):
        return "cached fits"
    return "summary"


def _run_selection(run: Path, history: Path, traces_mode: str, best_runs: set) -> tuple[set, set]:
    """(rise files, trace files) of this run to copy."""
    h = pd.read_csv(history)
    if "phase" not in h:
        return set(), set()
    confirm = h[h["phase"].isin(CONFIRMATION_PHASES)]
    rises = set(confirm["rise_file"].dropna())
    rows = confirm.iloc[:0]
    if traces_mode == "confirm":
        rows = confirm
    elif traces_mode == "best" or (traces_mode == "best-setting" and run.name in best_runs):
        summaries = sorted(run.glob("confirm_summary_*.csv"))
        if summaries:
            top = pd.read_csv(summaries[-1]).sort_values("rank").iloc[0]["candidate"]
            rows = confirm[(confirm["phase"] == "confirmation reference") | (confirm["candidate"] == top)]
    traces = set(rows["trace_file"].dropna())
    if "reset_ref_trace_file" in rows:
        traces |= {f for f in rows["reset_ref_trace_file"].dropna() if f}
    return rises, traces


@lru_cache(maxsize=None)
def _best_runs(sweep: Path) -> set:
    """Runs whose traces the figures draw: each sweep_best_per_setting.csv run
    (highest confirmed reduction) and, per rise time, the run with the lowest
    confirmed Work meeting the limit (paper_figures fig 2)."""
    runs = set()
    best = sweep / "sweep_best_per_setting.csv"
    if best.exists():
        runs |= set(pd.read_csv(best)["run_folder"])
    every = sweep / "sweep_all_runs.csv"
    if every.exists():
        d = pd.read_csv(every)
        if {"meets_target", "work_j", "rise_time_s"} <= set(d):
            ok = d[d["meets_target"].astype(bool)]
            runs |= set(ok.loc[ok.groupby("rise_time_s")["work_j"].idxmin(), "run_folder"])
    return runs


def _write_trace_times(run: Path, history: Path, out_run: Path) -> None:
    h = pd.read_csv(history, usecols=["trace_file"])
    rows = [(name, os.path.getmtime(run / name)) for name in h["trace_file"].dropna() if (run / name).exists()]
    out_run.mkdir(parents=True, exist_ok=True)
    with open(out_run / TRACE_TIMES, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["trace_file", "mtime_s"])
        writer.writerows(rows)


def _same(src: os.DirEntry, dest: Path) -> bool:
    try:
        d = dest.stat()
    except FileNotFoundError:
        return False
    s = src.stat()
    return d.st_size == s.st_size and abs(d.st_mtime - s.st_mtime) < 2


def _walk(top: Path, out: Path):
    """(directory, its file DirEntries) for top and every folder below it,
    skipping code folders and the output folder."""
    stack = [top]
    while stack:
        folder = stack.pop()
        files = []
        with os.scandir(folder) as entries:
            for e in entries:
                if e.is_dir(follow_symlinks=False):
                    path = Path(e.path)
                    if e.name not in SKIP_DIRS and path.resolve() != out:
                        stack.append(path)
                elif e.is_file(follow_symlinks=False):
                    files.append(e)
        yield folder, files


def _sweep_folders(names: list[str]) -> list[Path]:
    found = []
    for name in names:
        path = Path(name)
        if not path.is_absolute():
            path = next((p for p in DATA_ROOT.glob(f"*/{name}") if p.is_dir()), DATA_ROOT / name)
        if not path.is_dir():
            raise SystemExit(f"No sweep folder {name!r} under {DATA_ROOT}")
        found.append(path.resolve())
    return found


def export(out: Path, sweeps: list[str], traces_mode: str = "none", videos: bool = False,
           caches: bool = False, dry_run: bool = False) -> None:
    root = DATA_ROOT.resolve()
    out = out.resolve()
    if out == root or root in out.parents:
        raise SystemExit("Put the slim copy outside the data folder")
    tops = _sweep_folders(sweeps) if sweeps else [root]
    wanted = {"summary": True, "videos": videos, "cached fits": caches}
    # kind -> [files copied, bytes copied, files already there, bytes already there, files left out]
    stats = defaultdict(lambda: [0, 0, 0, 0, 0])

    def visit(folder: Path, files: list):
        names = {e.name for e in files}
        history = next((e for e in files if e.name.startswith("bo_history_") and e.name.endswith(".csv")), None)
        selected = set()
        if history is not None:
            best_runs = _best_runs(folder.parent)
            rises, traces = _run_selection(folder, Path(history.path), traces_mode, best_runs)
            selected = (rises | traces) & names
        dest_folder = out / folder.relative_to(root)
        for e in files:
            kind = _kind(e.name)
            keep = e.name in selected if kind in ("rises", "traces") else wanted.get(kind, False)
            if not keep:
                stats[kind][4] += 1
                continue
            dest = dest_folder / e.name
            size = e.stat().st_size
            if _same(e, dest):
                stats[kind][2] += 1
                stats[kind][3] += size
                continue
            stats[kind][0] += 1
            stats[kind][1] += size
            if not dry_run:
                dest_folder.mkdir(parents=True, exist_ok=True)
                shutil.copy2(e.path, dest)
        if history is not None and not dry_run:
            _write_trace_times(folder, Path(history.path), dest_folder)

    if sweeps:  # the data folder's own files (run log) come too
        with os.scandir(root) as entries:
            visit(root, [e for e in entries if e.is_file(follow_symlinks=False)])
    for top in tops:
        for folder, files in _walk(top, out):
            visit(folder, files)

    gb = 1024 ** 3
    print(f"{'(dry run) ' if dry_run else ''}{root} -> {out}")
    print(f"{'kind':16s}{'copied':>10s}{'GB':>9s}{'up to date':>12s}{'GB':>9s}{'left out':>10s}")
    for kind, (n, b, n_same, b_same, n_out) in sorted(stats.items()):
        print(f"{kind:16s}{n:10d}{b / gb:9.3f}{n_same:12d}{b_same / gb:9.3f}{n_out:10d}")
    total = sum(s[1] + s[3] for s in stats.values())
    print(f"Slim copy size: {total / gb:.2f} GB")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path, help="slim copy folder (outside the data folder)")
    parser.add_argument("sweeps", nargs="*", help="sweep folders or names (default: everything)")
    parser.add_argument("--traces", choices=("none", "best-setting", "best", "confirm"), default="none")
    parser.add_argument("--videos", action="store_true", help="also copy the bo_evolution videos")
    parser.add_argument("--caches", action="store_true", help="also copy cached fits (*.pkl)")
    parser.add_argument("--dry-run", action="store_true", help="only report what would be copied")
    args = parser.parse_args()
    export(args.out, args.sweeps, args.traces, args.videos, args.caches, args.dry_run)


if __name__ == "__main__":
    main()
