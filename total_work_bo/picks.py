"""Protocols chosen by hand for a sweep: <sweep folder>/selected_protocols.csv with the
columns run_folder, candidate, note.

For a rise time where no confirmed candidate met the charge limit, the figures and tables
use the candidate listed here. Its meets_target stays False (hand_picked = True marks it),
and it is never used at a rise time where some run did meet the limit.
"""
from pathlib import Path

import pandas as pd

FILE_NAME = "selected_protocols.csv"


def hand_picks(sweep_folder) -> dict:
    """{run folder name: candidate number}; empty without a selected_protocols.csv."""
    path = Path(sweep_folder) / FILE_NAME
    if not path.exists():
        return {}
    table = pd.read_csv(path)
    return {str(run): int(candidate) for run, candidate in zip(table["run_folder"], table["candidate"])}


def used_runs(runs: pd.DataFrame, setting: str) -> pd.Series:
    """True for rows with a valid result: they meet the limit, or were picked by hand
    at a setting value where no row meets it."""
    meets = runs["meets_target"].astype(bool)
    if "hand_picked" not in runs:
        return meets
    return meets | (runs["hand_picked"].astype(bool) & ~meets.groupby(runs[setting]).transform("any"))
