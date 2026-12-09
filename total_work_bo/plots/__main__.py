"""python -m total_work_bo.plots <sweep folder> [--no-landscape] [--refit]: every sweep figure."""
import argparse
from pathlib import Path

from .post_sweep import make_all

parser = argparse.ArgumentParser(description="Remake every figure of a sweep folder (no hardware).")
parser.add_argument("sweep_folder", type=Path)
parser.add_argument("--no-landscape", action="store_true", help="skip the landscape (its GP fits are the slow part)")
parser.add_argument("--refit", action="store_true", help="landscape: fit every GP again")
args = parser.parse_args()
make_all(args.sweep_folder, landscape=not args.no_landscape, refit=args.refit)
