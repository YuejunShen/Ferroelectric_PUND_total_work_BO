"""Evolution video of one run from its saved files. No hardware needed.

    python make_evolution_video.py --history <run folder>\bo_history_<timestamp>.csv
    python make_evolution_video.py --data-folder <folder>   # newest history in or below it
    python make_evolution_video.py                          # newest history under today's data folder
"""

import argparse
from pathlib import Path

from total_work_bo.config import ExperimentConfig
from total_work_bo.plots.video import default_output_path, latest_history, load_waveform_config, make_video

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--history", type=Path, help="bo_history_<timestamp>.csv")
    selection.add_argument("--data-folder", type=Path, help="Use the newest history in or below this folder")
    parser.add_argument("--output", type=Path, help="Video path (.mp4 or .gif; default next to the history)")
    parser.add_argument("--fps", type=int, default=6)
    args = parser.parse_args()
    history = (args.history or latest_history(args.data_folder or ExperimentConfig().data_mother_path)).resolve()
    output = make_video(history, (args.output or default_output_path(history)).resolve(),
                        load_waveform_config(history), args.fps)
    print(f"Evolution video saved to {output}")
