"""One BO run with the settings in total_work_bo/config.py."""

from total_work_bo.config import ExperimentConfig
from total_work_bo.experiment import run_once

if __name__ == "__main__":
    run_once(ExperimentConfig(), initial_warmup=True)
