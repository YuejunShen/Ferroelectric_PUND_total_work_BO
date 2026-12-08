"""One BO run with config.py's settings plus those last saved in settings_gui.py."""

from total_work_bo.experiment import run_once
from total_work_bo.settings_store import load_config

if __name__ == "__main__":
    run_once(load_config(), initial_warmup=True)
