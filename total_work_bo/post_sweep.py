"""Old entry point of the sweep figures, now total_work_bo/plots/.

A sweep started before the move still runs "python -m total_work_bo.post_sweep
<folder>" after each run; this forwards it. Delete this file once no sweep
started before 2026-12-08 is running.
"""
from .plots.post_sweep import launch, finish, make_all  # noqa: F401

if __name__ == "__main__":
    import runpy

    runpy.run_module("total_work_bo.plots", run_name="__main__")
