"""Every figure and plot table, made from saved files (no hardware).

    python -m total_work_bo.plots <sweep folder> [--no-landscape] [--refit]

Sweep figures (remade after every run of a sweep; post_sweep.py):
  sweep_summary.py  any sweep: sweep_all_runs.csv, sweep_best_per_setting.csv,
                    sweep_work_reduction, sweep_work_charge_absolute,
                    sweep_best_shapes_overlay / _normalized
  paper_figures.py  "pu" rise-time sweep: paper_fig1_summary, paper_fig2_traces
  candidates.py     "pu" rise-time sweep, the confirmed candidates of all repeats:
                    candidates_spread (how close W and U charge are) and
                    candidates_shapes (how different near-optimal shapes are)
  landscape.py      "pu" rise-time sweep: GP landscape in <sweep folder>/landscape/
Per run:
  video.py          bo_evolution_<timestamp>.mp4 (made at the end of each run)
Shared look: style.py. The live window during a run is ../control_panel.py.
"""
