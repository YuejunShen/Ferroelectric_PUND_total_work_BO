"""Settings window: key in any config value and the sweep, save, and start a run or sweep.

    python settings_gui.py

Opens with the values saved last time (last_settings.json, last_sweep.json;
config.py's defaults for everything never changed). Changed fields are shown
in bold. "Save" checks the values (the same checks a run makes) before
writing them. The Sweep tab sets the swept parameters; every other setting
comes from the other tabs. A run or sweep starts in its own console window.
"""

import datetime as dt
import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from total_work_bo.config import ExperimentConfig
from total_work_bo.settings_store import CHOICES, SETTINGS_FILE, apply, load_saved, save, settings
from total_work_bo.sweep_spec import MODES, build, estimate_sweep_seconds, load_spec, parameter_values, save_spec
from total_work_bo.waveform import build_pund_waveform, linear_controls

ROOT = Path(__file__).resolve().parent
TAB_TITLES = {"waveform": "Waveform", "bo": "BO", "": "Run", "device": "Device", "instruments": "Instruments"}
PREFIXES = ((1e-12, "p"), (1e-9, "n"), (1e-6, "u"), (1e-3, "m"), (1.0, ""), (1e3, "k"), (1e6, "M"))
# Sweep tab: (spec key, label, hint)
SWEEP_OPTIONS = (("repeats", "repeats", "every combination this many times (repeats are the outer loop)"),
                 ("bo_max_above_amplitude_v", "BO max above amplitude (V)",
                  "each run's BO upper bound = amplitude_v + this; empty = the BO tab's maximum_voltage_v"),
                 ("name", "sweep name", "folder <data folder>\\<name>_<HHMM>"),
                 ("start_run", "start at run", "resume: the '=== Run N/total ===' number to start at (new sweep: 1)"),
                 ("skip_runs", "skip runs", "run numbers to leave out, comma-separated"),
                 ("resume_folder", "resume folder", "a stopped sweep's folder to continue in (new sweep: empty)"))


def _engineering(value: float) -> str:
    if value == 0:
        return "0"
    scale, prefix = next(((s, p) for s, p in reversed(PREFIXES) if abs(value) >= s), PREFIXES[0])
    return f"{value / scale:.4g} {prefix}"


def _show(value) -> str:
    return _engineering(value) if isinstance(value, float) else str(value)


class SettingsWindow:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("PUND total-work BO -- settings")
        self.settings = {s.key: s for s in settings()}
        self.vars, self.labels, self.units = {}, {}, {}
        self.process = None
        saved = load_saved()
        style = ttk.Style(self.root)
        style.configure("Changed.TLabel", font=("Segoe UI", 9, "bold"))
        notebook = ttk.Notebook(self.root)
        notebook.pack(fill="both", expand=True, padx=8, pady=8)
        for section, title in TAB_TITLES.items():
            frame = ttk.Frame(notebook, padding=8)
            notebook.add(frame, text=title)
            keys = [k for k in self.settings if (k.split(".", 1)[0] if "." in k else "") == section]
            for row, key in enumerate(keys):
                self._row(frame, row, self.settings[key], saved.get(key, self.settings[key].default))
            ttk.Button(frame, text=f"Reset {title} to config.py defaults",
                       command=lambda keys=keys: self._reset(keys)).grid(row=len(keys), column=0, columnspan=4,
                                                                          sticky="w", pady=(10, 0))
            frame.columnconfigure(3, weight=1)
        self._sweep_tab(notebook)
        bar = ttk.Frame(self.root, padding=(8, 0, 8, 8))
        bar.pack(fill="x")
        ttk.Button(bar, text="Save settings", command=self._save).pack(side="left")
        ttk.Button(bar, text="Save + start one BO run (hardware)",
                   command=lambda: self._confirm_start(["run_experiment.py"], "one BO run")).pack(side="left", padx=6)
        ttk.Button(bar, text="Save + start sweep (Sweep tab)", command=self._start_sweep).pack(side="left")
        self.status = ttk.Label(bar, text=f"Loaded {SETTINGS_FILE.name}" if saved else "config.py defaults")
        self.status.pack(side="right")

    # --- settings tabs ------------------------------------------------------

    def _row(self, frame, row, setting, value):
        key = setting.key
        label = ttk.Label(frame, text=key.split(".")[-1])
        label.grid(row=row, column=0, sticky="w", padx=(0, 8), pady=1)
        self.labels[key] = label
        if setting.kind is bool:
            var = tk.BooleanVar(value=bool(value))
            ttk.Checkbutton(frame, variable=var).grid(row=row, column=1, sticky="w")
        elif key in CHOICES:
            var = tk.StringVar(value=str(value))
            ttk.Combobox(frame, textvariable=var, values=CHOICES[key], state="readonly",
                         width=18).grid(row=row, column=1, sticky="w")
        else:
            var = tk.StringVar(value="" if value is None else (repr(value) if setting.kind is float else str(value)))
            ttk.Entry(frame, textvariable=var, width=20).grid(row=row, column=1, sticky="w")
        self.vars[key] = var
        unit = ttk.Label(frame, foreground="gray40", width=10)
        unit.grid(row=row, column=2, sticky="w", padx=4)
        self.units[key] = unit
        ttk.Label(frame, text=setting.hint, foreground="gray30", wraplength=560).grid(row=row, column=3, sticky="w")
        var.trace_add("write", lambda *_: self._refresh(key))
        self._refresh(key)

    def _parse(self, key):
        setting, raw = self.settings[key], self.vars[key].get()
        if setting.kind is bool:
            return bool(raw)
        if setting.kind is str:
            return raw
        text = str(raw).strip()
        if text == "" and setting.optional:
            return None
        number = float(text)
        if setting.kind is int:
            if number != int(number):
                raise ValueError(f"{key} must be a whole number")
            return int(number)
        return number

    def _refresh(self, key):
        """Bold label when the value differs from config.py; float in engineering units."""
        try:
            value = self._parse(key)
            changed = value != self.settings[key].default
            unit = _engineering(value) if self.settings[key].kind is float and value is not None else ""
        except ValueError:
            changed, unit = True, "invalid"
        self.labels[key].configure(style="Changed.TLabel" if changed else "TLabel")
        self.units[key].configure(text=unit, foreground="red" if unit == "invalid" else "gray40")
        if hasattr(self, "sweep_time"):  # settings change the sweep's values and duration
            self._refresh_sweep()

    def _reset(self, keys):
        for key in keys:
            setting = self.settings[key]
            default = setting.default
            self.vars[key].set(default if setting.kind is bool else
                               "" if default is None else repr(default) if setting.kind is float else str(default))

    # --- sweep tab ----------------------------------------------------------

    def _sweep_tab(self, notebook):
        spec = load_spec()
        frame = ttk.Frame(notebook, padding=8)
        notebook.add(frame, text="Sweep")
        ttk.Label(frame, text="Swept parameters (every combination is run; all other settings come from the "
                              "other tabs). Values: comma-separated list, or for linspace / logspace: start, stop, "
                              "count.", foreground="gray30", wraplength=900).grid(row=0, column=0, columnspan=4,
                                                                                  sticky="w", pady=(0, 6))
        for column, text in enumerate(("Setting", "Mode", "Values", "Values that will run")):
            ttk.Label(frame, text=text, font=("Segoe UI", 9, "bold")).grid(row=1, column=column, sticky="w")
        keys = ["", *self.settings]
        self.sweep_rows = []
        for index, parameter in enumerate(spec["parameters"]):
            row = 2 + index
            key, mode, values = (tk.StringVar(value=parameter[name]) for name in ("key", "mode", "values"))
            ttk.Combobox(frame, textvariable=key, values=keys, width=34).grid(row=row, column=0, sticky="w", pady=2)
            ttk.Combobox(frame, textvariable=mode, values=MODES, state="readonly", width=9).grid(row=row, column=1,
                                                                                                 sticky="w", padx=4)
            ttk.Entry(frame, textvariable=values, width=28).grid(row=row, column=2, sticky="w")
            preview = ttk.Label(frame, foreground="gray30", wraplength=420)
            preview.grid(row=row, column=3, sticky="w", padx=6)
            self.sweep_rows.append((key, mode, values, preview))
        self.sweep_vars = {}
        first = 2 + len(self.sweep_rows) + 1
        self.sweep_vars["round_times_to_samples"] = tk.BooleanVar(value=bool(spec["round_times_to_samples"]))
        ttk.Checkbutton(frame, text="round times (*_s) to whole AWG samples",
                        variable=self.sweep_vars["round_times_to_samples"]).grid(row=first, column=0, columnspan=3,
                                                                                 sticky="w", pady=(8, 2))
        for offset, (name, label, hint) in enumerate(SWEEP_OPTIONS, start=1):
            value = spec[name]
            self.sweep_vars[name] = tk.StringVar(value="" if value is None else str(value))
            ttk.Label(frame, text=label).grid(row=first + offset, column=0, sticky="w", pady=1)
            ttk.Entry(frame, textvariable=self.sweep_vars[name], width=44 if name in ("resume_folder", "name") else 14).grid(
                row=first + offset, column=1, columnspan=2, sticky="w")
            ttk.Label(frame, text=hint, foreground="gray30").grid(row=first + offset, column=3, sticky="w", padx=6)
        self.sweep_total = ttk.Label(frame, font=("Segoe UI", 10, "bold"))
        self.sweep_total.grid(row=first + len(SWEEP_OPTIONS) + 1, column=0, columnspan=4, sticky="w", pady=(10, 0))
        self.sweep_time = ttk.Label(frame, font=("Segoe UI", 10, "bold"))
        self.sweep_time.grid(row=first + len(SWEEP_OPTIONS) + 2, column=0, columnspan=4, sticky="w")
        ttk.Label(frame, text="Estimate from scan_1702's measured timings (+-5 % per run); extra random shapes "
                              "(no feasible point found) make a run longer.", foreground="gray30").grid(
            row=first + len(SWEEP_OPTIONS) + 3, column=0, columnspan=4, sticky="w")
        for var in [v for row in self.sweep_rows for v in row[:3]] + list(self.sweep_vars.values()):
            var.trace_add("write", lambda *_: self._refresh_sweep())
        frame.columnconfigure(3, weight=1)
        self._refresh_sweep()

    def _sweep_spec(self) -> dict:
        spec = {"parameters": [{"key": k.get().strip(), "mode": m.get(), "values": v.get()}
                               for k, m, v, _ in self.sweep_rows]}
        for name, var in self.sweep_vars.items():
            spec[name] = var.get()
        return spec

    def _refresh_sweep(self):
        """Preview each row's values and the number of runs."""
        spec = self._sweep_spec()
        try:
            rate = float(self.vars["waveform.sample_rate_hz"].get())
        except ValueError:
            rate = self.settings["waveform.sample_rate_hz"].default
        combinations, ok, swept = 1, True, {}
        for (_, _, _, preview), parameter in zip(self.sweep_rows, spec["parameters"]):
            try:
                values = parameter_values(parameter, rate, bool(spec["round_times_to_samples"]))
                if values:
                    swept[parameter["key"]] = values
                preview.configure(text=f"{len(values)}: " + ", ".join(_show(v) for v in values) if values else "",
                                  foreground="gray30")
                combinations *= max(len(values), 1)
            except (ValueError, KeyError) as exc:
                preview.configure(text=str(exc), foreground="red")
                ok = False
        try:
            repeats = int(spec["repeats"])
            text = (f"{combinations} combination(s) x {repeats} repeat(s) = {combinations * repeats} runs"
                    if ok else "Fix the values in red")
        except ValueError:
            text, ok = "repeats must be a whole number", False
        self.sweep_total.configure(text=text)
        self.sweep_time.configure(text=self._sweep_duration(spec, swept) if ok and swept else "")

    def _sweep_duration(self, spec, swept) -> str:
        """Expected total time and finish time if started now."""
        try:
            base = apply(ExperimentConfig(), {key: self._parse(key) for key in self.settings})
            start = int(spec["start_run"] or 1)
            skip = {int(x) for x in str(spec["skip_runs"]).replace(";", ",").split(",") if x.strip()}
            seconds, runs = estimate_sweep_seconds(base, swept, int(spec["repeats"]), start, skip)
        except (TypeError, ValueError, KeyError) as exc:
            return f"Time estimate unavailable: {exc}"
        if not runs:
            return "No runs left to do"
        hours, minutes = divmod(int(round(seconds / 60)), 60)
        finish = dt.datetime.now() + dt.timedelta(seconds=seconds)
        return (f"Expected time: {hours} h {minutes:02d} min for {runs} run(s) "
                f"(~{seconds / runs / 60:.0f} min each) -- if started now, finishes {finish:%a %d %b %H:%M}")

    def _start_sweep(self):
        if not self._save():
            return
        try:
            sweep, start, skip = build(self._sweep_spec())
            sweep.validate()  # every combination's config and waveform, with the settings just saved
        except (TypeError, ValueError, KeyError) as exc:
            messagebox.showerror("Sweep not started", str(exc))
            return
        runs = sweep.total_runs - (start - 1) - len({s for s in skip if s >= start})
        self._confirm_start(["run_parameter_sweep.py", "--gui"],
                            f"the sweep: {runs} run(s) into\n{sweep.folder}\n\n{self.sweep_time.cget('text')}",
                            saved=True)

    # --- save and start ----------------------------------------------------

    def _save(self) -> bool:
        try:
            values = {key: self._parse(key) for key in self.settings}
        except ValueError as exc:
            messagebox.showerror("Invalid value", str(exc))
            return False
        try:
            cfg = apply(ExperimentConfig(), values)
            build_pund_waveform(linear_controls(cfg.waveform, cfg.bo.rise_points), cfg.waveform)
        except (TypeError, ValueError) as exc:
            messagebox.showerror("Settings not saved", str(exc))
            return False
        changed = save(values)
        save_spec(self._sweep_spec())
        self.status.configure(text=f"Saved: {len(changed)} value(s) differ from config.py; sweep saved")
        return True

    def _confirm_start(self, command, what, saved=False):
        if messagebox.askokcancel("Start on the hardware?",
                                  f"Save the settings and start {what} now?\n\nIt drives the AWG and the scope, "
                                  "in a new console window; closing that window stops it."):
            self._save_and_start(command, saved)

    def _save_and_start(self, command, saved=False):
        if not saved and not self._save():
            return
        if self.process is not None and self.process.poll() is None and not messagebox.askyesno(
                "Still running", "The last run/sweep started here is still going (it uses the instruments).\n"
                                 "Start another one anyway?"):
            return
        if sys.platform == "win32":
            # cmd /k keeps the console open after the script ends, so its last
            # lines (or an error) stay readable; closing the console stops it.
            self.process = subprocess.Popen(["cmd", "/k", sys.executable, *command], cwd=ROOT,
                                            creationflags=subprocess.CREATE_NEW_CONSOLE)
        else:
            self.process = subprocess.Popen([sys.executable, *command], cwd=ROOT)
        self.status.configure(text=f"Started {' '.join(command)} in a new console (closing it stops it)")


if __name__ == "__main__":
    SettingsWindow().root.mainloop()
