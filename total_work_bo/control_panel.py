"""Live window during a run: the whole measured trace, the next rise, the
Work and constraint-charge histories, the scope zero offsets in use, and a
"Stop safely" button."""

from concurrent.futures import ThreadPoolExecutor
import gc

import numpy as np

from .schemes import SCHEMES
from .waveform import rise_voltage

_executor = None


def _worker():
    """One worker thread reused for the whole process. A fresh thread per
    call made PyTorch start a new OpenMP pool each BO step and never free it
    (~110 MB and ~13 threads leaked per step, which hung the PC overnight)."""
    global _executor
    if _executor is None:
        _executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="panel-worker")
    return _executor


class ControlPanel:
    def __init__(self, cfg):
        self.cfg = cfg
        self.scheme = SCHEMES[cfg.waveform.scheme]
        self.enabled = cfg.enable_control_panel
        self.works, self.charges, self.feasible = [], [], []
        # Set by "Stop safely"; checked between measurements only (a
        # measurement always closes its own AWG/scope sessions first), so the
        # instruments always end in a clean, reconnectable state.
        self.stop_requested = False
        if not self.enabled:
            return
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button

        self.plt = plt
        plt.ion()
        self.figure, axes = plt.subplot_mosaic([["trace", "trace"], ["next", "history"]], figsize=(13, 8))
        self.ax_voltage, self.ax_next, self.ax_history = axes["trace"], axes["next"], axes["history"]
        self.ax_current = self.ax_voltage.twinx()
        self.ax_charge = self.ax_history.twinx()
        self.figure.canvas.manager.set_window_title("PUND total-work rise optimization")
        self.figure.tight_layout(pad=3.0, rect=(0.0, 0.08, 1.0, 1.0))
        self.stop_button = Button(self.figure.add_axes([0.4, 0.01, 0.2, 0.05]), "Stop safely",
                                  color="tab:red", hovercolor="0.9")
        self.stop_button.on_clicked(self._on_stop_clicked)
        self.figure.text(0.63, 0.035, self._offset_text(), fontsize=9, va="center", family="monospace",
                         bbox={"boxstyle": "round", "facecolor": "0.95", "edgecolor": "0.7"})

    def _offset_text(self) -> str:
        """The scope zero offsets subtracted from every trace of this run."""
        inst = self.cfg.instruments
        if inst.current_zero_offset_a is None or inst.voltage_zero_offset_v is None:
            return "Scope zero offsets: not measured"
        return ("Scope zero offsets (measured at start, AWG at 0 V):\n"
                f"I0 = {inst.current_zero_offset_a * 1e6:+.3f} uA    V0 = {inst.voltage_zero_offset_v * 1e3:+.3f} mV")

    def _work_label(self) -> str:
        if self.cfg.waveform.work_to_gap2_end:
            return "Work = Integral V*I_P dt, P rise + fall + gap2 (J)"
        return self.scheme.work_label

    def _on_stop_clicked(self, _event):
        self.stop_requested = True
        self.stop_button.label.set_text("Stopping after this\nmeasurement...")
        self.stop_button.ax.set_facecolor("0.8")
        self.figure.canvas.draw_idle()

    def _refresh(self):
        # Keep the bottom strip free for the button and the offset box.
        self.figure.tight_layout(pad=3.0, rect=(0.0, 0.08, 1.0, 1.0))
        self.figure.canvas.draw_idle()
        self.figure.canvas.flush_events()
        self.plt.pause(0.05)

    def show_next(self, control_voltages_v, status="Waiting for measurement"):
        if not self.enabled:
            return
        duration = self.cfg.waveform.rise_time_s
        basis = self.cfg.waveform.rise_basis
        dense_t = np.linspace(0.0, duration, 1000)
        self.ax_next.clear()
        self.ax_next.plot(dense_t * 1e6, rise_voltage(control_voltages_v, dense_t / duration, basis),
                          color="tab:orange", linewidth=2)
        self.ax_next.scatter(np.linspace(0.0, duration, len(control_voltages_v)) * 1e6, control_voltages_v,
                             color="tab:red", zorder=3)
        self.ax_next.set(title=f"Next P rise ({basis}{len(control_voltages_v)})",
                         xlabel="Rise time (us)", ylabel="Voltage (V)", xlim=(0.0, duration * 1e6))
        self.ax_next.grid(True, alpha=0.3)
        self.figure.suptitle(status)
        self._refresh()

    def set_status(self, status):
        """New title, and let the window handle pending clicks during loops
        that don't otherwise redraw (the warm-up)."""
        if not self.enabled:
            return
        self.figure.suptitle(status)
        self.figure.canvas.draw_idle()
        self.plt.pause(0.01)

    def run_responsive(self, function, *args):
        """function(*args) on the worker thread while the window keeps
        handling events (cfg.responsive_control_panel), else on this thread."""
        if not (self.enabled and self.cfg.responsive_control_panel):
            return function(*args)
        future = _worker().submit(function, *args)
        while not future.done():
            # start_event_loop, not plt.pause: the window is not pulled to the front each tick.
            self.figure.canvas.start_event_loop(0.1)
        return future.result()

    def update(self, measurement, result, next_voltages_v, iteration):
        if not self.enabled:
            return
        self._plot_trace(measurement)
        self.works.append(float(result["Work"]))
        self.charges.append(float(result[self.scheme.constraint]))
        self.feasible.append(bool(result["feasible"]))
        self._plot_history(result)
        self.show_next(next_voltages_v, f"Evaluation {iteration} | {result['phase']} | "
                       f"{self.scheme.constraint}={result[self.scheme.constraint]:.4g} C/m^2 | "
                       f"limit={result[self.scheme.limit]:.4g} C/m^2 | feasible={result['feasible']}")

    def _plot_trace(self, measurement):
        """Whole captured trace (reset, P, U), voltage and current on one time
        axis, both ranges symmetric so 0 V and 0 mA coincide."""
        self.ax_voltage.clear()
        self.ax_current.clear()
        time_us = measurement.time_s * 1e6
        current_ma = measurement.current_a * 1e3
        self.ax_voltage.plot(time_us, measurement.voltage_v, color="tab:blue", label="Voltage")
        self.ax_current.plot(time_us, current_ma, color="tab:orange", linewidth=0.9, label="Current")
        v_lim = 1.1 * float(np.max(np.abs(measurement.voltage_v)))
        i_lim = 1.1 * float(np.max(np.abs(current_ma)))
        self.ax_voltage.set_ylim(-v_lim, v_lim)
        self.ax_current.set_ylim(-i_lim, i_lim)
        ir = ", V without the sense-resistor IR drop" if self.cfg.device.correct_voltage_for_sense_resistor else ""
        self.ax_voltage.set(title=f"Measured voltage and current (whole trace; scope zero offsets subtracted{ir})",
                            xlabel="Time (us)")
        self.ax_voltage.set_ylabel("Voltage (V)", color="tab:blue")
        # clear() puts a twinx axis' ticks and label back on the left.
        self.ax_current.yaxis.set_label_position("right")
        self.ax_current.yaxis.tick_right()
        self.ax_current.set_ylabel("Current (mA)", color="tab:orange")
        self.ax_voltage.set_zorder(self.ax_current.get_zorder() + 1)  # voltage drawn on top
        self.ax_voltage.patch.set_visible(False)
        self.ax_voltage.grid(True, alpha=0.3)
        self.ax_voltage.legend(handles=self.ax_voltage.get_lines() + self.ax_current.get_lines(), loc="upper left")

    def _plot_history(self, result):
        self.ax_history.clear()
        self.ax_charge.clear()
        self.ax_history.yaxis.set_label_position("left")
        self.ax_history.yaxis.tick_left()
        self.ax_charge.yaxis.set_label_position("right")
        self.ax_charge.yaxis.tick_right()
        indices = np.arange(len(self.works))
        self.ax_history.plot(indices, self.works, color="0.5", linewidth=1)
        self.ax_history.scatter(indices, self.works, s=24,
                                c=["tab:green" if ok else "tab:red" for ok in self.feasible])
        self.ax_history.set(title=f"Work history (green = {self.scheme.feasible_text(self.cfg.bo.charge_relative_tolerance)})",
                            xlabel="Evaluation", ylabel=self._work_label())
        self.ax_history.tick_params(axis="y", colors="0.25")
        self.ax_history.grid(True, alpha=0.3)
        self.ax_charge.plot(indices, self.charges, color="tab:purple", marker="o", markersize=3, label="Measured")
        self.ax_charge.axhline(float(result[self.scheme.target]), color="tab:red", linestyle="--", label="Reference")
        self.ax_charge.axhline(float(result[self.scheme.limit]), color="tab:green", linestyle=":", label="Limit")
        self.ax_charge.set_ylabel(self.scheme.constraint_label, color="tab:purple")
        self.ax_charge.tick_params(axis="y", colors="tab:purple")
        self.ax_charge.legend(loc="lower left")

    def finish(self, block: bool = True):
        """block=False closes the window at once (a sweep goes on unattended)."""
        if not self.enabled:
            return
        self.figure.suptitle("Experiment complete - close this window to exit")
        self.stop_button.label.set_text("Stop safely")
        self.stop_button.ax.set_facecolor("0.85")
        self._refresh()
        self.plt.ioff()
        if block:
            self.plt.show()
        else:
            self.plt.close(self.figure)
        # Destroy the closed window's Tk objects now, on the main thread: left
        # to the garbage collector they can be collected on the worker thread,
        # where Tcl aborts the whole process (tcl86t.dll crash).
        gc.collect()
