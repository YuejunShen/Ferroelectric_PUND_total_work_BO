"""Small "Stop safely" window for the stand-alone tests (relaxation, hysteresis)."""

import matplotlib.pyplot as plt


class StopRequested(Exception):
    """Raised between measurements once "Stop safely" was clicked."""


class StopWindow:
    """The click is only acted on between measurements -- each measurement
    closes its own AWG/scope sessions before returning -- so the instruments
    are never cut off mid-transfer and stay reconnectable."""

    def __init__(self, title: str):
        from matplotlib.widgets import Button

        self.requested = False
        plt.ion()
        self.figure = plt.figure(figsize=(3.5, 1.2))
        self.figure.canvas.manager.set_window_title(title)
        self.button = Button(self.figure.add_axes([0.1, 0.15, 0.8, 0.7]), "Stop safely",
                             color="tab:red", hovercolor="0.9")
        self.button.on_clicked(self._on_click)
        plt.pause(0.01)

    def _on_click(self, _event):
        self.requested = True
        self.button.label.set_text("Stopping after this\nmeasurement...")
        self.button.ax.set_facecolor("0.8")
        self.figure.canvas.draw_idle()

    def check(self) -> None:
        """Handle a pending click; raise StopRequested if it was a stop."""
        plt.pause(0.01)
        if self.requested:
            raise StopRequested

    def close(self) -> None:
        plt.close(self.figure)
        plt.ioff()
