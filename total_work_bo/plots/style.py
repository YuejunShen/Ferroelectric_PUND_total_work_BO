"""Shared look of the sweep figures (Nature layout, 183 mm wide): rc style,
colours, log ticks, panel letters and saving as PNG + PDF."""
import numpy as np
import matplotlib
from matplotlib.ticker import FixedFormatter, FixedLocator, LogLocator, NullFormatter

WIDTH_IN = 183 / 25.4  # Nature double-column width
INK, INK2 = "#191919", "#666666"
BLUE, ORANGE = "#257de0", "#f47230"
REPEAT_COLORS = ["#257de0", "#f47230", "#2f9e6e", "#8a5cc9", "#c9a227", "#d6457a"]
STYLE = {  # applied only while a module draws (plt.rc_context(STYLE))
    "font.family": "Arial", "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "legend.fontsize": 6, "axes.linewidth": 0.5, "axes.labelpad": 2,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.4,
    "ytick.minor.size": 1.4, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "hatch.linewidth": 0.35,
    "hatch.color": "#3a3a3a", "pdf.fonttype": 42}


def tau_colors(taus):
    """viridis, reversed: short tau light (stopped before the pale yellow end), long tau dark."""
    return dict(zip(taus, matplotlib.colormaps["viridis"](np.linspace(0.88, 0, len(taus)))))


def repeat_color(rep: int) -> str:
    return REPEAT_COLORS[(int(rep) - 1) % len(REPEAT_COLORS)]


def log_ticks(axis, lo, hi):
    majors = [10.0 ** k for k in range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1)]
    axis.set_major_locator(FixedLocator(majors))
    axis.set_major_formatter(FixedFormatter([f"{m:g}" for m in majors]))
    axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
    axis.set_minor_formatter(NullFormatter())


def letter(ax, text, x):
    ax.text(x, 1.0, text, transform=ax.transAxes, fontsize=8, fontweight="bold", va="top", ha="right")


def save(fig, name, folder):
    fig.align_ylabels()
    for ext, kw in ((".png", {"dpi": 300}), (".pdf", {})):
        fig.savefig(folder / f"{name}{ext}", **kw)
    print(folder / f"{name}.png")
