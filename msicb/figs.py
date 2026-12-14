"""Figure helpers: one look for every step (light background, colour-blind safe colours)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]
GREY = "#9a9a9a"
UP, DOWN = "#D55E00", "#0072B2"

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 150, "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 7,
    "image.interpolation": "nearest",
})


def group_colors(groups: list[str], control: str | None = None) -> dict:
    order = ([control] if control in groups else []) + [g for g in groups if g != control]
    return {g: OKABE_ITO[i % len(OKABE_ITO)] for i, g in enumerate(order)}


def image_axes(ax):
    ax.set_xticks([]); ax.set_yticks([])  # noqa: E702
    for s in ax.spines.values():
        s.set_visible(False)


def scalebar(ax, pixel_um: float | None, mm: float = 1.0, color: str = "white"):
    if not pixel_um:
        return
    px = mm * 1000 / pixel_um
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()  # noqa: E702
    w = abs(x1 - x0)
    if px > 0.6 * w:
        mm, px = mm / 5, px / 5
    x = min(x0, x1) + 0.05 * w
    y = max(y0, y1) - 0.06 * abs(y1 - y0)
    ax.plot([x, x + px], [y, y], color=color, lw=2, solid_capstyle="butt")
    ax.text(x + px / 2, y - 0.02 * abs(y1 - y0), f"{mm:g} mm", color=color, ha="center", va="bottom", fontsize=6)


def colorbar(fig, im, ax, label: str):
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label(label, fontsize=7)
    cb.ax.tick_params(labelsize=6)
    return cb


def save(fig, path, dpi: int = 150):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def decimate(x: np.ndarray, y: np.ndarray, n: int = 6000):
    """Max-pool a long spectrum for display (keeps peaks visible)."""
    if len(x) <= n:
        return x, y
    k = int(np.ceil(len(x) / n))
    m = len(x) // k * k
    yy = y[:m].reshape(-1, k)
    j = yy.argmax(axis=1) + np.arange(yy.shape[0]) * k
    return x[j], y[j]


def grid(n: int, max_cols: int = 6) -> tuple[int, int]:
    cols = min(max_cols, max(1, n))
    return int(np.ceil(n / cols)), cols
