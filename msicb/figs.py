"""Figures: one publication-ready look for every step.

Every figure is saved twice: PNG at 300 dpi (slides, the website) and PDF with editable text
(journals, Illustrator). Sizes follow journal columns (89 mm single, 120 mm 1.5, 183 mm double).
No titles inside figures: each figure's legend is written to figures/legends.md instead, and the
numbers behind it to figures/source_data/<figure>.csv (what journals ask for as source data).
Colours are colour-blind safe (Okabe-Ito for groups, viridis for ion images, red-blue for fold
changes).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]
GREY = "#9a9a9a"
UP, DOWN = "#D55E00", "#0072B2"
MM = 1 / 25.4
SINGLE, ONE_HALF, FULL = 89 * MM, 120 * MM, 183 * MM

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 6, "legend.frameon": False, "legend.title_fontsize": 6,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "lines.linewidth": 0.9, "lines.markersize": 3,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",     # text stays editable
    "savefig.dpi": 300, "figure.dpi": 100, "image.interpolation": "nearest",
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
    while px > 0.6 * w and mm > 0.1:
        mm, px = mm / 2, px / 2
    x = min(x0, x1) + 0.05 * w
    y = max(y0, y1) - 0.06 * abs(y1 - y0)
    ax.plot([x, x + px], [y, y], color=color, lw=1.5, solid_capstyle="butt")
    ax.text(x + px / 2, y - 0.02 * abs(y1 - y0), f"{mm:g} mm", color=color, ha="center", va="bottom", fontsize=5)


def colorbar(fig, im, ax, label: str):
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label(label, fontsize=6)
    cb.ax.tick_params(labelsize=5, width=0.5, length=2)
    cb.outline.set_linewidth(0.5)
    return cb


def panel_labels(axes, x: float = -0.18, y: float = 1.05):
    for i, ax in enumerate(np.ravel(axes)):
        ax.text(x, y, "abcdefghijklmnop"[i], transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom")


def save(fig, path: Path, legend: str | None = None, source=None, dpi: int = 300) -> Path:
    """PNG + PDF; the legend goes to legends.md, the plotted numbers to source_data/<stem>.csv."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    if source is not None:
        sd = path.parent / "source_data"
        sd.mkdir(exist_ok=True)
        source.to_csv(sd / f"{path.stem}.csv", index=False)
    if legend:
        reg = path.parent / "legends.json"
        try:
            cur = json.loads(reg.read_text()) if reg.exists() else {}
        except ValueError:
            cur = {}
        cur[path.name] = legend
        reg.write_text(json.dumps(cur, indent=1))
        md = ["# Figure legends", "", "Each figure is here as PNG (300 dpi) and PDF (vector, editable text); the "
              "numbers behind it are in source_data/<figure>.csv.", ""]
        for k in sorted(cur):
            md += [f"**{k}**  ", cur[k], ""]
        (path.parent / "legends.md").write_text("\n".join(md))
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


def repel_labels(ax, texts):
    """Move labels so they do not overlap each other or the points (adjustText when installed)."""
    try:
        from adjustText import adjust_text
        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="0.5", lw=0.4), expand=(1.2, 1.4))
    except Exception:  # noqa: BLE001
        pass
