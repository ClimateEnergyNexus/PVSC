from pathlib import Path

import matplotlib as mpl


MM = 1.0 / 25.4
FIG_W = 180.0 * MM
FIG_H = 145.0 * MM
DPI = 300
PNG_DPI = 300

FS_TITLE = 10.0
FS_LABEL = 10.0
FS_TICK = 8.5
FS_LEGEND = 8.5
FS_ANNOT = 8.5
FS_FOOT = 8.0
FS_PANEL = 12.0

LW_AXIS = 0.6
LW_GRID = 0.4
LW_TICK = 0.6
TICK_LEN = 2.2

COL_TEXT = "#2C2C2A"
COL_AXIS = "#5F5E5A"
COL_TICK = "#3A3A3A"
COL_MUTED = "#888780"
COL_GRID = "#CFCFCF"

CITIES = ["AMS", "JHB", "LOA", "MEL", "SPO", "SZH"]
KOPPEN = {
    "AMS": "Cfb",
    "JHB": "Cwb",
    "LOA": "Csa",
    "MEL": "Cfb",
    "SPO": "Cwb",
    "SZH": "Cwa",
}
DELTA = "Δ"


def apply_style():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": FS_TICK,
            "axes.titlesize": FS_TITLE,
            "axes.labelsize": FS_LABEL,
            "xtick.labelsize": FS_TICK,
            "ytick.labelsize": FS_TICK,
            "legend.fontsize": FS_LEGEND,
            "axes.linewidth": LW_AXIS,
            "axes.edgecolor": COL_AXIS,
            "axes.labelcolor": COL_TEXT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "xtick.color": COL_TICK,
            "ytick.color": COL_TICK,
            "xtick.labelcolor": COL_TICK,
            "ytick.labelcolor": COL_TICK,
            "xtick.major.width": LW_TICK,
            "ytick.major.width": LW_TICK,
            "xtick.major.size": TICK_LEN,
            "ytick.major.size": TICK_LEN,
            "grid.color": COL_GRID,
            "grid.linewidth": LW_GRID,
            "legend.frameon": False,
            "figure.dpi": 150,
            "savefig.dpi": DPI,
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def panel_label(ax, letter, x=-0.12, y=1.06, **kwargs):
    return ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=FS_PANEL,
        fontweight="bold",
        color=COL_TEXT,
        ha="left",
        va="baseline",
        **kwargs,
    )


def clean_ax(ax, grid_axis=None):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_linewidth(LW_AXIS)
        ax.spines[spine].set_color(COL_AXIS)
    ax.tick_params(
        axis="both",
        which="major",
        labelsize=FS_TICK,
        colors=COL_TICK,
        width=LW_TICK,
        length=TICK_LEN,
    )
    if grid_axis:
        ax.grid(
            axis=grid_axis,
            linewidth=LW_GRID,
            alpha=0.35,
            linestyle=":",
            zorder=0,
        )
        ax.set_axisbelow(True)
    return ax


def save_figure(fig, output_base, formats=("pdf", "png", "svg")):
    output_base = Path(output_base)
    output_base.parent.mkdir(parents=True, exist_ok=True)
    for extension in formats:
        dpi = PNG_DPI if extension.lower() in {"png", "tif", "tiff"} else DPI
        output_path = Path(f"{output_base}.{extension}")
        fig.savefig(
            output_path,
            dpi=dpi,
            facecolor="white",
            bbox_inches=None,
        )
