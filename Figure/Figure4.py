from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd


CITIES = ["AMS", "JHB", "LOA", "MEL", "SPO", "SZH"]
KOPPEN = {
    "AMS": "Cfb",
    "JHB": "Cwb",
    "LOA": "Csa",
    "MEL": "Cfb",
    "SPO": "Cwb",
    "SZH": "Cwa",
}
FULL_CITY = {
    "AMS": "Amsterdam",
    "JHB": "Johannesburg",
    "LOA": "Los Angeles",
    "MEL": "Melbourne",
    "SPO": "Sao Paulo",
    "SZH": "Shenzhen",
}

PERIODS = [
    "Near Future (2026-2040)",
    "Mid-Century (2056-2070)",
    "End of Century (2086-2100)",
]
PERIOD_LABELS = ["Near future", "Mid-century", "End of century"]
SSPS = ["SSP1-2.6", "SSP2-4.5", "SSP5-8.5"]

TEXT = "#2A2A2A"
AXIS = "#5F5E5A"
MUTED = "#888780"
GRID = "#E6E6E6"

MM = 1.0 / 25.4
FIGURE_SIZE = (180.0 * MM, 242.0 * MM)
PANEL_LEFT_X = 0.035
FS_PANEL = 12.0
FS_TITLE = 10.0
FS_LABEL = 10.0
FS_TICK = 8.5
FS_LEGEND = 8.5
FS_ANNOT = 8.5
FS_FOOT = 8.0

LOAD_COLORS = {
    "SSP1-2.6": "#C8DAEC",
    "SSP2-4.5": "#7BA3C8",
    "SSP5-8.5": "#2E5780",
}
PV_COLORS = {
    "SSP1-2.6": "#F6D5BD",
    "SSP2-4.5": "#E89B68",
    "SSP5-8.5": "#A0532E",
}

FLEET_COLORS = {
    "SSP126": "#7BA3C8",
    "SSP245": "#D6A267",
    "SSP585": "#B85454",
}
FLEET_ERROR_COLORS = {
    "SSP126": "#4F7398",
    "SSP245": "#A77A3B",
    "SSP585": "#8B3838",
}
FLEET_LABELS = {
    "SSP126": "SSP1-2.6",
    "SSP245": "SSP2-4.5",
    "SSP585": "SSP5-8.5",
}
FLEET_SCENARIOS = ["SSP126", "SSP245", "SSP585"]

HEATMAP_COLORS = [
    "#8B2A2A",
    "#B85454",
    "#D88B8B",
    "#EBB8B8",
    "#F5DADA",
    "#FBECEC",
    "#FFFFFF",
    "#EAF0F6",
    "#D4E1ED",
    "#A8C3DC",
    "#7BA3C8",
    "#4F7DAE",
    "#2A578A",
]
HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "pvsc_soft_red_blue", HEATMAP_COLORS, N=256
)
HEATMAP_NORM = TwoSlopeNorm(vmin=-8.0, vcenter=0.0, vmax=8.0)


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial"],
            "font.size": FS_TICK,
            "axes.labelsize": FS_LABEL,
            "axes.titlesize": FS_TITLE,
            "xtick.labelsize": FS_TICK,
            "ytick.labelsize": FS_TICK,
            "legend.fontsize": FS_LEGEND,
            "axes.linewidth": 0.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
        }
    )


def clean_axis(ax: mpl.axes.Axes) -> None:
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_linewidth(0.5)
        ax.spines[spine].set_color(MUTED)
    ax.tick_params(axis="both", length=2.2, width=0.45, color=MUTED)
    ax.tick_params(axis="x", length=0)
    ax.set_axisbelow(True)


def add_panel_label(
    ax: mpl.axes.Axes,
    label: str,
    x: float = -0.105,
    y: float = 1.04,
    figure_x: float | None = None,
) -> None:
    text_kwargs = {
        "ha": "left",
        "va": "bottom",
        "fontsize": FS_PANEL,
        "fontweight": "bold",
        "color": TEXT,
    }
    if figure_x is not None:
        bbox = ax.get_position()
        ax.figure.text(figure_x, bbox.y0 + y * bbox.height, label, **text_kwargs)
    else:
        ax.text(x, y, label, transform=ax.transAxes, clip_on=False, **text_kwargs)


def load_heatmap_matrix(profit_df: pd.DataFrame) -> np.ndarray:
    matrix = np.full((len(CITIES), len(PERIODS) * len(SSPS)), np.nan)
    for row, city_abbr in enumerate(CITIES):
        city = FULL_CITY[city_abbr]
        for period_idx, period in enumerate(PERIODS):
            for ssp_idx, ssp in enumerate(SSPS):
                values = profit_df.loc[
                    (profit_df["city"] == city)
                    & (profit_df["period"] == period)
                    & (profit_df["ssp"] == ssp),
                    "total_net_mean",
                ]
                if not values.empty:
                    matrix[row, period_idx * 3 + ssp_idx] = values.iloc[0]
    return matrix


def draw_heatmap(ax: mpl.axes.Axes, profit_df: pd.DataFrame) -> None:
    matrix = load_heatmap_matrix(profit_df)
    cell_w, cell_h = 0.94, 0.82
    col_gap, group_gap, row_gap = 0.06, 0.24, 0.08

    def x_position(column: int) -> float:
        group = column // 3
        within = column % 3
        return group * (3 * cell_w + 2 * col_gap + group_gap) + within * (
            cell_w + col_gap
        )

    def y_position(row: int) -> float:
        return (len(CITIES) - row - 1) * (cell_h + row_gap)

    for group, period_label in enumerate(PERIOD_LABELS):
        x_start = group * (3 * cell_w + 2 * col_gap + group_gap)
        band_w = 3 * cell_w + 2 * col_gap
        ax.add_patch(
            FancyBboxPatch(
                (x_start, 6.27),
                band_w,
                0.38,
                boxstyle="round,pad=0,rounding_size=0.075",
                linewidth=0,
                facecolor="#F2EEE8",
            )
        )
        ax.text(
            x_start + band_w / 2,
            6.46,
            period_label,
            ha="center",
            va="center",
            fontsize=FS_TITLE,
            color="#3A3A3A",
        )

    for group in range(3):
        for ssp_idx, ssp in enumerate(SSPS):
            ax.text(
                x_position(group * 3 + ssp_idx) + cell_w / 2,
                5.98,
                ssp,
                ha="center",
                va="center",
                fontsize=FS_TICK,
                color=MUTED,
            )

    for row in range(len(CITIES)):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            if np.isnan(value):
                continue
            x = x_position(column)
            y = y_position(row)
            ax.add_patch(
                FancyBboxPatch(
                    (x, y),
                    cell_w,
                    cell_h,
                    boxstyle="round,pad=0,rounding_size=0.075",
                    linewidth=0,
                    facecolor=HEATMAP_CMAP(HEATMAP_NORM(value)),
                )
            )
            sign = "+" if value > 0 else ("−" if value < 0 else "")
            ax.text(
                x + cell_w / 2,
                y + cell_h / 2,
                f"{sign}{abs(value):.1f}",
                ha="center",
                va="center",
                fontsize=FS_ANNOT,
                fontweight="bold",
                color="white" if abs(value) > 4.4 else TEXT,
            )

    for row, city in enumerate(CITIES):
        y = y_position(row) + cell_h / 2
        ax.text(
            -0.21,
            y + 0.12,
            city,
            ha="right",
            va="center",
            fontsize=FS_TICK,
            fontweight="bold",
            color=TEXT,
            clip_on=False,
        )
        ax.text(
            -0.21,
            y - 0.19,
            f"({KOPPEN[city]})",
            ha="right",
            va="center",
            fontsize=FS_FOOT,
            color="#999999",
            clip_on=False,
        )

    total_w = 3 * (3 * cell_w + 2 * col_gap + group_gap) - group_gap
    ax.set_xlim(0, total_w)
    ax.set_ylim(-0.25, 6.82)
    ax.axis("off")
    add_panel_label(ax, "a", y=1.01, figure_x=PANEL_LEFT_X)

    axis_ymin, axis_ymax = -0.25, 6.82
    heatmap_bottom = (y_position(len(CITIES) - 1) - axis_ymin) / (
        axis_ymax - axis_ymin
    )
    heatmap_top = (y_position(0) + cell_h - axis_ymin) / (
        axis_ymax - axis_ymin
    )
    cax = ax.inset_axes(
        [1.055, heatmap_bottom, 0.024, heatmap_top - heatmap_bottom]
    )
    gradient = np.linspace(-8.0, 8.0, 256).reshape(-1, 1)
    cax.imshow(
        gradient,
        cmap=HEATMAP_CMAP,
        norm=HEATMAP_NORM,
        aspect="auto",
        extent=[0, 1, -8, 8],
        origin="lower",
        interpolation="bilinear",
    )
    cax.set_xlim(0, 1)
    cax.set_ylim(-8, 8)
    cax.set_xticks([])
    cax.set_yticks([-8, -4, 0, 4, 8])
    cax.set_yticklabels(["−8", "−4", "0", "+4", "+8"], fontsize=FS_TICK)
    cax.yaxis.tick_left()
    cax.yaxis.set_label_position("right")
    cax.tick_params(axis="y", length=1.5, width=0.4, color=MUTED, pad=1.8)
    for spine in ("top", "bottom", "right"):
        cax.spines[spine].set_visible(False)
    cax.spines["left"].set_linewidth(0.4)
    cax.spines["left"].set_color(MUTED)
    cax.set_ylabel(
        "NPV change of PVSC (%)",
        rotation=270,
        fontsize=FS_LABEL,
        color=AXIS,
        labelpad=11,
    )


def draw_driver_decomposition(ax: mpl.axes.Axes, profit_df: pd.DataFrame) -> None:
    end_df = profit_df[profit_df["period"] == PERIODS[-1]].copy()
    x_city = np.arange(len(CITIES))
    ssp_offsets = np.array([-0.26, 0.0, 0.26])
    bar_width, pair_gap = 0.105, 0.012

    for city_idx, city_abbr in enumerate(CITIES):
        city_data = end_df[end_df["city"] == FULL_CITY[city_abbr]]
        for ssp_idx, ssp in enumerate(SSPS):
            row = city_data[city_data["ssp"] == ssp]
            if row.empty:
                continue
            result = row.iloc[0]
            center = x_city[city_idx] + ssp_offsets[ssp_idx]
            x_load = center - bar_width / 2 - pair_gap / 2
            x_pv = center + bar_width / 2 + pair_gap / 2

            ax.bar(
                x_load,
                result["load_driver_mean"],
                width=bar_width,
                color=LOAD_COLORS[ssp],
                edgecolor="none",
                zorder=3,
            )
            ax.errorbar(
                x_load,
                result["load_driver_mean"],
                yerr=result["load_driver_std"],
                fmt="none",
                ecolor="#272727",
                capsize=1.0,
                capthick=0.35,
                lw=0.35,
                zorder=5,
            )
            ax.bar(
                x_pv,
                result["pv_driver_mean"],
                width=bar_width,
                color=PV_COLORS[ssp],
                edgecolor="none",
                zorder=3,
            )
            ax.errorbar(
                x_pv,
                result["pv_driver_mean"],
                yerr=result["pv_driver_std"],
                fmt="none",
                ecolor="#272727",
                capsize=1.0,
                capthick=0.35,
                lw=0.35,
                zorder=5,
            )
            ax.scatter(
                center,
                result["total_net_mean"],
                marker="D",
                s=12,
                color="#1A1A1A",
                edgecolor="white",
                linewidth=0.4,
                zorder=10,
            )

        if city_idx < len(CITIES) - 1:
            ax.axvline(city_idx + 0.5, color=GRID, lw=0.35, zorder=0)

    ax.axhline(0, color="#272727", lw=0.45, zorder=2)
    ax.set_xticks(x_city)
    ax.set_xticklabels([f"{city}\n({KOPPEN[city]})" for city in CITIES])
    ax.set_xlim(-0.52, len(CITIES) - 0.48)
    ax.set_ylim(-7.2, 6.2)
    ax.set_yticks(np.arange(-6, 7, 2))
    ax.set_ylabel("Contribution to NPV change (%)", labelpad=2)
    ax.grid(axis="y", color=GRID, lw=0.4, zorder=0)
    clean_axis(ax)
    add_panel_label(ax, "b", y=1.04, figure_x=PANEL_LEFT_X)

    legend_y_load = 0.975
    legend_y_pv = 0.900
    swatch_w, swatch_h = 0.014, 0.034
    item_fontsize = FS_FOOT

    def add_swatch_item(x: float, y: float, colour: str, label: str) -> None:
        ax.add_patch(
            Rectangle(
                (x, y - swatch_h / 2),
                swatch_w,
                swatch_h,
                transform=ax.transAxes,
                facecolor=colour,
                edgecolor="none",
                clip_on=False,
                zorder=20,
            )
        )
        ax.text(
            x + swatch_w + 0.005,
            y,
            label,
            transform=ax.transAxes,
            fontsize=item_fontsize,
            color=TEXT,
            ha="left",
            va="center",
            zorder=20,
        )

    ax.text(
        0.02, legend_y_load, "Load driver:", transform=ax.transAxes,
        fontsize=FS_LEGEND, fontweight="bold", color="#2E5780",
        ha="left", va="center", zorder=20,
    )
    for x, ssp in zip((0.155, 0.285, 0.415), SSPS):
        add_swatch_item(x, legend_y_load, LOAD_COLORS[ssp], ssp)

    ax.text(
        0.02, legend_y_pv, "PV driver:", transform=ax.transAxes,
        fontsize=FS_LEGEND, fontweight="bold", color="#A0532E",
        ha="left", va="center", zorder=20,
    )
    for x, ssp in zip((0.155, 0.285, 0.415), SSPS):
        add_swatch_item(x, legend_y_pv, PV_COLORS[ssp], ssp)

    ax.plot(
        [0.565], [legend_y_pv], marker="D", linestyle="none",
        markersize=4.4, markerfacecolor="#1A1A1A",
        markeredgecolor="white", markeredgewidth=0.4,
        transform=ax.transAxes, clip_on=False, zorder=20,
    )
    ax.text(
        0.582, legend_y_pv, "Net contribution", transform=ax.transAxes,
        fontsize=item_fontsize, color=TEXT, ha="left", va="center",
        zorder=20,
    )

def format_millions(value: float, _: float) -> str:
    if abs(value) >= 1000:
        return f"{value / 1000:.1f}k"
    return f"{value:.0f}"


def fleet_arrays(
    fleet_df: pd.DataFrame, year: str, city_list: list[str], scenario: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    medians: list[float] = []
    lower_errors: list[float] = []
    upper_errors: list[float] = []
    for city in city_list:
        row = fleet_df.loc[
            (fleet_df["City"] == city) & (fleet_df["Scenario"] == scenario)
        ].iloc[0]
        median = float(row[f"Cum_{year}_median_M"])
        lower = float(row[f"Cum_{year}_lower_M"])
        upper = float(row[f"Cum_{year}_upper_M"])
        medians.append(median)
        lower_errors.append(abs(median - lower))
        upper_errors.append(abs(upper - median))
    return (
        np.asarray(medians),
        np.asarray(lower_errors),
        np.asarray(upper_errors),
    )


def draw_fleet_bars(
    ax: mpl.axes.Axes,
    fleet_df: pd.DataFrame,
    year: str,
    city_list: list[str],
    bar_width: float,
    small: bool = False,
) -> None:
    x = np.arange(len(city_list))
    sd_col = f"Cum_{year}_sd_M"
    has_sd = sd_col in fleet_df.columns
    for scenario_idx, scenario in enumerate(FLEET_SCENARIOS):
        median, lower_error, upper_error = fleet_arrays(
            fleet_df, year, city_list, scenario
        )
        positions = x + (scenario_idx - 1) * bar_width
        ax.bar(
            positions,
            median,
            bar_width,
            color=FLEET_COLORS[scenario],
            edgecolor="none",
            zorder=3,
        )
        if has_sd and not small:
            sd_vals = np.asarray([
                float(fleet_df.loc[(fleet_df["City"] == c) & (fleet_df["Scenario"] == scenario), sd_col].iloc[0])
                for c in city_list
            ])
            ax.errorbar(
                positions,
                median,
                yerr=[lower_error, upper_error],
                fmt="none",
                ecolor="#9A9A9A",
                capsize=1.3,
                capthick=0.45,
                lw=0.55,
                zorder=4,
            )
            ax.errorbar(
                positions,
                median,
                yerr=sd_vals,
                fmt="none",
                ecolor=FLEET_ERROR_COLORS[scenario],
                capsize=0,
                lw=1.15,
                zorder=5,
            )
        else:
            ax.errorbar(
                positions,
                median,
                yerr=[lower_error, upper_error],
                fmt="none",
                ecolor=FLEET_ERROR_COLORS[scenario],
                capsize=1.6 if not small else 1.2,
                capthick=0.45,
                lw=0.45,
                zorder=5,
            )

    ax.axhline(0, color="#272727", linewidth=0.45, zorder=2)
    ax.set_xlim(-0.52, len(city_list) - 0.48)
    if not small:
        for city_idx in range(len(city_list) - 1):
            ax.axvline(city_idx + 0.5, color=GRID, linewidth=0.35, zorder=0)
    ax.set_xticks(x)
    if small:
        ax.set_xticklabels(city_list, fontsize=FS_TICK)
    else:
        ax.set_xticklabels(
            [f"{city}\n({KOPPEN[city]})" for city in city_list], fontsize=FS_TICK
        )
    ax.yaxis.set_major_formatter(FuncFormatter(format_millions))
    ax.grid(axis="y", color=GRID, linewidth=0.4, zorder=0)
    clean_axis(ax)
    ax.tick_params(axis="y", labelsize=FS_TICK)


def draw_fleet_panel(
    ax: mpl.axes.Axes,
    fleet_df: pd.DataFrame,
    year: str,
    panel_label: str,
) -> None:
    draw_fleet_bars(ax, fleet_df, year, CITIES, bar_width=0.22)
    add_panel_label(
        ax,
        panel_label,
        x=-0.16,
        y=1.02,
        figure_x=PANEL_LEFT_X if panel_label == "c" else None,
    )

    if year == "2070":
        ax.set_ylim(-850, 950)
        ax.set_yticks([-750, -500, -250, 0, 250, 500, 750])
    else:
        ax.set_ylim(-1900, 2550)
        ax.set_yticks([-1000, 0, 1000, 2000])

    inset = ax.inset_axes([0.14, 0.65, 0.42, 0.31])
    draw_fleet_bars(
        inset,
        fleet_df,
        year,
        ["AMS", "JHB", "SPO"],
        bar_width=0.22,
        small=True,
    )
    inset.set_title(
        "Small-magnitude cities",
        fontsize=FS_ANNOT,
        color="#3A3A3A",
        pad=2.5,
    )
    inset.set_facecolor("#FBFAF8")
    for spine in inset.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.4)
        spine.set_color("#A0A0A0")
    if year == "2070":
        inset.set_ylim(-30, 2)
        inset.set_yticks([-30, -20, -10, 0])
    else:
        inset.set_ylim(-75, 5)
        inset.set_yticks([-60, -40, -20, 0])


def validate_inputs(profit_df: pd.DataFrame, fleet_df: pd.DataFrame) -> None:
    required_profit = {
        "period",
        "city",
        "ssp",
        "load_driver_mean",
        "load_driver_std",
        "pv_driver_mean",
        "pv_driver_std",
        "total_net_mean",
    }
    required_fleet = {
        "City",
        "Scenario",
        "Cum_2070_lower_M",
        "Cum_2070_median_M",
        "Cum_2070_upper_M",
        "Cum_2100_lower_M",
        "Cum_2100_median_M",
        "Cum_2100_upper_M",
    }
    missing_profit = required_profit.difference(profit_df.columns)
    missing_fleet = required_fleet.difference(fleet_df.columns)
    if missing_profit:
        raise ValueError(f"Missing profit columns: {sorted(missing_profit)}")
    if missing_fleet:
        raise ValueError(f"Missing fleet columns: {sorted(missing_fleet)}")

    expected_profit_rows = len(CITIES) * len(PERIODS) * len(SSPS)
    expected_fleet_rows = len(CITIES) * len(FLEET_SCENARIOS)
    if len(profit_df) != expected_profit_rows:
        raise ValueError(
            f"Expected {expected_profit_rows} profit rows, found {len(profit_df)}"
        )
    if len(fleet_df) != expected_fleet_rows:
        raise ValueError(
            f"Expected {expected_fleet_rows} fleet rows, found {len(fleet_df)}"
        )


def build_figure(
    profit_df: pd.DataFrame, fleet_df: pd.DataFrame
) -> mpl.figure.Figure:
    configure_style()
    fig = plt.figure(figsize=FIGURE_SIZE, facecolor="white", constrained_layout=False)
    grid = fig.add_gridspec(
        nrows=3,
        ncols=1,
        height_ratios=[2.25, 1.55, 1.85],
        left=0.115,
        right=0.925,
        bottom=0.105,
        top=0.982,
        hspace=0.26,
    )

    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[1, 0])
    lower_grid = grid[2, 0].subgridspec(1, 2, wspace=0.18)
    ax_c = fig.add_subplot(lower_grid[0, 0])
    ax_d = fig.add_subplot(lower_grid[0, 1])

    position_a = ax_a.get_position()
    ax_a.set_position(
        [position_a.x0, position_a.y0, position_a.width * 0.94, position_a.height]
    )

    draw_heatmap(ax_a, profit_df)
    draw_driver_decomposition(ax_b, profit_df)
    draw_fleet_panel(ax_c, fleet_df, "2070", "c")
    draw_fleet_panel(ax_d, fleet_df, "2100", "d")

    ax_c.set_ylabel("Cumulative NPV change (million US$)", labelpad=2)

    fleet_legend = [
        Patch(facecolor=FLEET_COLORS[scenario], edgecolor="none", label=FLEET_LABELS[scenario])
        for scenario in FLEET_SCENARIOS
    ]
    if "Cum_2100_sd_M" in fleet_df.columns:
        fleet_legend.extend([
            Line2D([0], [0], color="#333333", lw=1.4, label="±1 SD (inner)"),
            Line2D([0], [0], color="#9A9A9A", lw=0.7, marker="|", ms=5, label="Fleet & deployment envelope (outer)"),
        ])
    fig.legend(
        handles=fleet_legend,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.018),
        ncol=len(fleet_legend),
        frameon=False,
        fontsize=FS_FOOT,
        handlelength=1.25,
        handleheight=0.9,
        handletextpad=0.35,
        columnspacing=1.1,
    )
    return fig


def save_outputs(fig: mpl.figure.Figure, output_base: Path) -> None:
    output_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output_base.with_suffix(".pdf"),
    )
    fig.savefig(
        output_base.with_suffix(".svg"),
    )
    fig.savefig(
        output_base.with_suffix(".png"),
        dpi=300,
    )
    fig.savefig(
        output_base.with_suffix(".tiff"),
        dpi=600,
        pil_kwargs={"compression": "tiff_lzw"},
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profit-data", required=True, type=Path)
    parser.add_argument("--fleet-data", required=True, type=Path)
    parser.add_argument(
        "--output-base",
        type=Path,
        default=Path("combined_figure") / "figure_npv_climate_combined_revised",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    profit_df = pd.read_csv(args.profit_data)
    fleet_df = pd.read_excel(
        args.fleet_data, sheet_name="Cumulative_with_Bounds"
    )
    validate_inputs(profit_df, fleet_df)
    fig = build_figure(profit_df, fleet_df)
    save_outputs(fig, args.output_base)
    plt.close(fig)


if __name__ == "__main__":
    main()
