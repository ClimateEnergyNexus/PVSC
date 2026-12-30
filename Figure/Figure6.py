from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs


def plot_figure6(sensitivity_csv: Path, output_base: Path) -> None:
    fs.apply_style()

    df = pd.read_csv(sensitivity_csv)
    cities = fs.CITIES
    city_colors = {
        "AMS": "#5BA3D0",
        "JHB": "#E89149",
        "LOA": "#5BC4A3",
        "MEL": "#E8A8C0",
        "SPO": "#F4D55E",
        "SZH": "#9C7CB9",
    }
    param_markers = {"ess_cost": "s", "pv_cost": "^", "tou_price": "o"}
    param_colors = {"ess_cost": "#E89149", "pv_cost": "#7AAE5C", "tou_price": "#5B8DC4"}
    param_label = {"ess_cost": "BESS", "pv_cost": "PV", "tou_price": "Peak TOU"}

    fig = plt.figure(figsize=(fs.FIG_W, 192 * fs.MM), dpi=fs.DPI, facecolor="white")
    outer = gridspec.GridSpec(
        2,
        1,
        figure=fig,
        height_ratios=[0.95, 1.15],
        hspace=0.40,
        top=0.960,
        bottom=0.115,
        left=0.205,
        right=0.965,
    )
    inner_b = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=outer[1], hspace=0.52, wspace=0.34)
    ax_a = fig.add_subplot(outer[0])

    scenarios = [
        ("tou_price", "+30%"),
        ("tou_price", "+20%"),
        ("tou_price", "+10%"),
        ("pv_cost", "-30%"),
        ("pv_cost", "-20%"),
        ("pv_cost", "-10%"),
        ("ess_cost", "-30%"),
        ("ess_cost", "-20%"),
        ("ess_cost", "-10%"),
    ]
    labels = [
        "Peak TOU price +30%",
        "Peak TOU price +20%",
        "Peak TOU price +10%",
        "PV cost −30%",
        "PV cost −20%",
        "PV cost −10%",
        "BESS cost −30%",
        "BESS cost −20%",
        "BESS cost −10%",
    ]
    bar_h = 0.13
    y_pos = np.arange(len(scenarios))
    max_a = 0.0
    for i, (st, sv) in enumerate(scenarios):
        for j, city in enumerate(cities):
            r = df[(df["city"] == city) & (df["type"] == st) & (df["value"] == sv)]
            if r.empty:
                continue
            val = float(r["S_rel"].iloc[0])
            max_a = max(max_a, val)
            ax_a.barh(
                y_pos[i] + (j - 2.5) * bar_h,
                val,
                height=bar_h * 0.92,
                color=city_colors[city],
                ec="white",
                lw=0.25,
                zorder=3,
            )
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(labels, fontsize=fs.FS_TICK)
    ax_a.invert_yaxis()
    ax_a.set_xlabel("NPV change relative to default parameter values (%)", fontsize=9.0, labelpad=2)
    ax_a.set_ylabel("Sensitivity scenario", fontsize=9.0, labelpad=4)
    x_top = max(12.0, float(np.ceil(max_a * 1.14 / 4.0) * 4.0))
    ax_a.set_xlim(0, x_top)
    ax_a.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax_a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}"))
    ax_a.grid(axis="x", ls="--", alpha=0.35, zorder=0)
    fs.clean_ax(ax_a)
    for y in (2.5, 5.5):
        ax_a.axhline(y, color="#BBBBBB", lw=0.45, alpha=0.7)
    ax_a.legend(
        handles=[Patch(fc=city_colors[c], label=c) for c in cities],
        loc="upper center",
        ncol=6,
        bbox_to_anchor=(0.5, -0.155),
        frameon=False,
        fontsize=8.0,
        columnspacing=2.0,
        handlelength=1.3,
    )

    city_grid = [["AMS", "JHB", "LOA"], ["MEL", "SPO", "SZH"]]
    param_order = ["ess_cost", "pv_cost", "tou_price"]
    px = {"ess_cost": 0, "pv_cost": 1, "tou_price": 2}
    mag_alpha = {"10%": 0.45, "20%": 0.72, "30%": 1.00}
    mag_size = {"10%": 15, "20%": 28, "30%": 44}

    panel_b_axes = [(fig.add_subplot(inner_b[r, c]), city_grid[r][c]) for r in range(2) for c in range(3)]
    for ax, city in panel_b_axes:
        sub = df[df["city"] == city]
        bw = float(sub[sub["type"] == "baseline"]["whole_climate_dNPV_pct"].iloc[0])
        pert = sub[sub["type"] != "baseline"]
        vals = [bw]
        for _, r in pert.iterrows():
            sv = str(r["value"]).strip()
            is_neg = sv.startswith("-") or sv.startswith("−")
            mag = sv.replace("+", "").replace("-", "").replace("−", "")
            x_p = px[r["type"]] + (-0.09 if is_neg else 0.09)
            vw = float(r["whole_climate_dNPV_pct"])
            vals.append(vw)
            col = param_colors[r["type"]]
            mk = param_markers[r["type"]]
            if is_neg:
                ax.scatter(
                    x_p,
                    vw,
                    marker=mk,
                    fc="white",
                    ec=col,
                    lw=1.05,
                    alpha=mag_alpha.get(mag, 0.7),
                    s=mag_size.get(mag, 26),
                    zorder=4,
                )
            else:
                ax.scatter(
                    x_p,
                    vw,
                    marker=mk,
                    fc=col,
                    ec="white",
                    lw=0.35,
                    alpha=mag_alpha.get(mag, 0.7),
                    s=mag_size.get(mag, 26),
                    zorder=5,
                )
        ax.axhline(bw, color="#777777", lw=0.6, ls="--", alpha=0.8, zorder=2)
        span = max(max(vals) - min(vals), 0.30)
        ax.set_ylim(min(vals) - span * 0.38, max(vals) + span * 0.38)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels([param_label[p] for p in param_order], fontsize=7.4)
        ax.set_xlim(-0.55, 2.55)
        ax.set_title(city, fontsize=8.8, fontweight="bold", color=fs.COL_TEXT, pad=4)
        fs.clean_ax(ax, grid_axis="y")

    fig.text(0.055, 0.285, "Climate-induced NPV change (%)", rotation=90, va="center", ha="center", fontsize=9.0)
    fig.canvas.draw()
    for ax_ref, lab in [(ax_a, "a"), (panel_b_axes[0][0], "b")]:
        bb = ax_ref.get_position()
        fig.text(0.025, bb.y1 + 0.012, lab, fontsize=fs.FS_PANEL, fontweight="bold", color=fs.COL_TEXT)

    leg_b1 = [
        Line2D([0], [0], marker="s", color="w", mfc=param_colors["ess_cost"], mec="none", ms=5.5, label="BESS cost"),
        Line2D([0], [0], marker="^", color="w", mfc=param_colors["pv_cost"], mec="none", ms=5.8, label="PV cost"),
        Line2D([0], [0], marker="o", color="w", mfc=param_colors["tou_price"], mec="none", ms=5.5, label="Peak TOU price"),
    ]
    leg_b2 = [
        Line2D([0], [0], marker="o", color="w", mfc="white", mec="#444444", mew=1.1, ms=5.4, label="Decrease (−)"),
        Line2D([0], [0], marker="o", color="w", mfc="#444444", mec="none", ms=5.4, label="Increase (+)"),
        Line2D([0], [0], marker="o", color="w", mfc="#444444", alpha=0.45, ms=3.6, label="10%"),
        Line2D([0], [0], marker="o", color="w", mfc="#444444", alpha=0.72, ms=5.2, label="20%"),
        Line2D([0], [0], marker="o", color="w", mfc="#444444", alpha=1.00, ms=6.8, label="30%"),
    ]
    fig.legend(
        handles=leg_b1,
        loc="lower center",
        bbox_to_anchor=(0.56, 0.040),
        ncol=3,
        fontsize=7.6,
        frameon=False,
        columnspacing=1.8,
        handletextpad=0.30,
    )
    fig.legend(
        handles=leg_b2,
        loc="lower center",
        bbox_to_anchor=(0.56, 0.010),
        ncol=5,
        fontsize=7.4,
        frameon=False,
        columnspacing=1.3,
        handletextpad=0.25,
    )

    fs.save_figure(fig, output_base)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Figure 6 (techno-economic sensitivity analysis).")
    parser.add_argument(
        "--sensitivity-data",
        type=Path,
        required=True,
        help="CSV with columns: city, type, value, S_rel, whole_climate_dNPV_pct.",
    )
    parser.add_argument(
        "--output-base",
        type=Path,
        default=Path("Figure6"),
        help="Output path prefix without extension (writes .pdf, .png, .svg).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plot_figure6(args.sensitivity_data, args.output_base)
    print(f"Saved Figure 6 to {args.output_base}.*")


if __name__ == "__main__":
    main()
