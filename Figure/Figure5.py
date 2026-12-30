from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs


def plot_figure5(climate_csv: Path, output_base: Path) -> None:
    fs.apply_style()

    cm = pd.read_csv(climate_csv)
    kop = fs.KOPPEN
    city_order = ["AMS", "MEL", "LOA", "SZH", "SPO", "JHB"]
    ssp_map = [("SSP126", "SSP1-2.6"), ("SSP245", "SSP2-4.5"), ("SSP585", "SSP5-8.5")]
    periods = ["2026-2040", "2056-2070", "2086-2100"]
    time_x = np.array([0, 1, 2, 3])
    time_labels = ["H", "N", "M", "E"]
    ssp_style = {
        "SSP126": dict(color="#2C6494", ls="-", marker="o", face="full"),
        "SSP245": dict(color="#7F7B72", ls="--", marker="s", face="open"),
        "SSP585": dict(color="#B14242", ls="-", marker="D", face="full"),
    }

    fig = plt.figure(figsize=(fs.FIG_W, 124 * fs.MM), dpi=fs.DPI, facecolor="white")
    gs = fig.add_gridspec(
        nrows=2,
        ncols=6,
        wspace=0.22,
        hspace=0.50,
        left=0.105,
        right=0.975,
        top=0.865,
        bottom=0.125,
    )

    ssr_lo = min(-4.0, float(np.floor(cm["dSSR_rel_pct"].min() - 1.0)))
    ssr_hi = max(8.0, float(np.ceil(cm["dSSR_rel_pct"].max() + 1.2)))
    step_a = 3 if (ssr_hi - ssr_lo) <= 15 else 5
    yticks_a = np.arange(np.ceil(ssr_lo / step_a) * step_a, ssr_hi + 0.1, step_a)
    ylbl_a = [f"−{int(abs(t))}" if t < 0 else (f"+{int(t)}" if t > 0 else "0") for t in yticks_a]

    def plot_row(row_idx, col_mean, col_se, ylim, yticks, ylbl, ylabel, baseline=0.0):
        for j, city in enumerate(city_order):
            ax = fig.add_subplot(gs[row_idx, j])
            for ssp, _ in ssp_map:
                ys = [baseline]
                los = [baseline]
                his = [baseline]
                for p in periods:
                    r = cm[(cm["city"] == city) & (cm["ssp"] == ssp) & (cm["period"] == p)].iloc[0]
                    mv = float(r[col_mean])
                    ci = 1.96 * float(r[col_se])
                    ys.append(mv)
                    los.append(mv - ci)
                    his.append(mv + ci)
                st = ssp_style[ssp]
                ax.fill_between(time_x, los, his, color=st["color"], alpha=0.28, lw=0, zorder=2)
                mfc = st["color"] if st["face"] == "full" else "white"
                ax.plot(
                    time_x,
                    ys,
                    color=st["color"],
                    ls=st["ls"],
                    marker=st["marker"],
                    ms=3.4,
                    mfc=mfc,
                    mec=st["color"],
                    mew=0.75,
                    lw=1.2,
                    zorder=5,
                )
            ax.axhline(baseline, color="#3A3A3A", lw=0.4, zorder=1, alpha=0.7)
            ax.set_xticks(time_x)
            ax.set_xticklabels(time_labels, fontsize=fs.FS_TICK, color=fs.COL_TICK)
            ax.set_xlim(-0.35, 3.35)
            ax.set_ylim(*ylim)
            ax.set_yticks(yticks)
            ax.set_yticklabels(ylbl if j == 0 else [])
            ax.tick_params(axis="y", labelsize=fs.FS_TICK, length=0, colors=fs.COL_TICK, pad=2)
            ax.tick_params(axis="x", length=0, pad=2.5)
            ax.grid(axis="y", alpha=0.20, lw=0.3, zorder=0)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_linewidth(fs.LW_AXIS)
                ax.spines[sp].set_color(fs.COL_AXIS)
            if row_idx == 0:
                ax.text(
                    0.5, 1.16, city, transform=ax.transAxes, fontsize=8.4, fontweight="bold", ha="center", color=fs.COL_TEXT
                )
                ax.text(
                    0.5, 1.04, kop[city], transform=ax.transAxes, fontsize=6.8, ha="center", color=fs.COL_MUTED, fontstyle="italic"
                )
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=8.6, labelpad=3)

    plot_row(0, "dSSR_rel_pct", "dSSR_rel_se", (ssr_lo, ssr_hi), yticks_a, ylbl_a, "ΔSSR (%)", 0.0)
    plot_row(
        1,
        "CR_pct_of_hist",
        "CR_pct_se",
        (10, 112),
        [20, 40, 60, 80, 100],
        ["20", "40", "60", "80", "100"],
        "CR (% of historical)",
        100.0,
    )

    fig.text(0.030, 0.955, "a", fontsize=fs.FS_PANEL, fontweight="bold", color=fs.COL_TEXT, ha="left", va="top")
    fig.text(0.030, 0.475, "b", fontsize=fs.FS_PANEL, fontweight="bold", color=fs.COL_TEXT, ha="left", va="top")

    handles = [
        Line2D(
            [0],
            [0],
            color=ssp_style[s]["color"],
            ls=ssp_style[s]["ls"],
            marker=ssp_style[s]["marker"],
            ms=4.4,
            mfc=ssp_style[s]["color"] if ssp_style[s]["face"] == "full" else "white",
            mec=ssp_style[s]["color"],
            mew=0.75,
            lw=1.2,
            label=lbl,
        )
        for s, lbl in ssp_map
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.54, 0.018),
        ncol=3,
        fontsize=7.8,
        frameon=False,
        handlelength=2.6,
        handletextpad=0.6,
        columnspacing=2.6,
    )

    fs.save_figure(fig, output_base)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Figure 5 (SSR and operational CO2 trajectories).")
    parser.add_argument(
        "--climate-data",
        type=Path,
        required=True,
        help="CSV with columns: city, ssp, period, dSSR_rel_pct, dSSR_rel_se, CR_pct_of_hist, CR_pct_se.",
    )
    parser.add_argument(
        "--output-base",
        type=Path,
        default=Path("Figure5"),
        help="Output path prefix without extension (writes .pdf, .png, .svg).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plot_figure5(args.climate_data, args.output_base)
    print(f"Saved Figure 5 to {args.output_base}.*")


if __name__ == "__main__":
    main()
