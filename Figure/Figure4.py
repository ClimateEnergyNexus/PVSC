from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs


def plot_figure4(climate_csv: Path, citywide_csv: Path, output_base: Path) -> None:
    fs.apply_style()

    cities = fs.CITIES
    kop = fs.KOPPEN
    periods = ["2026-2040", "2056-2070", "2086-2100"]
    period_labels = [
        "Near future (2026–2040)",
        "Mid-century (2056–2070)",
        "End of century (2086–2100)",
    ]
    ssps = ["SSP126", "SSP245", "SSP585"]
    ssp_labels = {"SSP126": "SSP1-2.6", "SSP245": "SSP2-4.5", "SSP585": "SSP5-8.5"}
    load_colors = {"SSP126": "#C8DAEC", "SSP245": "#7BA3C8", "SSP585": "#2E5780"}
    pv_colors = {"SSP126": "#F6D5BD", "SSP245": "#E89B68", "SSP585": "#A0532E"}
    fleet_colors = {"SSP126": "#7BA3C8", "SSP245": "#D6A267", "SSP585": "#B85454"}
    heatmap_colors = [
        "#8B2A2A", "#B85454", "#D88B8B", "#EBB8B8", "#F5DADA", "#FBECEC", "#FFFFFF",
        "#EAF0F6", "#D4E1ED", "#A8C3DC", "#7BA3C8", "#4F7DAE", "#2A578A",
    ]
    heatmap_cmap = LinearSegmentedColormap.from_list("pvsc_rb", heatmap_colors, N=256)

    cm_df = pd.read_csv(climate_csv)
    mc_df = pd.read_csv(citywide_csv)
    vmax_hm = float(np.ceil(max(6.0, np.abs(cm_df["whole_pct"]).max()) / 2.0) * 2.0)
    heatmap_norm = TwoSlopeNorm(vmin=-vmax_hm, vcenter=0.0, vmax=vmax_hm)

    fig = plt.figure(figsize=(180 * fs.MM, 240 * fs.MM), dpi=fs.DPI, facecolor="white")
    grid = fig.add_gridspec(
        nrows=3,
        ncols=1,
        height_ratios=[1.92, 1.82, 1.98],
        left=0.105,
        right=0.925,
        bottom=0.088,
        top=0.978,
        hspace=0.25,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[1, 0])
    low_grid = grid[2, 0].subgridspec(1, 2, wspace=0.25)
    ax_c = fig.add_subplot(low_grid[0, 0])
    ax_d = fig.add_subplot(low_grid[0, 1])

    pos_a = ax_a.get_position()
    ax_a.set_position([pos_a.x0, pos_a.y0 - 0.015, pos_a.width * 0.94, pos_a.height])
    pos_b = ax_b.get_position()
    ax_b.set_position([pos_b.x0, pos_b.y0 + 0.012, pos_b.width, pos_b.height])

    cell_w, cell_h = 0.94, 0.82
    col_gap, group_gap, row_gap = 0.06, 0.24, 0.08
    x_pos = lambda col: (col // 3) * (3 * cell_w + 2 * col_gap + group_gap) + (col % 3) * (cell_w + col_gap)
    y_pos = lambda row: (len(cities) - row - 1) * (cell_h + row_gap)

    for g, plab in enumerate(period_labels):
        xs = g * (3 * cell_w + 2 * col_gap + group_gap)
        bw = 3 * cell_w + 2 * col_gap
        ax_a.add_patch(
            FancyBboxPatch((xs, 6.27), bw, 0.38, boxstyle="round,pad=0,rounding_size=0.075", lw=0, fc="#F2EEE8")
        )
        ax_a.text(xs + bw / 2, 6.46, plab, ha="center", va="center", fontsize=8.2, color="#3A3A3A", fontweight="bold")
    for g in range(3):
        for si, ssp in enumerate(ssps):
            ax_a.text(
                x_pos(g * 3 + si) + cell_w / 2,
                5.98,
                ssp_labels[ssp],
                ha="center",
                va="center",
                fontsize=7.5,
                color=fs.COL_MUTED,
            )

    for r_i, city in enumerate(cities):
        for p_i, period in enumerate(periods):
            for s_i, ssp in enumerate(ssps):
                val = float(
                    cm_df[
                        (cm_df["city"] == city) & (cm_df["period"] == period) & (cm_df["ssp"] == ssp)
                    ]["whole_pct"].iloc[0]
                )
                x, y = x_pos(p_i * 3 + s_i), y_pos(r_i)
                ax_a.add_patch(
                    FancyBboxPatch(
                        (x, y),
                        cell_w,
                        cell_h,
                        boxstyle="round,pad=0,rounding_size=0.075",
                        lw=0,
                        facecolor=heatmap_cmap(heatmap_norm(np.clip(val, -vmax_hm, vmax_hm))),
                    )
                )
                val_r = round(val, 1)
                sign = "+" if val_r > 0 else ("−" if val_r < 0 else "")
                ax_a.text(
                    x + cell_w / 2,
                    y + cell_h / 2,
                    f"{sign}{abs(val_r):.1f}",
                    ha="center",
                    va="center",
                    fontsize=8.0,
                    fontweight="bold",
                    color="white" if abs(val) > vmax_hm * 0.55 else fs.COL_TEXT,
                )
    for r_i, city in enumerate(cities):
        y = y_pos(r_i) + cell_h / 2
        ax_a.text(-0.20, y + 0.13, city, ha="right", va="center", fontsize=8.2, fontweight="bold", color=fs.COL_TEXT, clip_on=False)
        ax_a.text(-0.20, y - 0.18, f"({kop[city]})", ha="right", va="center", fontsize=7.2, color="#888888", clip_on=False)

    total_w = 3 * (3 * cell_w + 2 * col_gap + group_gap) - group_gap
    ax_a.set_xlim(0, total_w)
    ax_a.set_ylim(-0.25, 6.82)
    ax_a.axis("off")
    hb = (y_pos(len(cities) - 1) + 0.25) / 7.07
    ht = (y_pos(0) + cell_h + 0.25) / 7.07
    cax = ax_a.inset_axes([1.05, hb, 0.024, ht - hb])
    cax.imshow(
        np.linspace(-vmax_hm, vmax_hm, 256).reshape(-1, 1),
        cmap=heatmap_cmap,
        norm=heatmap_norm,
        aspect="auto",
        extent=[0, 1, -vmax_hm, vmax_hm],
        origin="lower",
    )
    cax.set_xticks([])
    ticks_c = [-vmax_hm, -vmax_hm / 2, 0, vmax_hm / 2, vmax_hm]
    cax.set_yticks(ticks_c)
    cax.set_yticklabels(
        [f"−{int(abs(t))}" if t < 0 else (f"+{int(t)}" if t > 0 else "0") for t in ticks_c],
        fontsize=7.8,
    )
    cax.yaxis.tick_left()
    cax.yaxis.set_label_position("right")
    for sp in ("top", "bottom", "right"):
        cax.spines[sp].set_visible(False)
    cax.set_ylabel("Whole-station ΔNPV (%)", rotation=270, fontsize=8.8, color=fs.COL_AXIS, labelpad=11)

    end_df = cm_df[cm_df["period"] == "2086-2100"].copy()
    x_city = np.arange(len(cities))
    ssp_offs = np.array([-0.26, 0.0, 0.26])
    bw, gap = 0.105, 0.012
    all_b: list[float] = []
    for ci, city in enumerate(cities):
        sub = end_df[end_df["city"] == city]
        for si, ssp in enumerate(ssps):
            r = sub[sub["ssp"] == ssp].iloc[0]
            ctr = x_city[ci] + ssp_offs[si]
            xl = ctr - bw / 2 - gap / 2
            xp = ctr + bw / 2 + gap / 2
            lv = float(r["whole_load_pct"])
            pv = float(r["whole_pv_pct"])
            nv = float(r["whole_pct"])
            lci = 1.96 * float(r["whole_load_se"])
            pci = 1.96 * float(r["whole_pv_se"])
            ax_b.bar(xl, lv, width=bw, color=load_colors[ssp], ec="none", zorder=3)
            ax_b.errorbar(xl, lv, yerr=lci, fmt="none", ecolor="#444444", lw=0.65, capsize=1.3, capthick=0.55, zorder=4)
            ax_b.bar(xp, pv, width=bw, color=pv_colors[ssp], ec="none", zorder=3)
            ax_b.errorbar(xp, pv, yerr=pci, fmt="none", ecolor="#6E3B18", lw=0.65, capsize=1.3, capthick=0.55, zorder=4)
            ax_b.scatter(ctr, nv, marker="D", s=16, color="#1A1A1A", ec="white", lw=0.35, zorder=10)
            all_b.extend([lv - lci, lv + lci, pv - pci, pv + pci, nv])
        if ci < len(cities) - 1:
            ax_b.axvline(ci + 0.5, color="#E6E6E6", lw=0.4, zorder=0)
    ax_b.axhline(0, color="#272727", lw=0.55, zorder=2)
    ax_b.set_xticks(x_city)
    ax_b.set_xticklabels([f"{c}\n({kop[c]})" for c in cities], fontsize=8.0)
    ax_b.set_xlim(-0.52, len(cities) - 0.48)
    ax_b.set_ylim(float(np.floor(min(all_b) - 1.5)), float(np.ceil(max(all_b) + 3.0)))
    ax_b.set_ylabel("Contribution to NPV change (%)", fontsize=8.8, labelpad=3)
    fs.clean_ax(ax_b, grid_axis="y")
    ax_b.tick_params(axis="x", length=0)

    trans_b = ax_b.transAxes
    y_r1, y_r2 = 0.94, 0.85
    ax_b.text(0.015, y_r1, "Load driver:", transform=trans_b, fontsize=7.8, fontweight="bold", color="#2E5780", va="center", ha="left")
    ax_b.text(0.015, y_r2, "PV driver:", transform=trans_b, fontsize=7.8, fontweight="bold", color="#A0532E", va="center", ha="left")
    for si, ssp in enumerate(ssps):
        xs = [0.165, 0.295, 0.425][si]
        ax_b.add_patch(plt.Rectangle((xs, y_r1 - 0.022), 0.018, 0.044, transform=trans_b, fc=load_colors[ssp], ec="none", clip_on=False))
        ax_b.text(xs + 0.024, y_r1, ssp_labels[ssp], transform=trans_b, fontsize=7.5, color=fs.COL_TEXT, va="center", ha="left")
        ax_b.add_patch(plt.Rectangle((xs, y_r2 - 0.022), 0.018, 0.044, transform=trans_b, fc=pv_colors[ssp], ec="none", clip_on=False))
        ax_b.text(xs + 0.024, y_r2, ssp_labels[ssp], transform=trans_b, fontsize=7.5, color=fs.COL_TEXT, va="center", ha="left")
    ax_b.plot(0.585, (y_r1 + y_r2) / 2.0, marker="D", ms=4.2, mfc="#1A1A1A", mec="white", mew=0.35, ls="none", transform=trans_b, clip_on=False)
    ax_b.text(0.602, (y_r1 + y_r2) / 2.0, "Net contribution", transform=trans_b, fontsize=7.6, color=fs.COL_TEXT, va="center", ha="left")

    fmt_m = lambda val, _: f"{val / 1000:.1f}k" if abs(val) >= 1000 else f"{val:.0f}"

    def draw_horizon(ax, horizon: int, add_ylabel: bool = False) -> None:
        x = np.arange(len(cities))
        w = 0.24
        all_v: list[float] = []
        for si, ssp in enumerate(ssps):
            means, meds, mclos, mchis = [], [], [], []
            for c in cities:
                mr = mc_df[(mc_df["ssp"] == ssp) & (mc_df["city"] == c) & (mc_df["horizon"] == horizon)].iloc[0]
                m = float(mr["point_M"])
                md = float(mr["median_M"])
                mcl = float(mr["p2_5_M"])
                mch = float(mr["p97_5_M"])
                means.append(m)
                meds.append(md)
                mclos.append(mcl)
                mchis.append(mch)
                all_v.extend([m, md, mcl, mch])
            pos = x + (si - 1) * w
            ax.bar(pos, means, width=w, color=fleet_colors[ssp], ec="none", zorder=3)
            ax.errorbar(
                pos,
                means,
                yerr=[
                    np.maximum(0.0, np.array(means) - np.array(mclos)),
                    np.maximum(0.0, np.array(mchis) - np.array(means)),
                ],
                fmt="none",
                ecolor="#444444",
                lw=0.65,
                capsize=1.3,
                capthick=0.55,
                zorder=5,
            )
            ax.scatter(pos, meds, marker="D", s=10, fc="white", ec="#222222", lw=0.55, zorder=6)
        ax.axhline(0, color="#272727", lw=0.5, zorder=2)
        for ci in range(len(cities) - 1):
            ax.axvline(ci + 0.5, color="#E6E6E6", lw=0.35, zorder=0)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{c}\n({kop[c]})" for c in cities], fontsize=7.6)
        ax.set_xlim(-0.52, len(cities) - 0.48)
        lo_y, hi_y = min(all_v), max(all_v)
        ax.set_ylim(lo_y - abs(lo_y) * 0.14 - 30, hi_y + abs(hi_y) * 0.16 + 30)
        ax.yaxis.set_major_formatter(FuncFormatter(fmt_m))
        if add_ylabel:
            ax.set_ylabel("Sum of annualized NPV differences (million US$)", fontsize=8.8, labelpad=2)
        fs.clean_ax(ax, grid_axis="y")
        ax.tick_params(axis="x", length=0)

        ins = ax.inset_axes([0.13, 0.56, 0.44, 0.36])
        sm_cities = ["AMS", "JHB", "SPO"]
        xs_in = np.arange(len(sm_cities))
        sm_v: list[float] = []
        for si, ssp in enumerate(ssps):
            ms, mclos, mchis = [], [], []
            for c in sm_cities:
                mr = mc_df[(mc_df["ssp"] == ssp) & (mc_df["city"] == c) & (mc_df["horizon"] == horizon)].iloc[0]
                m = float(mr["point_M"])
                mcl = float(mr["p2_5_M"])
                mch = float(mr["p97_5_M"])
                ms.append(m)
                mclos.append(mcl)
                mchis.append(mch)
                sm_v.extend([m, mcl, mch])
            ins.bar(xs_in + (si - 1) * w, ms, width=w, color=fleet_colors[ssp], ec="none", zorder=3)
            ins.errorbar(
                xs_in + (si - 1) * w,
                ms,
                yerr=[
                    np.maximum(0.0, np.array(ms) - np.array(mclos)),
                    np.maximum(0.0, np.array(mchis) - np.array(ms)),
                ],
                fmt="none",
                ecolor="#444444",
                lw=0.5,
                capsize=0.9,
                capthick=0.4,
                zorder=4,
            )
        ins.axhline(0, color="#272727", lw=0.4)
        ins.set_xticks(xs_in)
        ins.set_xticklabels(sm_cities, fontsize=6.8)
        ins.set_ylim(min(sm_v) * 1.18 - 2, max(max(sm_v) * 1.22 + 2, 5))
        ins.tick_params(axis="y", labelsize=6.5, length=1.5)
        ins.tick_params(axis="x", length=0)
        ins.set_title("Small-magnitude cities", fontsize=6.6, color="#3A3A3A", pad=2)
        ins.set_facecolor("#FBFAF8")
        for sp in ins.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.4)
            sp.set_color("#A0A0A0")

    draw_horizon(ax_c, 2070, add_ylabel=True)
    draw_horizon(ax_d, 2100, add_ylabel=False)

    fig.legend(
        handles=[Patch(fc=fleet_colors[s], label=ssp_labels[s]) for s in ssps]
        + [
            Line2D(
                [0],
                [0],
                marker="D",
                ls="none",
                ms=3.8,
                mfc="white",
                mec="#222222",
                mew=0.6,
                label="MC median (with 95% UI)",
            )
        ],
        loc="lower center",
        bbox_to_anchor=(0.52, 0.014),
        ncol=4,
        fontsize=7.4,
        frameon=False,
        handlelength=1.4,
        handletextpad=0.4,
        columnspacing=1.0,
    )

    fig.canvas.draw()
    for ax_ref, lab, fx in [(ax_a, "a", 0.022), (ax_b, "b", 0.022), (ax_c, "c", 0.022), (ax_d, "d", None)]:
        bb = ax_ref.get_position()
        lx = fx if fx is not None else (bb.x0 - 0.042)
        fig.text(
            lx,
            bb.y1 + 0.010,
            lab,
            fontsize=fs.FS_PANEL,
            fontweight="bold",
            color=fs.COL_TEXT,
            ha="left",
            va="bottom",
        )

    fs.save_figure(fig, output_base)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Figure 4 (climate economic impacts and citywide scaling).")
    parser.add_argument(
        "--climate-data",
        type=Path,
        required=True,
        help="CSV with columns: city, period, ssp, whole_pct, whole_load_pct, whole_pv_pct, whole_load_se, whole_pv_se.",
    )
    parser.add_argument(
        "--citywide-data",
        type=Path,
        required=True,
        help="CSV with columns: ssp, city, horizon, point_M, median_M, p2_5_M, p97_5_M.",
    )
    parser.add_argument(
        "--output-base",
        type=Path,
        default=Path("Figure4"),
        help="Output path prefix without extension (writes .pdf, .png, .svg).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plot_figure4(args.climate_data, args.citywide_data, args.output_base)
    print(f"Saved Figure 4 to {args.output_base}.*")


if __name__ == "__main__":
    main()
