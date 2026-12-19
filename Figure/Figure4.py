from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs


r"""
Figure 4 — climate-induced PVSC NPV changes and citywide conditional valuations.

Panels
  a: Mean whole-project NPV change (%) across 6 cities x 3 periods x 3 SSPs.
  b: End-of-century driver decomposition (load, PV, net contribution).
  c: Conditional citywide cumulative NPV change through 2070 with a 95% UI,
     plus an inset for AMS/JHB/SPO.
  d: Conditional citywide cumulative NPV change through 2100 with a 95% UI,
     plus an inset for AMS/JHB/SPO.

The 95% uncertainty interval (UI) is from the Monte Carlo simulations covering
station sampling, techno-economic and deployment uncertainty. It excludes
inter-GCM spread and heat-pump share, which are reported separately.
"""

CITIES = fs.CITIES
KOPPEN = fs.KOPPEN
PERIODS = ["2026-2040", "2056-2070", "2086-2100"]
PERIOD_LABELS = ["Near future (2026–2040)", "Mid-century (2056–2070)", "End of century (2086–2100)"]
SSPS = ["SSP126", "SSP245", "SSP585"]
SSP_LABELS = {"SSP126": "SSP1-2.6", "SSP245": "SSP2-4.5", "SSP585": "SSP5-8.5"}

LOAD_COLORS = {"SSP126": "#C8DAEC", "SSP245": "#7BA3C8", "SSP585": "#2E5780"}
PV_COLORS = {"SSP126": "#F6D5BD", "SSP245": "#E89B68", "SSP585": "#A0532E"}
FLEET_COLORS = {"SSP126": "#7BA3C8", "SSP245": "#D6A267", "SSP585": "#B85454"}
FLEET_ERR_DARK = {"SSP126": "#2C557E", "SSP245": "#8A5E24", "SSP585": "#7A2828"}

HEATMAP_COLORS = [
    "#8B2A2A", "#B85454", "#D88B8B", "#EBB8B8", "#F5DADA", "#FBECEC",
    "#FFFFFF",
    "#EAF0F6", "#D4E1ED", "#A8C3DC", "#7BA3C8", "#4F7DAE", "#2A578A",
]
HEATMAP_CMAP = LinearSegmentedColormap.from_list("pvsc_rb", HEATMAP_COLORS, N=256)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profit-data", required=True, type=Path,
                        help="v2_climate_impact_summary.csv")
    parser.add_argument("--citywide-data", required=True, type=Path,
                        help="v2_citywide_conditional_2070_2100.csv")
    parser.add_argument("--ui-data", required=True, type=Path,
                        help="mc_nogcm_nohp_summary.csv")
    parser.add_argument("--output-base", type=Path,
                        default=Path("figure4_climate_npv"))
    return parser.parse_args()


def main() -> None:
    fs.apply_style()
    args = parse_args()
    cm_df = pd.read_csv(args.profit_data)
    cw_df = pd.read_csv(args.citywide_data)
    mc_df = pd.read_csv(args.ui_data)
    OUT_BASE = args.output_base

    # Auto-calibrate heatmap color ceiling cleanly
    vmax_hm = float(np.ceil(max(6.0, np.abs(cm_df["whole_pct"]).max()) / 2.0) * 2.0)
    HEATMAP_NORM = TwoSlopeNorm(vmin=-vmax_hm, vcenter=0.0, vmax=vmax_hm)

    fig = plt.figure(figsize=(180 * fs.MM, 240 * fs.MM), dpi=fs.DPI, facecolor="white")
    grid = fig.add_gridspec(
        nrows=3, ncols=1,
        height_ratios=[1.92, 1.82, 1.98],
        left=0.105, right=0.925, bottom=0.088, top=0.978, hspace=0.25,
    )

    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[1, 0])
    low_grid = grid[2, 0].subgridspec(1, 2, wspace=0.25)
    ax_c = fig.add_subplot(low_grid[0, 0])
    ax_d = fig.add_subplot(low_grid[0, 1])

    # ---- Panel a: Whole-project NPV change (%) heatmap ----
    pos_a = ax_a.get_position()
    ax_a.set_position([pos_a.x0, pos_a.y0 - 0.015, pos_a.width * 0.94, pos_a.height])
    pos_b = ax_b.get_position()
    ax_b.set_position([pos_b.x0, pos_b.y0 + 0.012, pos_b.width, pos_b.height])

    cell_w, cell_h = 0.94, 0.82
    col_gap, group_gap, row_gap = 0.06, 0.24, 0.08

    def x_pos(col):
        g, w = divmod(col, 3)
        return g * (3 * cell_w + 2 * col_gap + group_gap) + w * (cell_w + col_gap)

    def y_pos(row):
        return (len(CITIES) - row - 1) * (cell_h + row_gap)

    for g, plab in enumerate(PERIOD_LABELS):
        xs = g * (3 * cell_w + 2 * col_gap + group_gap)
        bw = 3 * cell_w + 2 * col_gap
        ax_a.add_patch(FancyBboxPatch((xs, 6.27), bw, 0.38, boxstyle="round,pad=0,rounding_size=0.075", lw=0, fc="#F2EEE8"))
        ax_a.text(xs + bw / 2, 6.46, plab, ha="center", va="center", fontsize=8.2, color="#3A3A3A", fontweight="bold")

    for g in range(3):
        for si, ssp in enumerate(SSPS):
            ax_a.text(x_pos(g * 3 + si) + cell_w / 2, 5.98, SSP_LABELS[ssp], ha="center", va="center", fontsize=7.5, color=fs.COL_MUTED)

    for r_i, city in enumerate(CITIES):
        for p_i, period in enumerate(PERIODS):
            for s_i, ssp in enumerate(SSPS):
                row = cm_df[(cm_df["city"] == city) & (cm_df["period"] == period) & (cm_df["ssp"] == ssp)]
                if row.empty: continue
                val = float(row["whole_pct"].iloc[0])
                x, y = x_pos(p_i * 3 + s_i), y_pos(r_i)
                ax_a.add_patch(FancyBboxPatch((x, y), cell_w, cell_h, boxstyle="round,pad=0,rounding_size=0.075", lw=0,
                                              facecolor=HEATMAP_CMAP(HEATMAP_NORM(np.clip(val, -vmax_hm, vmax_hm)))))
                sign = "+" if val > 0 else ("−" if val < 0 else "")
                ax_a.text(x + cell_w / 2, y + cell_h / 2, f"{sign}{abs(val):.1f}", ha="center", va="center",
                          fontsize=8.0, fontweight="bold", color="white" if abs(val) > vmax_hm * 0.55 else fs.COL_TEXT)

    for r_i, city in enumerate(CITIES):
        y = y_pos(r_i) + cell_h / 2
        ax_a.text(-0.20, y + 0.13, city, ha="right", va="center", fontsize=8.2, fontweight="bold", color=fs.COL_TEXT, clip_on=False)
        ax_a.text(-0.20, y - 0.18, f"({KOPPEN[city]})", ha="right", va="center", fontsize=7.2, color="#888888", clip_on=False)

    total_w = 3 * (3 * cell_w + 2 * col_gap + group_gap) - group_gap
    ax_a.set_xlim(0, total_w)
    ax_a.set_ylim(-0.25, 6.82)
    ax_a.axis("off")

    hb = (y_pos(len(CITIES) - 1) + 0.25) / 7.07
    ht = (y_pos(0) + cell_h + 0.25) / 7.07
    cax = ax_a.inset_axes([1.05, hb, 0.024, ht - hb])
    cax.imshow(np.linspace(-vmax_hm, vmax_hm, 256).reshape(-1, 1), cmap=HEATMAP_CMAP, norm=HEATMAP_NORM, aspect="auto",
               extent=[0, 1, -vmax_hm, vmax_hm], origin="lower")
    cax.set_xticks([])
    ticks_c = [-vmax_hm, -vmax_hm / 2, 0, vmax_hm / 2, vmax_hm]
    cax.set_yticks(ticks_c)
    cax.set_yticklabels([f"−{int(abs(t))}" if t < 0 else (f"+{int(t)}" if t > 0 else "0") for t in ticks_c], fontsize=7.8)
    cax.yaxis.tick_left()
    cax.yaxis.set_label_position("right")
    for sp in ("top", "bottom", "right"):
        cax.spines[sp].set_visible(False)
    cax.set_ylabel("Whole-project ΔNPV (%)", rotation=270, fontsize=8.8, color=fs.COL_AXIS, labelpad=11)

    # ---- Panel b: Original single-column Load vs PV driver decomposition (End of century) ----
    end_df = cm_df[cm_df["period"] == "2086-2100"].copy()
    x_city = np.arange(len(CITIES))
    ssp_offs = np.array([-0.26, 0.0, 0.26])
    bw, gap = 0.105, 0.012

    all_b = []
    for ci, city in enumerate(CITIES):
        sub = end_df[end_df["city"] == city]
        for si, ssp in enumerate(SSPS):
            r = sub[sub["ssp"] == ssp].iloc[0]
            ctr = x_city[ci] + ssp_offs[si]
            xl = ctr - bw / 2 - gap / 2
            xp = ctr + bw / 2 + gap / 2
            lv, pv, nv = float(r["whole_load_pct"]), float(r["whole_pv_pct"]), float(r["whole_pct"])
            # Use exact 95% station-level CI (1.96 * SE), matching original Fig. 4b tight visual weight
            lci, pci = 1.96 * float(r["whole_load_se"]), 1.96 * float(r["whole_pv_se"])
            ax_b.bar(xl, lv, width=bw, color=LOAD_COLORS[ssp], ec="none", zorder=3)
            ax_b.errorbar(xl, lv, yerr=lci, fmt="none", ecolor="#444444", lw=0.65, capsize=1.3, capthick=0.55, zorder=4)
            ax_b.bar(xp, pv, width=bw, color=PV_COLORS[ssp], ec="none", zorder=3)
            ax_b.errorbar(xp, pv, yerr=pci, fmt="none", ecolor="#6E3B18", lw=0.65, capsize=1.3, capthick=0.55, zorder=4)
            ax_b.scatter(ctr, nv, marker="D", s=16, color="#1A1A1A", ec="white", lw=0.35, zorder=10)
            all_b.extend([lv - lci, lv + lci, pv - pci, pv + pci, nv])
        if ci < len(CITIES) - 1:
            ax_b.axvline(ci + 0.5, color="#E6E6E6", lw=0.4, zorder=0)

    ax_b.axhline(0, color="#272727", lw=0.55, zorder=2)
    ax_b.set_xticks(x_city)
    ax_b.set_xticklabels([f"{c}\n({KOPPEN[c]})" for c in CITIES], fontsize=8.0)
    ax_b.set_xlim(-0.52, len(CITIES) - 0.48)
    ylo_b = np.floor(min(all_b) - 1.2)
    yhi_b = np.ceil(max(all_b) + 2.6)
    ax_b.set_ylim(ylo_b, yhi_b + 0.6)
    ax_b.set_ylabel("Contribution to NPV change (%)", fontsize=8.8, labelpad=3)
    fs.clean_ax(ax_b, grid_axis="y")
    ax_b.tick_params(axis="x", length=0)

    # Exact original Figure 4b two-row frameless inline legend:
    # Row 1: Load driver: [SSP1-2.6] [SSP2-4.5] [SSP5-8.5]   ◆ Net contribution
    # Row 2: PV driver:   [SSP1-2.6] [SSP2-4.5] [SSP5-8.5]
    trans_b = ax_b.transAxes
    y_r1, y_r2 = 0.94, 0.85
    ax_b.text(0.015, y_r1, "Load driver:", transform=trans_b, fontsize=7.8, fontweight="bold", color="#2E5780", va="center", ha="left")
    ax_b.text(0.015, y_r2, "PV driver:", transform=trans_b, fontsize=7.8, fontweight="bold", color="#A0532E", va="center", ha="left")
    x_sw = [0.165, 0.295, 0.425]
    for si, ssp in enumerate(SSPS):
        xs = x_sw[si]
        ax_b.add_patch(plt.Rectangle((xs, y_r1 - 0.022), 0.018, 0.044, transform=trans_b, fc=LOAD_COLORS[ssp], ec="none", clip_on=False))
        ax_b.text(xs + 0.024, y_r1, SSP_LABELS[ssp], transform=trans_b, fontsize=7.5, color=fs.COL_TEXT, va="center", ha="left")
        ax_b.add_patch(plt.Rectangle((xs, y_r2 - 0.022), 0.018, 0.044, transform=trans_b, fc=PV_COLORS[ssp], ec="none", clip_on=False))
        ax_b.text(xs + 0.024, y_r2, SSP_LABELS[ssp], transform=trans_b, fontsize=7.5, color=fs.COL_TEXT, va="center", ha="left")
    ax_b.plot(0.585, (y_r1 + y_r2) / 2.0, marker="D", ms=4.2, mfc="#1A1A1A", mec="white", mew=0.35, ls="none", transform=trans_b, clip_on=False)
    ax_b.text(0.602, (y_r1 + y_r2) / 2.0, "Net contribution", transform=trans_b, fontsize=7.6, color=fs.COL_TEXT, va="center", ha="left")

    # ---- Panels c (2070) & d (2100): Reconciled citywide cumulative whole-project NPV ----
    def fmt_m(val, _):
        if abs(val) >= 1000:
            return f"{val / 1000:.1f}k"
        return f"{val:.0f}"

    def draw_horizon(ax, horizon, title, add_ylabel=False):
        sub_h = cw_df[cw_df["horizon"] == horizon]
        x = np.arange(len(CITIES))
        w = 0.24
        all_v = []
        for si, ssp in enumerate(SSPS):
            means, mclos, mchis = [], [], []
            for c in CITIES:
                r = sub_h[(sub_h["city"] == c) & (sub_h["ssp"] == ssp)].iloc[0]
                m = float(r["whole_cum_r0_M"])
                mr = mc_df[(mc_df["ssp"] == ssp) & (mc_df["city"] == c) & (mc_df["horizon"] == horizon)].iloc[0]
                mcl, mch = float(mr["p2_5_M"]), float(mr["p97_5_M"])
                means.append(m); mclos.append(mcl); mchis.append(mch)
                all_v.extend([m, mcl, mch])
            pos = x + (si - 1) * w
            ax.bar(pos, means, width=w, color=FLEET_COLORS[ssp], ec="none", zorder=3)
            ax.errorbar(pos, means,
                        yerr=[np.array(means) - np.array(mclos), np.array(mchis) - np.array(means)],
                        fmt="none", ecolor="#444444", lw=0.65, capsize=1.3, capthick=0.55, zorder=5)

        ax.axhline(0, color="#272727", lw=0.5, zorder=2)
        for ci in range(len(CITIES) - 1):
            ax.axvline(ci + 0.5, color="#E6E6E6", lw=0.35, zorder=0)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{c}\n({KOPPEN[c]})" for c in CITIES], fontsize=7.6)
        ax.set_xlim(-0.52, len(CITIES) - 0.48)
        lo_y, hi_y = min(all_v), max(all_v)
        pad_lo = abs(lo_y) * 0.14 + 50
        pad_hi = abs(hi_y) * 0.15 + 50
        ax.set_ylim(lo_y - pad_lo, hi_y + pad_hi)
        ax.yaxis.set_major_formatter(FuncFormatter(fmt_m))
        if title:
            ax.set_title(title, fontsize=8.6, fontweight="bold", color=fs.COL_TEXT, pad=4)
        if add_ylabel:
            ax.set_ylabel("Cumulative NPV change (million US$)", fontsize=8.8, labelpad=2)
        fs.clean_ax(ax, grid_axis="y")
        ax.tick_params(axis="x", length=0)

        # Small-magnitude cities inset (AMS, JHB, SPO) cleanly inside upper-left whitespace
        ins = ax.inset_axes([0.13, 0.56, 0.44, 0.36])
        sm_cities = ["AMS", "JHB", "SPO"]
        xs = np.arange(len(sm_cities))
        sm_v = []
        for si, ssp in enumerate(SSPS):
            ms, mclos, mchis = [], [], []
            for c in sm_cities:
                r = sub_h[(sub_h["city"] == c) & (sub_h["ssp"] == ssp)].iloc[0]
                m = float(r["whole_cum_r0_M"])
                mr = mc_df[(mc_df["ssp"] == ssp) & (mc_df["city"] == c) & (mc_df["horizon"] == horizon)].iloc[0]
                mcl, mch = float(mr["p2_5_M"]), float(mr["p97_5_M"])
                ms.append(m); mclos.append(mcl); mchis.append(mch)
                sm_v.extend([m, mcl, mch])
            ins.bar(xs + (si - 1) * w, ms, width=w, color=FLEET_COLORS[ssp], ec="none", zorder=3)
            ins.errorbar(xs + (si - 1) * w, ms,
                         yerr=[np.array(ms) - np.array(mclos), np.array(mchis) - np.array(ms)],
                         fmt="none", ecolor="#444444", lw=0.5, capsize=0.9, capthick=0.4, zorder=4)
        ins.axhline(0, color="#272727", lw=0.4)
        ins.set_xticks(xs)
        ins.set_xticklabels(sm_cities, fontsize=6.8)
        ins.set_ylim(min(sm_v) * 1.18 - 3, max(max(sm_v) * 1.2 + 3, 8))
        ins.tick_params(axis="y", labelsize=6.5, length=1.5)
        ins.tick_params(axis="x", length=0)
        ins.set_title("Small-magnitude cities", fontsize=6.6, color="#3A3A3A", pad=2)
        ins.set_facecolor("#FBFAF8")
        for sp in ins.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.4); sp.set_color("#A0A0A0")

    draw_horizon(ax_c, 2070, "", add_ylabel=True)
    draw_horizon(ax_d, 2100, "", add_ylabel=False)

    leg_cd = [
        Patch(fc=FLEET_COLORS["SSP126"], label="SSP1-2.6"),
        Patch(fc=FLEET_COLORS["SSP245"], label="SSP2-4.5"),
        Patch(fc=FLEET_COLORS["SSP585"], label="SSP5-8.5"),
    ]
    fig.legend(handles=leg_cd, loc="lower center", bbox_to_anchor=(0.52, 0.014), ncol=3,
               fontsize=7.6, frameon=False, handlelength=1.4, handletextpad=0.4, columnspacing=1.1)

    fig.canvas.draw()
    for ax_ref, lab, fx in [(ax_a, "a", 0.022), (ax_b, "b", 0.022), (ax_c, "c", 0.022), (ax_d, "d", None)]:
        bb = ax_ref.get_position()
        lx = fx if fx is not None else (bb.x0 - 0.042)
        fig.text(lx, bb.y1 + 0.010, lab, fontsize=fs.FS_PANEL, fontweight="bold", color=fs.COL_TEXT, ha="left", va="bottom")

    fs.save_figure(fig, OUT_BASE, formats=("pdf", "png", "svg", "tiff"))
    plt.close(fig)


if __name__ == "__main__":
    main()
