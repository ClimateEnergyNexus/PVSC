from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs


def _place_labels(end_pairs: list[tuple[str, float]], min_sep: float) -> dict[str, float]:
    placed: dict[str, float] = {}
    prev_y: float | None = None
    for city, y in sorted(end_pairs, key=lambda t: -t[1]):
        placed[city] = y if prev_y is None else min(y, prev_y - min_sep)
        prev_y = placed[city]
    return placed


def plot_figure3(
    ensemble_csv: Path,
    attribution_csv: Path,
    extreme_csv: Path,
    output_base: Path,
) -> None:
    fs.apply_style()

    ens = pd.read_csv(ensemble_csv)
    attr_df = pd.read_csv(attribution_csv)
    ext_df = pd.read_csv(extreme_csv)

    cities = fs.CITIES
    s5 = ens[ens["ssp"] == "SSP585"].copy()
    era5_cf = s5.groupby("city")["cf_hist_1h_pct"].mean().to_dict()

    city_colors = {
        "AMS": "#2C6494",
        "MEL": "#3A8E83",
        "LOA": "#D9A03C",
        "SZH": "#B14242",
        "SPO": "#D4762A",
        "JHB": "#6B9B3A",
    }
    col_rad, col_temp, col_inter = "#5E9462", "#C26451", "#A89E92"
    col_heat, col_cold = "#C8552C", "#2D6792"

    fig = plt.figure(figsize=(fs.FIG_W, 148 * fs.MM), dpi=fs.DPI, facecolor="white")
    gs = fig.add_gridspec(
        2, 2, hspace=0.46, wspace=0.34, left=0.085, right=0.955, top=0.945, bottom=0.095
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    period_x = [0, 1, 2, 3]
    p_keys = ["2026-2040", "2056-2070", "2086-2100"]

    end_a: dict[str, float] = {}
    all_a: list[float] = []
    for city in cities:
        sub = s5[s5["city"] == city].set_index("period")
        ys = np.array([0.0] + [sub.loc[p, "dcf_mean"] for p in p_keys])
        sds = np.array([0.0] + [sub.loc[p, "dcf_sd"] for p in p_keys])
        end_a[city] = float(ys[-1])
        all_a.extend((ys - sds).tolist() + (ys + sds).tolist())
        col = city_colors[city]
        ax_a.fill_between(period_x, ys - sds, ys + sds, color=col, alpha=0.12, lw=0, zorder=1)
        ax_a.plot(
            period_x,
            ys,
            color=col,
            lw=1.4,
            marker="o",
            ms=3.2,
            mfc=col,
            mec="white",
            mew=0.4,
            zorder=4,
        )
    ax_a.axhline(0, color="#444444", lw=0.55, zorder=2)
    ya_lo = min(-6.5, float(np.floor(min(all_a) - 1.0)))
    ya_hi = max(9.5, float(np.ceil(max(all_a) + 1.5)))
    lbl_a = _place_labels(list(end_a.items()), min_sep=(ya_hi - ya_lo) * 0.095)
    ax_a.text(
        3.62,
        ya_hi - (ya_hi - ya_lo) * 0.08,
        r"$CF_0$",
        fontsize=7.5,
        color=fs.COL_MUTED,
        fontstyle="italic",
        ha="left",
    )
    for city, y_p in lbl_a.items():
        col = city_colors[city]
        ax_a.text(3.10, y_p, city, fontsize=7.6, fontweight="bold", color=col, va="center", ha="left")
        ax_a.text(
            3.62,
            y_p,
            f"{era5_cf[city] / 100:.2f}",
            fontsize=7.2,
            color=col,
            fontstyle="italic",
            va="center",
            ha="left",
        )
    ax_a.set_xticks(period_x)
    ax_a.set_xticklabels(["Hist.", "Near", "Mid", "End"])
    ax_a.set_xlim(-0.15, 4.22)
    ax_a.set_ylim(ya_lo, ya_hi)
    ax_a.set_ylabel("ΔCF (%, vs historical)", fontsize=9.0, labelpad=2)
    fs.clean_ax(ax_a, grid_axis="y")

    attr_ord = attr_df.sort_values("dcf_total_pct", ascending=True).reset_index(drop=True)
    y_b = np.arange(len(attr_ord))
    bh = 0.56
    b_ext: list[float] = []
    for idx, r in attr_ord.iterrows():
        rad = float(r["dcf_rad_pct"])
        tmp = float(r["dcf_temp_pct"])
        inter = float(r["dcf_inter_pct"])
        net = float(r["dcf_total_pct"])
        pos_l, neg_l = 0.0, 0.0
        for val, col in [(rad, col_rad), (tmp, col_temp), (inter, col_inter)]:
            if val >= 0:
                ax_b.barh(idx, val, height=bh, left=pos_l, color=col, ec="white", lw=0.3, zorder=3)
                pos_l += val
            else:
                ax_b.barh(idx, val, height=bh, left=neg_l, color=col, ec="white", lw=0.3, zorder=3)
                neg_l += val
        b_ext.extend([pos_l, neg_l, net])
        ax_b.scatter(net, idx, marker="D", s=16, color="#1A1A1A", ec="white", lw=0.4, zorder=6)
        tx_b = net + 0.50 if abs(net) < 0.7 else net
        ax_b.text(
            tx_b,
            idx + 0.34,
            f"{net:+.2f}",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            color=fs.COL_TEXT,
        )
    ax_b.axvline(0, color="#333333", lw=0.55, zorder=2)
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(attr_ord["city"].tolist(), fontsize=8.0, fontweight="bold")
    ax_b.set_xlim(min(-5.2, float(np.floor(min(b_ext) - 1.2))), max(7.2, float(np.ceil(max(b_ext) + 1.5))))
    ax_b.set_ylim(-0.6, len(attr_ord) - 0.05)
    ax_b.set_xlabel("Contribution to ΔCF (%)", fontsize=9.0, labelpad=2)
    fs.clean_ax(ax_b, grid_axis="x")
    ax_b.legend(
        handles=[
            Patch(fc=col_rad, label="Radiation"),
            Patch(fc=col_temp, label="Temperature"),
            Patch(fc=col_inter, label="Interaction"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.48, -0.32),
        ncol=3,
        fontsize=7.3,
        frameon=False,
        handlelength=1.0,
        columnspacing=0.9,
    )

    end_c: dict[str, float] = {}
    all_c: list[float] = []
    for city in cities:
        sub = s5[s5["city"] == city].set_index("period")
        ys = np.array([0.0] + [sub.loc[p, "dload_mean"] for p in p_keys])
        sds = np.array([0.0] + [sub.loc[p, "dload_sd"] for p in p_keys])
        end_c[city] = float(ys[-1])
        all_c.extend((ys - sds).tolist() + (ys + sds).tolist())
        col = city_colors[city]
        ax_c.fill_between(period_x, ys - sds, ys + sds, color=col, alpha=0.14, lw=0, zorder=1)
        ax_c.plot(
            period_x,
            ys,
            color=col,
            lw=1.4,
            marker="o",
            ms=3.2,
            mfc=col,
            mec="white",
            mew=0.4,
            zorder=4,
        )
    ax_c.axhline(0, color="#444444", lw=0.55, zorder=2)
    yc_lo = min(-5.8, float(np.floor(min(all_c) - 1.0)))
    yc_hi = max(5.8, float(np.ceil(max(all_c) + 1.0)))
    lbl_c = _place_labels(list(end_c.items()), min_sep=(yc_hi - yc_lo) * 0.088)
    for city, y_p in lbl_c.items():
        ax_c.text(
            3.10,
            y_p,
            city,
            fontsize=7.8,
            fontweight="bold",
            color=city_colors[city],
            va="center",
            ha="left",
        )
    ax_c.set_xticks(period_x)
    ax_c.set_xticklabels(["Hist.", "Near", "Mid", "End"])
    ax_c.set_xlim(-0.15, 3.65)
    ax_c.set_ylim(yc_lo, yc_hi)
    ax_c.set_ylabel("ΔLoad (%, vs historical)", fontsize=9.0, labelpad=2)
    fs.clean_ax(ax_c, grid_axis="y")

    d_order = ["AMS", "MEL", "JHB", "SPO", "LOA", "SZH"]
    ext_m = ext_df.set_index("city")
    y_d = np.arange(len(d_order))
    max_neg = float(ext_df[["neg_near", "neg_end"]].values.max())
    max_pos = float(ext_df[["pos_near", "pos_end"]].values.max())
    xd_lo = -float(np.ceil((max_neg + 5.0) / 5.0) * 5.0)
    xd_hi = float(np.ceil((max_pos + 7.0) / 5.0) * 5.0)
    ax_d.axhspan(-0.5, 1.5, color="#EAF1F8", alpha=0.7, zorder=0)
    ax_d.axhspan(1.5, 4.5, color="#FDF6E2", alpha=0.7, zorder=0)
    ax_d.axhspan(4.5, 5.5, color="#FCECEB", alpha=0.7, zorder=0)
    ax_d.text(
        xd_hi - 0.8, 0.5, "Cfb", fontsize=7.5, fontstyle="italic", fontweight="bold", color="#2D6792", ha="right", va="center"
    )
    ax_d.text(
        xd_hi - 0.8, 3.0, "Csa/Cwb", fontsize=7.5, fontstyle="italic", fontweight="bold", color="#A07218", ha="right", va="center"
    )
    ax_d.text(
        xd_hi - 0.8, 5.0, "Cwa", fontsize=7.5, fontstyle="italic", fontweight="bold", color="#B14242", ha="right", va="center"
    )
    h_bar = 0.34
    for idx, city in enumerate(d_order):
        r = ext_m.loc[city]
        ax_d.barh(idx + h_bar / 2, r["pos_near"], height=h_bar, color="#E8A58B", ec="none", zorder=3)
        ax_d.barh(idx - h_bar / 2, r["pos_end"], height=h_bar, color=col_heat, ec="none", zorder=3)
        ax_d.barh(idx + h_bar / 2, -r["neg_near"], height=h_bar, color="#9BBBD4", ec="none", zorder=3)
        ax_d.barh(idx - h_bar / 2, -r["neg_end"], height=h_bar, color=col_cold, ec="none", zorder=3)
        if r["pos_end"] >= 0.4:
            ax_d.text(
                r["pos_end"] + 0.4,
                idx - h_bar / 2,
                f"{r['pos_end']:.1f}",
                ha="left",
                va="center",
                fontsize=6.7,
                color=col_heat,
                fontweight="bold",
            )
        if r["neg_end"] >= 0.4:
            ax_d.text(
                -r["neg_end"] - 0.4,
                idx - h_bar / 2,
                f"{r['neg_end']:.1f}",
                ha="right",
                va="center",
                fontsize=6.7,
                color=col_cold,
                fontweight="bold",
            )
    ax_d.axvline(0, color="#333333", lw=0.6, zorder=4)
    ax_d.set_yticks(y_d)
    ax_d.set_yticklabels(d_order, fontsize=8.0, fontweight="bold")
    ax_d.set_xlim(xd_lo, xd_hi)
    xt = np.arange(xd_lo, xd_hi + 0.1, 10.0 if (xd_hi - xd_lo) > 55 else 5.0)
    ax_d.set_xticks(xt)
    ax_d.set_xticklabels([f"{int(abs(v))}" for v in xt])
    ax_d.set_xlabel("% of annual hours", fontsize=9.0, labelpad=2)
    fs.clean_ax(ax_d, grid_axis="x")
    h_pos = (Patch(fc="#E8A58B"), Patch(fc=col_heat))
    h_neg = (Patch(fc="#9BBBD4"), Patch(fc=col_cold))
    ax_d.legend(
        [h_pos, h_neg],
        [">+10% (Near / End)", "<−10% (Near / End)"],
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.1)},
        loc="lower center",
        bbox_to_anchor=(0.48, -0.32),
        ncol=2,
        fontsize=7.3,
        frameon=False,
    )

    fig.canvas.draw()
    for ax_r, lab in [(ax_a, "a"), (ax_b, "b"), (ax_c, "c"), (ax_d, "d")]:
        bb = ax_r.get_position()
        fig.text(bb.x0 - 0.052, bb.y1 + 0.012, lab, fontsize=fs.FS_PANEL, fontweight="bold", color=fs.COL_TEXT)

    fs.save_figure(fig, output_base)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Figure 3 (PV and EV demand climate impacts).")
    parser.add_argument(
        "--ensemble-data",
        type=Path,
        required=True,
        help="CSV with columns: city, ssp, period, cf_hist_1h_pct, dcf_mean, dcf_sd, dload_mean, dload_sd.",
    )
    parser.add_argument(
        "--attribution-data",
        type=Path,
        required=True,
        help="CSV with columns: city, dcf_rad_pct, dcf_temp_pct, dcf_inter_pct, dcf_total_pct.",
    )
    parser.add_argument(
        "--extreme-data",
        type=Path,
        required=True,
        help="CSV with columns: city, pos_near, pos_end, neg_near, neg_end.",
    )
    parser.add_argument(
        "--output-base",
        type=Path,
        default=Path("Figure3"),
        help="Output path prefix without extension (writes .pdf, .png, .svg).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plot_figure3(args.ensemble_data, args.attribution_data, args.extreme_data, args.output_base)
    print(f"Saved Figure 3 to {args.output_base}.*")


if __name__ == "__main__":
    main()
