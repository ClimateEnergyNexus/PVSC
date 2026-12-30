from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs


def plot_figure2(diurnal_csv: Path, station_csv: Path, output_base: Path) -> None:
    fs.apply_style()

    prof_df = pd.read_csv(diurnal_csv)
    st_df = pd.read_csv(station_csv)
    cities = fs.CITIES
    kop = fs.KOPPEN
    city_col = fs.CITY_COL

    c_load, c_net, c_pv, c_fill = "#264653", "#2A9D8F", "#E76F51", "#A8DADC"

    fig = plt.figure(figsize=(fs.FIG_W, 152 * fs.MM), dpi=fs.DPI, facecolor="white")
    gs_master = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        left=0.095,
        right=0.915,
        top=0.945,
        bottom=0.075,
        hspace=0.46,
        wspace=0.28,
        height_ratios=[0.52, 0.48],
        width_ratios=[0.52, 0.48],
    )
    gs_curves = gridspec.GridSpecFromSubplotSpec(
        2, 3, subplot_spec=gs_master[0, 0], hspace=0.58, wspace=0.38
    )
    ax_rain = fig.add_subplot(gs_master[0, 1])
    ax_co2 = fig.add_subplot(gs_master[1, 0])
    ax_npv = fig.add_subplot(gs_master[1, 1])

    axes_curves = []
    hours = np.arange(24, dtype=float)
    for idx, city in enumerate(cities):
        r, c = divmod(idx, 3)
        ax = fig.add_subplot(gs_curves[r, c])
        axes_curves.append(ax)
        sub = prof_df[prof_df["city"] == city].sort_values("hour")
        pv = sub["pv_kw"].values.astype(float)
        ld = sub["load_kw"].values.astype(float)
        net = sub["net_kw"].values.astype(float)
        ax.fill_between(hours, net, ld, where=(ld >= net), color=c_fill, alpha=0.65, zorder=1)
        ax.plot(hours, ld, color=c_load, lw=0.9, ls="--")
        ax.plot(hours, net, color=c_net, lw=1.2)
        ax.plot(hours, pv, color=c_pv, lw=0.85, ls="-.")
        ssr_m = st_df[st_df["city"] == city]["SSR_H_pct"].median()
        ax.text(
            0.04,
            0.96,
            f"SSR = {ssr_m:.1f}%",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=6.5,
            color="#1A6E6E",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=c_net, lw=0.4, alpha=0.9),
        )
        ax.set_title(f"{city} ({kop[city]})", fontsize=8.5, pad=2.5, color=fs.COL_TEXT)
        ax.set_xlim(-0.5, 23.5)
        ax.set_xticks([0, 6, 12, 18, 23])
        ax.set_xticklabels(["00", "06", "12", "18", "23"], fontsize=7.0)
        ax.set_ylim(0, max(pv.max(), ld.max()) * 1.42)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="upper"))
        fs.clean_ax(ax)
        ax.tick_params(direction="in", length=1.5, pad=1.2, labelsize=7.0)
        ax.yaxis.grid(True, color="#EEEEEE", lw=0.3, zorder=0)

    fig.canvas.draw()
    for (r_, c_), label in zip([(0, 0), (0, 1), (1, 0), (1, 1)], "abcd"):
        bb = gs_master[r_, c_].get_position(fig)
        lx = 0.018 if c_ == 0 else bb.x0 - 0.052
        fig.text(
            lx,
            bb.y1 + 0.012,
            label,
            fontsize=fs.FS_PANEL,
            fontweight="bold",
            color=fs.COL_TEXT,
            va="bottom",
            ha="left",
        )

    a_bbox = axes_curves[3].get_position()
    panel_bbox = gs_master[0, 0].get_position(fig)
    shared_x = panel_bbox.x0 - 0.045
    for row_ax in (axes_curves[0], axes_curves[3]):
        rb = row_ax.get_position()
        fig.text(
            shared_x,
            rb.y0 + rb.height / 2,
            "Power / stall (kW)",
            rotation=90,
            ha="center",
            va="center",
            fontsize=8.2,
        )
    fig.text(
        (panel_bbox.x0 + panel_bbox.x1) / 2,
        a_bbox.y0 - 0.032,
        "Hour of day (local standard time)",
        ha="center",
        va="center",
        fontsize=8.2,
    )

    leg_handles = [
        Line2D([0], [0], color=c_load, lw=0.95, ls="--", label="Original load"),
        Line2D([0], [0], color=c_net, lw=1.2, label="Net load (after PV)"),
        Line2D([0], [0], color=c_pv, lw=0.85, ls="-.", label="PV output"),
        mpatches.Patch(fc=c_fill, alpha=0.7, ec="none", label="Self-supplied energy"),
    ]
    ax_leg = fig.add_axes(
        [panel_bbox.x0 - 0.01, a_bbox.y0 - 0.105, panel_bbox.x1 - panel_bbox.x0 + 0.02, 0.045]
    )
    ax_leg.axis("off")
    ax_leg.legend(
        handles=leg_handles,
        loc="center",
        ncol=2,
        frameon=False,
        fontsize=7.5,
        handlelength=1.8,
        columnspacing=1.2,
        labelspacing=0.3,
    )

    max_cap = max(
        min(float(np.percentile(st_df[st_df["city"] == c]["SSR_H_pct"].values, 97)), 85.0)
        for c in cities
    )
    x_right = float(np.ceil((max_cap + 24.0) / 10.0) * 10.0)
    y_labels = []
    for yi, city in enumerate(cities[::-1]):
        col = city_col[city]
        vals = st_df[st_df["city"] == city]["SSR_H_pct"].values
        cap = min(float(np.percentile(vals, 97)), 85.0)
        vis = vals[vals <= cap]
        if len(vis) >= 4 and np.std(vis) > 1e-4:
            kde = gaussian_kde(vis, bw_method="scott")
            xs = np.linspace(0, cap, 300)
            dens = kde(xs)
            dens = dens / dens.max() * 0.42
            ax_rain.fill_between(xs, yi, yi + dens, color=col, alpha=0.65, zorder=2)
            ax_rain.plot(xs, yi + dens, color=col, lw=0.45, alpha=0.5, zorder=2)
        q25, q50, q75 = np.percentile(vals, [25, 50, 75])
        iqr = q75 - q25
        wlo = max(vals[vals >= q25 - 1.5 * iqr].min(), vals.min())
        whi = min(vals[vals <= q75 + 1.5 * iqr].max(), cap)
        bh = 0.15
        ax_rain.fill_betweenx([yi - bh, yi + bh], q25, q75, color=col, alpha=0.90, zorder=4)
        ax_rain.plot([q50, q50], [yi - bh, yi + bh], color="white", lw=1.2, zorder=5)
        ax_rain.plot([wlo, q25], [yi, yi], color=col, lw=0.75, zorder=4)
        ax_rain.plot([q75, whi], [yi, yi], color=col, lw=0.75, zorder=4)
        rng = np.random.default_rng(42 + yi)
        ns = min(len(vis), 300)
        idx_s = rng.choice(len(vis), size=ns, replace=False)
        ax_rain.scatter(
            vis[idx_s],
            yi + rng.uniform(-0.40, -0.18, ns),
            s=1.5,
            color=col,
            alpha=0.28,
            edgecolors="none",
            zorder=3,
        )
        ax_rain.text(
            cap + 1.5,
            yi + 0.14,
            f"med = {q50:.1f}%",
            fontsize=7.3,
            color=col,
            ha="left",
            va="bottom",
            fontweight="bold",
        )
        y_labels.append(f"{city}\n({kop[city]})")
    ax_rain.set_yticks(range(len(cities)))
    ax_rain.set_yticklabels(y_labels, fontsize=7.8)
    ax_rain.set_xlim(-2, x_right)
    ax_rain.set_ylim(-0.6, len(cities) - 0.15)
    ax_rain.set_xlabel("Station-level self-sufficiency ratio (%)", fontsize=9.0, labelpad=2)
    ax_rain.axvline(0, color="#CCCCCC", lw=0.4)
    ax_rain.xaxis.grid(True, color="#EEEEEE", lw=0.3, zorder=0)
    fs.clean_ax(ax_rain)
    ax_rain.tick_params(direction="in")

    x = np.arange(len(cities))
    co2_vals = [st_df[st_df["city"] == c]["CR_H_t_per_spot"].median() for c in cities]
    ax_co2.bar(
        x,
        co2_vals,
        color=[city_col[c] for c in cities],
        edgecolor="white",
        lw=0.4,
        width=0.56,
        zorder=3,
        alpha=0.78,
    )
    for xi, val in enumerate(co2_vals):
        ax_co2.text(
            xi,
            val + max(co2_vals) * 0.025,
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color=fs.COL_TEXT,
        )
    ax_co2.set_xticks(x)
    ax_co2.set_xticklabels([f"{c}\n({kop[c]})" for c in cities], fontsize=7.8)
    ax_co2.set_ylabel(
        r"Operational-phase $\mathregular{CO_2}$" + "\nreduction (t per stall)",
        fontsize=9.0,
        labelpad=2,
    )
    ax_co2.yaxis.grid(True, color="#EEEEEE", lw=0.3, zorder=0)
    fs.clean_ax(ax_co2)
    ax_co2.tick_params(direction="in")
    ax_co2.set_ylim(0, max(co2_vals) * 1.18)

    i_med = np.array([st_df[st_df["city"] == c]["I_SG_npv_per_spot"].median() / 1000.0 for c in cities])
    i_pp = np.array([st_df[st_df["city"] == c]["inc_SG_pp_yr"].median() for c in cities])
    ax_npv.bar(
        x,
        i_med,
        width=0.52,
        color=[city_col[c] for c in cities],
        edgecolor="white",
        lw=0.4,
        alpha=0.80,
        zorder=3,
    )
    top_npv = max(i_med.max() * 1.95, 10.0)
    for xi in range(len(cities)):
        ax_npv.text(
            xi,
            i_med[xi] + top_npv * 0.02,
            f"${i_med[xi]:.1f}k",
            ha="center",
            va="bottom",
            fontsize=7.1,
            color=fs.COL_TEXT,
            fontweight="bold",
        )
    ax_npv.set_xticks(x)
    ax_npv.set_xticklabels([f"{c}\n({kop[c]})" for c in cities], fontsize=7.8)
    ax_npv.set_ylabel("Incremental NPV per stall\n(k US$, S−G)", fontsize=8.6, labelpad=2)
    ax_npv.yaxis.grid(True, color="#EEEEEE", lw=0.3, zorder=0)
    fs.clean_ax(ax_npv)
    ax_npv.tick_params(direction="in")
    ax_npv.set_ylim(0, top_npv)

    ax_pay = ax_npv.twinx()
    ax_pay.spines["top"].set_visible(False)
    ax_pay.spines["right"].set_visible(True)
    ax_pay.spines["right"].set_linewidth(fs.LW_AXIS)
    ax_pay.spines["right"].set_color("#555555")
    ax_pay.plot(
        x,
        i_pp,
        color="#333333",
        lw=1.0,
        ls="--",
        marker="D",
        ms=4.2,
        markerfacecolor="white",
        markeredgecolor="#333333",
        markeredgewidth=1.0,
        zorder=6,
    )
    max_pp = float(np.nanmax(i_pp))
    top_pp = float(np.ceil((max_pp + 1.5) / 2.0) * 2.0)
    for xi, val in enumerate(i_pp):
        if np.isfinite(val):
            dy_p = top_pp * 0.055 if (xi in (0, 4)) else -top_pp * 0.075
            va_p = "bottom" if dy_p > 0 else "top"
            ax_pay.text(
                xi,
                val + dy_p,
                f"{val:.2f} yr",
                ha="center",
                va=va_p,
                fontsize=6.7,
                color="#222222",
                fontweight="bold",
                zorder=8,
            )
    ax_pay.set_ylabel("Incremental payback (yr)", fontsize=8.8, color="#333333", labelpad=3)
    ax_pay.tick_params(axis="y", colors="#333333", direction="in", length=fs.TICK_LEN, labelsize=7.8)
    ax_pay.set_ylim(-top_pp * 1.15, top_pp)
    ax_pay.set_yticks(np.arange(0, top_pp + 0.1, 2.0))

    leg_d = [
        mpatches.Patch(fc="#888888", alpha=0.8, label="Incremental NPV (S−G)"),
        Line2D(
            [0],
            [0],
            color="#333333",
            lw=1.0,
            ls="--",
            marker="D",
            ms=3.8,
            mfc="white",
            label="Incremental payback",
        ),
    ]
    ax_npv.legend(
        handles=leg_d,
        loc="upper center",
        bbox_to_anchor=(0.50, 1.13),
        ncol=2,
        fontsize=7.2,
        frameon=False,
        handlelength=1.6,
        columnspacing=1.0,
    )

    fs.save_figure(fig, output_base)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Figure 2 (historical baseline performance).")
    parser.add_argument(
        "--diurnal-data",
        type=Path,
        required=True,
        help="CSV with columns: city, hour, pv_kw, load_kw, net_kw.",
    )
    parser.add_argument(
        "--station-data",
        type=Path,
        required=True,
        help="CSV with columns: city, SSR_H_pct, CR_H_t_per_spot, I_SG_npv_per_spot, inc_SG_pp_yr.",
    )
    parser.add_argument(
        "--output-base",
        type=Path,
        default=Path("Figure2"),
        help="Output path prefix without extension (writes .pdf, .png, .svg).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plot_figure2(args.diurnal_data, args.station_data, args.output_base)
    print(f"Saved Figure 2 to {args.output_base}.*")


if __name__ == "__main__":
    main()
