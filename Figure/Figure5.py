import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import figstyle as fs

fs.apply_style()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--output-base', required=True, type=Path)
    return parser.parse_args()


args = parse_args()
R3_XLSX = args.data
OUT_BASE = args.output_base

city_order   = ['AMS', 'MEL', 'LOA', 'SZH', 'SPO', 'JHB']
ssp_order    = ['SSP1-2.6', 'SSP2-4.5', 'SSP5-8.5']
period_order = ['Near', 'Mid', 'End']
time_x       = np.array([0, 1, 2, 3])
time_labels  = ['H', 'N', 'M', 'E']

CITY_KOPPEN = fs.KOPPEN

SSP_STYLE = {
    'SSP1-2.6': dict(color='#2C6494', ls='-',  marker='o', face='full'),
    'SSP2-4.5': dict(color='#7F7B72', ls='--', marker='s', face='open'),
    'SSP5-8.5': dict(color='#B14242', ls='-',  marker='D', face='full'),
}

df = pd.read_excel(R3_XLSX, sheet_name='Sheet1')

df['er_mean_pct']  = df['er_delta_mean'] * 100
df['er_lower_pct'] = (df['er_delta_mean'] - df['er_delta_std']) * 100
df['er_upper_pct'] = (df['er_delta_mean'] + df['er_delta_std']) * 100

df['rel_change_mean_pct']  = df['rel_change_mean']
df['rel_change_lower_pct'] = df['rel_change_mean'] - df['rel_change_lower_std']
df['rel_change_upper_pct'] = df['rel_change_mean'] + df['rel_change_lower_std']


def get_series(city, scenario, cols):
    out = {col: [0.0] for col in cols}
    sub = df[(df['city'] == city) & (df['scenario'] == scenario)]
    for p in period_order:
        row = sub[sub['period'] == p]
        for col in cols:
            out[col].append(row[col].iloc[0] if len(row) else np.nan)
    return {k: np.array(v) for k, v in out.items()}


fig = plt.figure(figsize=(fs.FIG_W, 124 * fs.MM), dpi=fs.DPI, facecolor='white')
gs = fig.add_gridspec(nrows=2, ncols=6,
                      wspace=0.22, hspace=0.50,
                      left=0.105, right=0.975,
                      top=0.865, bottom=0.125)


def plot_panel(ax, city, mean_col, lower_col, upper_col,
               ylim, yticks, ytick_labels=None, show_yticks=True, baseline=0.0):
    for ssp in ssp_order:
        d  = get_series(city, ssp, [mean_col, lower_col, upper_col])
        if baseline != 0.0:
            for col in (mean_col, lower_col, upper_col):
                d[col][0] = baseline
        st = SSP_STYLE[ssp]
        ax.fill_between(time_x, d[lower_col], d[upper_col],
                        color=st['color'], alpha=0.32, linewidth=0, zorder=2)
        mfc = st['color'] if st['face'] == 'full' else 'white'
        ax.plot(time_x, d[mean_col],
                color=st['color'], linestyle=st['ls'], marker=st['marker'],
                markersize=3.4, markerfacecolor=mfc,
                markeredgecolor=st['color'], markeredgewidth=0.75,
                linewidth=1.2, zorder=5)

    ax.axhline(baseline, color='#3A3A3A', lw=0.4, zorder=1, alpha=0.7)

    ax.set_xticks(time_x)
    ax.set_xticklabels(time_labels, fontsize=fs.FS_TICK, color=fs.COL_TICK)
    ax.set_xlim(-0.35, 3.35)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_yticklabels(ytick_labels if (show_yticks and ytick_labels) else [])

    ax.tick_params(axis='y', labelsize=fs.FS_TICK, length=0,
                   colors=fs.COL_TICK, pad=2)
    ax.tick_params(axis='x', length=0, pad=2.5)
    ax.grid(axis='y', alpha=0.20, lw=0.3, zorder=0)
    ax.set_axisbelow(True)

    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_linewidth(fs.LW_AXIS)
        ax.spines[sp].set_color(fs.COL_AXIS)


ylim_a, yticks_a = (-3.6, 5.6), [-3, 0, 3, 5]
ylbl_a = ['\u22123', '0', '+3', '+5']

for j, city in enumerate(city_order):
    ax = fig.add_subplot(gs[0, j])
    plot_panel(ax, city, 'er_mean_pct', 'er_lower_pct', 'er_upper_pct',
               ylim_a, yticks_a, ylbl_a, show_yticks=(j == 0))
    ax.text(0.5, 1.16, city, transform=ax.transAxes, fontsize=fs.FS_TITLE,
            fontweight='bold', ha='center', color=fs.COL_TEXT)
    ax.text(0.5, 1.04, CITY_KOPPEN[city], transform=ax.transAxes,
            fontsize=fs.FS_FOOT, ha='center', color=fs.COL_MUTED,
            fontstyle='italic')
    if j == 0:
        ax.set_ylabel(fs.DELTA + 'SSR (%)', fontsize=fs.FS_LABEL, labelpad=3)

use_cr_ratio = df['rel_change_mean_pct'].min() >= 0
if use_cr_ratio:
    ylim_b, yticks_b = (10, 112), [20, 40, 60, 80, 100]
    ylbl_b = ['20', '40', '60', '80', '100']
    ylabel_b, base_b = 'CR (% of historical)', 100.0
else:
    ylim_b, yticks_b = (-92, 10), [-80, -60, -40, -20, 0]
    ylbl_b = ['\u221280', '\u221260', '\u221240', '\u221220', '0']
    ylabel_b, base_b = fs.DELTA + 'CR (%)', 0.0

for j, city in enumerate(city_order):
    ax = fig.add_subplot(gs[1, j])
    plot_panel(ax, city, 'rel_change_mean_pct',
               'rel_change_lower_pct', 'rel_change_upper_pct',
               ylim_b, yticks_b, ylbl_b, show_yticks=(j == 0), baseline=base_b)
    if j == 0:
        ax.set_ylabel(ylabel_b, fontsize=fs.FS_LABEL, labelpad=3)

fig.text(0.030, 0.955, 'a', fontsize=fs.FS_PANEL, fontweight='bold',
         color=fs.COL_TEXT, ha='left', va='top')
fig.text(0.030, 0.475, 'b', fontsize=fs.FS_PANEL, fontweight='bold',
         color=fs.COL_TEXT, ha='left', va='top')

def make_handle(ssp):
    st = SSP_STYLE[ssp]
    mfc = st['color'] if st['face'] == 'full' else 'white'
    return Line2D([0], [0], color=st['color'], linestyle=st['ls'],
                  marker=st['marker'], markersize=4.4, markerfacecolor=mfc,
                  markeredgecolor=st['color'], markeredgewidth=0.75,
                  linewidth=1.2, label=ssp)


fig.legend(handles=[make_handle(s) for s in ssp_order],
           loc='lower center', bbox_to_anchor=(0.54, 0.018),
           ncol=3, fontsize=fs.FS_LEGEND, frameon=False,
           handlelength=2.6, handletextpad=0.6, columnspacing=2.6)

fs.save_figure(fig, OUT_BASE)
plt.close(fig)
