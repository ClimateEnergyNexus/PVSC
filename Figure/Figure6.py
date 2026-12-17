import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator, FuncFormatter

import figstyle as fs

fs.apply_style()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--factor-data', required=True, type=Path)
    parser.add_argument('--stability-data', required=True, type=Path)
    parser.add_argument('--output-base', required=True, type=Path)
    return parser.parse_args()


args = parse_args()
A_XLSX = args.factor_data
B_XLSX = args.stability_data
OUT_BASE = args.output_base

df_a = pd.read_excel(A_XLSX)
df_b = pd.read_excel(B_XLSX)
df_a.columns = [c.lower() for c in df_a.columns]
df_b.columns = [c.lower() for c in df_b.columns]

cities = fs.CITIES
city_colors = {
    'AMS': '#5BA3D0', 'JHB': '#E89149', 'LOA': '#5BC4A3',
    'MEL': '#E8A8C0', 'SPO': '#F4D55E', 'SZH': '#9C7CB9',
}

param_markers = {'ess_cost': 's', 'pv_cost': '^', 'tou_price': 'o'}
param_colors  = {'ess_cost': '#E89149', 'pv_cost': '#7AAE5C', 'tou_price': '#5B8DC4'}
param_label   = {'ess_cost': 'BESS', 'pv_cost': 'PV', 'tou_price': 'TOU'}

fig = plt.figure(figsize=(fs.FIG_W, 180 * fs.MM), dpi=fs.DPI, facecolor='white')

outer = gridspec.GridSpec(2, 1, figure=fig,
                          height_ratios=[1.00, 1.05], hspace=0.42,
                          top=0.965, bottom=0.070, left=0.205, right=0.970)
inner_b = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=outer[1],
                                           hspace=0.50, wspace=0.34)

ax_a = fig.add_subplot(outer[0])

scenarios = [
    ('tou_price', '+30%'), ('tou_price', '+20%'), ('tou_price', '+10%'),
    ('pv_cost',   '-30%'), ('pv_cost',   '-20%'), ('pv_cost',   '-10%'),
    ('ess_cost',  '-30%'), ('ess_cost',  '-20%'), ('ess_cost',  '-10%'),
]
labels = [
    'TOU price +30%', 'TOU price +20%', 'TOU price +10%',
    'PV cost \u221230%', 'PV cost \u221220%', 'PV cost \u221210%',
    'BESS cost \u221230%', 'BESS cost \u221220%', 'BESS cost \u221210%',
]

bar_h = 0.13
y_pos = np.arange(len(scenarios))

for i, (st, sv) in enumerate(scenarios):
    for j, city in enumerate(cities):
        row = df_a[(df_a['city'] == city) &
                   (df_a['sensitivity_type'] == st) &
                   (df_a['sensitivity_value'] == sv)]
        if row.empty:
            continue
        ax_a.barh(y_pos[i] + (j - 2.5) * bar_h, row['npv_change'].values[0] * 100,
                  height=bar_h * 0.93, color=city_colors[city],
                  edgecolor='white', linewidth=0.25, zorder=3)

ax_a.set_yticks(y_pos)
ax_a.set_yticklabels(labels, fontsize=fs.FS_TICK)
ax_a.invert_yaxis()
ax_a.set_xlabel('NPV change relative to default parameter values (%)',
                fontsize=fs.FS_LABEL, labelpad=2)
ax_a.set_ylabel('Sensitivity scenario', fontsize=fs.FS_LABEL, labelpad=4)
ax_a.set_xlim(0, 13)
ax_a.set_xticks(np.arange(0, 13, 2))
ax_a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.2f}'))
ax_a.grid(axis='x', linestyle='--', alpha=0.35, zorder=0)
fs.clean_ax(ax_a)
ax_a.set_axisbelow(True)

for y in (2.5, 5.5):
    ax_a.axhline(y, color='#BBBBBB', linewidth=0.4, alpha=0.7, zorder=1)

ax_a.legend(handles=[Patch(facecolor=city_colors[c], label=c) for c in cities],
            loc='upper center', ncol=6, bbox_to_anchor=(0.5, -0.135),
            frameon=False, fontsize=fs.FS_LEGEND, columnspacing=2.2,
            handlelength=1.4, handleheight=0.9)

city_grid   = [['AMS', 'JHB', 'LOA'], ['MEL', 'SPO', 'SZH']]
param_order = ['ess_cost', 'pv_cost', 'tou_price']
px = {'ess_cost': 0, 'pv_cost': 1, 'tou_price': 2}

opacity = {'10%': 0.35, '20%': 0.65, '30%': 1.0}
Y_HALF_WINDOW = 0.25
Y_TICK_INTERVAL = 0.10

panel_b_axes = [(fig.add_subplot(inner_b[r, c]), city_grid[r][c])
                for r in range(2) for c in range(3)]

for ax, city in panel_b_axes:
    base_v = df_b[(df_b['city'] == city) &
                  (df_b['sensitivity_type'] == 'baseline')]['npv_change'].values[0] * 100

    pert = df_b[(df_b['city'] == city) & (df_b['sensitivity_type'] != 'baseline')]
    vals = [base_v]
    for _, r in pert.iterrows():
        mag = str(r['sensitivity_value']).replace('+', '').replace('-', '')
        v = r['npv_change'] * 100
        vals.append(v)
        ax.scatter(px[r['sensitivity_type']], v,
                   marker=param_markers[r['sensitivity_type']],
                   facecolor=param_colors[r['sensitivity_type']],
                   edgecolor='none', alpha=opacity.get(mag, 0.5),
                   s=23, zorder=3)

    ax.axhline(base_v, color='#999999', linestyle='--',
               linewidth=0.5, alpha=0.7, zorder=1)

    half_win = max(Y_HALF_WINDOW, max(abs(v - base_v) for v in vals) * 1.35)
    ax.set_ylim(base_v - half_win, base_v + half_win)
    ax.yaxis.set_major_locator(MultipleLocator(Y_TICK_INTERVAL if half_win <= 0.35 else 0.20))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.2f}'))

    ax.set_xticks(list(px.values()))
    ax.set_xticklabels([param_label[p] for p in param_order], fontsize=fs.FS_TICK)
    ax.set_xlim(-0.5, 2.5)
    ax.set_title(city, fontsize=fs.FS_TITLE, fontweight='bold',
                 color=fs.COL_TEXT, pad=5)
    fs.clean_ax(ax, grid_axis='y')

fig.text(0.046, 0.265, 'Climate-induced NPV change (%)',
         rotation=90, va='center', ha='center', fontsize=fs.FS_LABEL)

fig.canvas.draw()
LETTER_X = 0.028
for ax_ref, letter in ((ax_a, 'a'), (panel_b_axes[0][0], 'b')):
    bb = ax_ref.get_position()
    fig.text(LETTER_X, bb.y1 + 0.012, letter, fontsize=fs.FS_PANEL,
             fontweight='bold', color=fs.COL_TEXT, ha='left', va='bottom')

legend_b = [
    Line2D([0], [0], marker='s', color='w', markerfacecolor=param_colors['ess_cost'],
           markersize=5.2, label='BESS cost'),
    Line2D([0], [0], marker='^', color='w', markerfacecolor=param_colors['pv_cost'],
           markersize=5.2, label='PV cost'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor=param_colors['tou_price'],
           markersize=5.2, label='TOU price'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#888888',
           alpha=0.35, markersize=5.2, label='\u00b110%'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#888888',
           alpha=0.65, markersize=5.2, label='\u00b120%'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#888888',
           alpha=1.0, markersize=5.2, label='\u00b130%'),
]
fig.legend(handles=legend_b, loc='lower center', ncol=6,
           bbox_to_anchor=(0.55, 0.004), frameon=False,
           fontsize=fs.FS_LEGEND, columnspacing=1.5, handletextpad=0.2)

fs.save_figure(fig, OUT_BASE)
plt.close(fig)
