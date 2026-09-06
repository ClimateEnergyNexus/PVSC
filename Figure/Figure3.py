import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from matplotlib.legend_handler import HandlerTuple

import figstyle as fs

fs.apply_style()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--capacity-factor-data', required=True, type=Path)
    parser.add_argument('--driver-data', required=True, type=Path)
    parser.add_argument('--load-data', required=True, type=Path)
    parser.add_argument('--extreme-hour-data', required=True, type=Path)
    parser.add_argument('--output-base', required=True, type=Path)
    return parser.parse_args()


args = parse_args()
A_XLSX = args.capacity_factor_data
B_XLSX = args.driver_data
C_XLSX = args.load_data
D_XLSX = args.extreme_hour_data
OUT_BASE = args.output_base

CITY_COLORS = {
    'AMS': '#2C6494',
    'MEL': '#3A8E83',
    'LOA': '#D9A03C',
    'SZH': '#B14242',
    'SPO': '#D4762A',
    'JHB': '#6B9B3A',
}
KOPPEN = fs.KOPPEN

COL_RAD   = '#5E9462'
COL_TEMP  = '#C26451'
COL_INTER = '#A89E92'
COL_HEAT  = '#C8552C'
COL_COLD  = '#2D6792'

df_a = pd.read_excel(A_XLSX)
df_b = pd.read_excel(B_XLSX)
df_c = pd.read_excel(C_XLSX)
df_d = pd.read_excel(D_XLSX)

df_a = df_a[df_a['scenario'] == 'SSP585'].copy()
df_b = df_b[df_b['scenario'] == 'SSP585'].copy()
df_c = df_c[df_c['scenario'] == 'ssp585'].copy()
df_d.columns = ['city', 'pos_near', 'pos_end', 'neg_near', 'neg_end']

fig = plt.figure(figsize=(fs.FIG_W, fs.FIG_H), dpi=fs.DPI, facecolor='white')
gs = fig.add_gridspec(2, 2,
                      hspace=0.58, wspace=0.36,
                      left=0.085, right=0.955,
                      top=0.945, bottom=0.110)

ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[1, 0])
ax_d = fig.add_subplot(gs[1, 1])


def place_labels_no_overlap(end_pairs, min_sep):
    placed, prev_y = {}, None
    for city, y in sorted(end_pairs, key=lambda t: -t[1]):
        placed[city] = y if prev_y is None else min(y, prev_y - min_sep)
        prev_y = placed[city]
    return placed


period_x      = [0, 1, 2, 3]
period_keys_a = ['2026-2040', '2056-2070', '2086-2100']
xticklabels   = ['Hist.', 'Near', 'Mid', 'End']
all_cities    = ['AMS', 'MEL', 'LOA', 'SZH', 'SPO', 'JHB']

end_values_a, cf_hist_dict = {}, {}
for city in all_cities:
    sub = df_a[df_a['city'] == city]
    y_vals, ci_vals, cf_means = [0.0], [0.0], []
    for p in period_keys_a:
        row = sub[sub['period'] == p].iloc[0]
        y_vals.append(row['cf_delat'])
        ci_vals.append(row['cf_delat_std'])
        cf_means.append(row['cf_mean'])

    end_values_a[city] = y_vals[-1]
    cf_hist_dict[city] = cf_means[0]

    y_arr, ci_arr = np.array(y_vals), np.array(ci_vals)
    color = CITY_COLORS[city]
    ax_a.fill_between(period_x, y_arr - ci_arr, y_arr + ci_arr,
                      color=color, alpha=0.10, linewidth=0, zorder=1)
    ax_a.plot(period_x, y_vals, '-', color=color, linewidth=1.05, zorder=3)
    ax_a.plot(period_x, y_vals, 'o', color=color, markersize=2.4,
              markeredgewidth=0, zorder=4)

ax_a.axhline(0, color=fs.COL_TEXT, linewidth=0.5, zorder=2)

label_pos_a = place_labels_no_overlap(list(end_values_a.items()), min_sep=0.72)
for city, lab_y in label_pos_a.items():
    color, actual_y = CITY_COLORS[city], end_values_a[city]
    if abs(lab_y - actual_y) > 0.05:
        ax_a.plot([3, 3.16], [actual_y, lab_y], color=color,
                  linewidth=0.4, alpha=0.6, zorder=2)
    ax_a.text(3.22, lab_y, city, fontsize=fs.FS_ANNOT, fontweight='bold',
              color=color, va='center', ha='left')
    ax_a.text(3.86, lab_y, f'{cf_hist_dict[city]:.2f}', fontsize=fs.FS_FOOT,
              color=color, alpha=0.70, va='center', ha='left', fontstyle='italic')

ax_a.set_xticks(period_x)
ax_a.set_xticklabels(xticklabels, fontsize=fs.FS_TICK)
ax_a.set_ylabel(fs.DELTA + 'CF (%, vs historical)', fontsize=fs.FS_LABEL, labelpad=2)
ax_a.set_xlim(-0.15, 4.55)
ymin_a = min(end_values_a.values()) - 1.4
ymax_a = max(end_values_a.values()) + 1.4
ax_a.set_ylim(ymin_a, ymax_a)
fs.clean_ax(ax_a, grid_axis='y')

ax_a.text(3.86, ymax_a - 0.10, r'CF$_0$', fontsize=fs.FS_FOOT,
          fontstyle='italic', color=fs.COL_MUTED, va='top', ha='left')
fs.panel_label(ax_a, 'a', x=-0.175, y=1.05)

df_b_sorted = df_b.sort_values('dcf_total_pct', ascending=False).reset_index(drop=True)
cities_b = df_b_sorted['city'].tolist()
y_pos_b  = np.arange(len(cities_b))[::-1]
bar_h_b  = 0.52

for i, (_, row) in enumerate(df_b_sorted.iterrows()):
    y = y_pos_b[i]
    pos_stack = neg_stack = 0.0
    for value, color in [(row['dcf_rad_pct'], COL_RAD),
                         (row['dcf_temp_pct'], COL_TEMP),
                         (row['dcf_interact_pct'], COL_INTER)]:
        if value >= 0:
            ax_b.barh(y, value, left=pos_stack, height=bar_h_b, color=color,
                      alpha=0.88, edgecolor='white', linewidth=0.3)
            pos_stack += value
        else:
            ax_b.barh(y, value, left=neg_stack, height=bar_h_b, color=color,
                      alpha=0.88, edgecolor='white', linewidth=0.3)
            neg_stack += value

    net = row['dcf_total_pct']
    ax_b.scatter(net, y, marker='D', s=14, color='#1A1A1A',
                 edgecolor='white', linewidth=0.45, zorder=5)
    label_x = net + 0.22 if net < -1.0 else net
    label_ha = 'left' if net < -1.0 else 'center'
    ax_b.text(label_x, y + 0.31, f'{net:+.2f}', fontsize=fs.FS_FOOT,
              color='#1A1A1A', va='bottom', ha=label_ha, zorder=6,
              fontweight='bold')

ax_b.axvline(0, color=fs.COL_TEXT, linewidth=0.5, zorder=2)
ax_b.set_yticks(y_pos_b)
ax_b.set_yticklabels(cities_b, fontsize=fs.FS_TICK, fontweight='bold')
for ytick, city in zip(ax_b.get_yticklabels(), cities_b):
    ytick.set_color(CITY_COLORS[city])

ax_b.set_xlim(-3.5, 6.5)
ax_b.set_ylim(-0.75, len(cities_b) - 0.35)
ax_b.set_xlabel('Contribution to ' + fs.DELTA + 'CF (%)', fontsize=fs.FS_LABEL, labelpad=2)
fs.clean_ax(ax_b, grid_axis='x')

ax_b.legend(handles=[Patch(facecolor=COL_RAD, alpha=0.88, label='Radiation'),
                     Patch(facecolor=COL_TEMP, alpha=0.88, label='Temperature'),
                     Patch(facecolor=COL_INTER, alpha=0.88, label='Interaction')],
            loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=3,
            fontsize=fs.FS_LEGEND, frameon=False,
            handlelength=1.1, handleheight=0.9, handletextpad=0.4,
            columnspacing=1.1)

fs.panel_label(ax_b, 'b', x=-0.155, y=1.05)

period_keys_c = ['Near future', 'Mid-term future', 'End of the century']

end_values_c = {}
for city in all_cities:
    sub = df_c[df_c['City'] == city]
    y_vals, ci_vals = [0.0], [0.0]
    for p in period_keys_c:
        row = sub[sub['Time_Period'] == p].iloc[0]
        y_vals.append(row['load_delta'])
        ci_vals.append(row['load_std'])

    end_values_c[city] = y_vals[-1]
    color = CITY_COLORS[city]
    y_arr, ci_arr = np.array(y_vals), np.array(ci_vals)
    ax_c.fill_between(period_x, y_arr - ci_arr, y_arr + ci_arr,
                      color=color, alpha=0.10, linewidth=0, zorder=1)
    ax_c.plot(period_x, y_vals, '-', color=color, linewidth=1.05, zorder=3)
    ax_c.plot(period_x, y_vals, 'o', color=color, markersize=2.4,
              markeredgewidth=0, zorder=4)

ax_c.axhline(0, color=fs.COL_TEXT, linewidth=0.5, zorder=2)

label_pos_c = place_labels_no_overlap(list(end_values_c.items()), min_sep=0.72)
for city, lab_y in label_pos_c.items():
    color, actual_y = CITY_COLORS[city], end_values_c[city]
    if abs(lab_y - actual_y) > 0.05:
        ax_c.plot([3, 3.16], [actual_y, lab_y], color=color,
                  linewidth=0.4, alpha=0.6, zorder=2)
    ax_c.text(3.22, lab_y, city, fontsize=fs.FS_ANNOT, fontweight='bold',
              color=color, va='center', ha='left')

ax_c.set_xticks(period_x)
ax_c.set_xticklabels(xticklabels, fontsize=fs.FS_TICK)
ax_c.set_ylabel(fs.DELTA + 'Load (%, vs historical)', fontsize=fs.FS_LABEL, labelpad=2)
ax_c.set_xlim(-0.15, 4.20)
ax_c.set_ylim(min(end_values_c.values()) - 1.4, max(end_values_c.values()) + 1.4)
fs.clean_ax(ax_c, grid_axis='y')
fs.panel_label(ax_c, 'c', x=-0.175, y=1.05)

city_order_d = ['SZH', 'LOA', 'SPO', 'JHB', 'MEL', 'AMS']
y_pos_d = np.arange(len(city_order_d))[::-1]

ZONE_COLORS = {'Cwa': '#F8D9D9', 'Csa/Cwb': '#F7EAC5', 'Cfb': '#D8E2F0'}
ZONE_LABEL_COLORS = {'Cwa': '#B14242', 'Csa/Cwb': '#B07A1F', 'Cfb': '#2C6494'}

city_y_map = dict(zip(city_order_d, y_pos_d))
band_ranges = {
    'Cwa':     (city_y_map['SZH'] - 0.5, city_y_map['SZH'] + 0.5),
    'Csa/Cwb': (min(city_y_map[c] for c in ('LOA', 'SPO', 'JHB')) - 0.5,
                max(city_y_map[c] for c in ('LOA', 'SPO', 'JHB')) + 0.5),
    'Cfb':     (min(city_y_map[c] for c in ('MEL', 'AMS')) - 0.5,
                max(city_y_map[c] for c in ('MEL', 'AMS')) + 0.5),
}

for zone, (y_lo, y_hi) in band_ranges.items():
    ax_d.axhspan(y_lo, y_hi, color=ZONE_COLORS[zone], alpha=0.45, zorder=0)
for zone in ('Cwa', 'Csa/Cwb'):
    ax_d.axhline(band_ranges[zone][0], color='#BBBBBB',
                 linewidth=0.4, linestyle='--', zorder=1)

bar_h_d = 0.30
CONNECTOR_CITIES = {'SZH': ('pos',), 'JHB': ('pos', 'neg'), 'MEL': ('pos', 'neg')}
LABEL_Y_OFFSETS = {
    'SZH': {'near': 0.43, 'end': -0.08},
    'JHB': {'near': 0.32, 'end': -0.28},
    'MEL': {'near': 0.33, 'end': -0.12},
}

for city in city_order_d:
    row = df_d[df_d['city'] == city].iloc[0]
    y_c = city_y_map[city]

    ax_d.barh(y_c + 0.17,  row['pos_near'], height=bar_h_d, color=COL_HEAT,
              alpha=0.30, edgecolor='white', linewidth=0.25, zorder=3)
    ax_d.barh(y_c + 0.17, -row['neg_near'], height=bar_h_d, color=COL_COLD,
              alpha=0.30, edgecolor='white', linewidth=0.25, zorder=3)
    ax_d.barh(y_c - 0.17,  row['pos_end'],  height=bar_h_d, color=COL_HEAT,
              alpha=0.95, edgecolor='white', linewidth=0.25, zorder=3)
    ax_d.barh(y_c - 0.17, -row['neg_end'],  height=bar_h_d, color=COL_COLD,
              alpha=0.95, edgecolor='white', linewidth=0.25, zorder=3)

    if city in CONNECTOR_CITIES:
        directions = CONNECTOR_CITIES[city]
        offsets = LABEL_Y_OFFSETS.get(city, {'near': 0.30, 'end': -0.30})
        if 'pos' in directions:
            xn, xe = row['pos_near'], row['pos_end']
            ax_d.plot([xn, xe], [y_c + 0.17, y_c - 0.17], linestyle=(0, (3, 2)),
                      color=COL_HEAT, linewidth=0.7, alpha=0.85, zorder=4)
            ax_d.scatter([xn, xe], [y_c + 0.17, y_c - 0.17], s=6, color=COL_HEAT,
                         alpha=0.9, edgecolor='white', linewidth=0.4, zorder=5)
            ax_d.text(xn + 0.5, y_c + offsets['near'], f'{xn:.1f}%', fontsize=fs.FS_FOOT,
                      color=COL_HEAT, va='center', ha='left',
                      fontweight='bold', zorder=6)
            ax_d.text(xe + 0.5, y_c + offsets['end'], f'{xe:.1f}%', fontsize=fs.FS_FOOT,
                      color=COL_HEAT, va='center', ha='left',
                      fontweight='bold', zorder=6)
        if 'neg' in directions:
            xn, xe = -row['neg_near'], -row['neg_end']
            ax_d.plot([xn, xe], [y_c + 0.17, y_c - 0.17], linestyle=(0, (3, 2)),
                      color=COL_COLD, linewidth=0.7, alpha=0.85, zorder=4)
            ax_d.scatter([xn, xe], [y_c + 0.17, y_c - 0.17], s=6, color=COL_COLD,
                         alpha=0.9, edgecolor='white', linewidth=0.4, zorder=5)
            ax_d.text(xn - 0.5, y_c + offsets['near'], f'{-xn:.1f}%', fontsize=fs.FS_FOOT,
                      color=COL_COLD, va='center', ha='right',
                      fontweight='bold', zorder=6)
            ax_d.text(xe - 0.5, y_c + offsets['end'], f'{-xe:.1f}%', fontsize=fs.FS_FOOT,
                      color=COL_COLD, va='center', ha='right',
                      fontweight='bold', zorder=6)

    elif row['pos_end'] > 4.0 or row['neg_end'] > 4.0:
        if row['pos_end'] > 4.0:
            ax_d.text(row['pos_end'] + 0.5, y_c - 0.17, f"{row['pos_end']:.1f}",
                      fontsize=fs.FS_FOOT, color=COL_HEAT, va='center',
                      ha='left', fontweight='bold')
        if row['neg_end'] > 4.0:
            ax_d.text(-row['neg_end'] - 0.5, y_c - 0.17, f"{row['neg_end']:.1f}",
                      fontsize=fs.FS_FOOT, color=COL_COLD, va='center',
                      ha='right', fontweight='bold')

ax_d.axvline(0, color=fs.COL_TEXT, linewidth=0.6, zorder=2)

ax_d.set_yticks(y_pos_d)
ax_d.set_yticklabels(city_order_d, fontsize=fs.FS_TICK, fontweight='bold')
for ytick, city in zip(ax_d.get_yticklabels(), city_order_d):
    ytick.set_color(CITY_COLORS[city])

max_neg, max_pos = df_d['neg_end'].max(), df_d['pos_end'].max()
xlim_left  = -max_neg * 1.32
xlim_right = max(max_pos * 1.7, 12) + 6   # room for the Köppen tags on the right
ax_d.set_xlim(xlim_left, xlim_right)
ax_d.xaxis.set_major_locator(mticker.MultipleLocator(5))
ax_d.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{abs(v):.0f}'))
ax_d.set_xlabel('% of annual hours', fontsize=fs.FS_LABEL, labelpad=2)
fs.clean_ax(ax_d, grid_axis='x')

for zone, (y_lo, y_hi) in band_ranges.items():
    ax_d.text(xlim_right - 0.4, (y_lo + y_hi) / 2, zone, fontsize=fs.FS_FOOT,
              fontstyle='italic', color=ZONE_LABEL_COLORS[zone],
              va='center', ha='right', fontweight='bold')

ax_d.set_ylim(-0.75, len(city_order_d) - 0.5 + 0.35)
fs.panel_label(ax_d, 'd', x=-0.155, y=1.05)

heat_pair = (Patch(facecolor=COL_HEAT, alpha=0.30, edgecolor='none'),
             Patch(facecolor=COL_HEAT, alpha=0.95, edgecolor='none'))
cold_pair = (Patch(facecolor=COL_COLD, alpha=0.30, edgecolor='none'),
             Patch(facecolor=COL_COLD, alpha=0.95, edgecolor='none'))
ax_d.legend([heat_pair, cold_pair], ['> +10%', '< \u221210%'],
            handler_map={tuple: HandlerTuple(ndivide=None, pad=0.0)},
            loc='upper center', bbox_to_anchor=(0.5, -0.16), ncol=2,
            fontsize=fs.FS_LEGEND, frameon=False,
            handlelength=1.6, handletextpad=0.35, handleheight=0.9,
            columnspacing=1.6)

fs.save_figure(fig, OUT_BASE)
plt.close(fig)
