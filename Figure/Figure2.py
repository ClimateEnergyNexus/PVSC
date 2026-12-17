import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy.stats import gaussian_kde

import figstyle as fs

warnings.filterwarnings('ignore')
fs.apply_style()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pv-data', required=True, type=Path)
    parser.add_argument('--energy-reduction-data', required=True, type=Path)
    parser.add_argument('--station-results', required=True, type=Path)
    parser.add_argument('--payback-results', required=True, type=Path)
    parser.add_argument('--carbon-factor-data', required=True, type=Path)
    parser.add_argument('--removed-stations', required=True, type=Path)
    parser.add_argument('--output-base', required=True, type=Path)
    return parser.parse_args()


args = parse_args()
PV_XLSX = args.pv_data
ER_CSV = args.energy_reduction_data
SL_CSV = args.station_results
SL_PB1 = args.payback_results
CF_XLSX = args.carbon_factor_data
RM_CSV = args.removed_stations
OUT_BASE = args.output_base

C_LOAD = '#264653'
C_NET  = '#2A9D8F'
C_PV   = '#E76F51'
C_FILL = '#A8DADC'

CITY_COL = {
    'AMS': '#4472C4', 'JHB': '#C0393B', 'LOA': '#E8916A',
    'MEL': '#5B9BD5', 'SPO': '#C55A2D', 'SZH': '#548235',
}
CITIES = fs.CITIES
KOP    = fs.KOPPEN

pv_df  = pd.read_excel(PV_XLSX)
er_df  = pd.read_csv(ER_CSV)
sl_df  = pd.read_csv(SL_CSV,  encoding='utf-8-sig')
sl_pb1 = pd.read_csv(SL_PB1, encoding='utf-8-sig')
cf_df  = pd.read_excel(CF_XLSX)
rm_df  = pd.read_csv(RM_CSV)

outlier_keys = set(zip(rm_df['city'], rm_df['site_id'].astype(int)))

base_prof = pv_df[(pv_df['ssp'] == 'ERA5') & (pv_df['period'] == 'Historic')].copy()
hist_sl   = sl_df[(sl_df['ssp'] == 'ERA5') & (sl_df['period'] == '1986-2000')].copy()
hist_sl['npv_per_spot']    = hist_sl['npv_usd'] / hist_sl['charger_num']
hist_sl['pv_kwh_per_spot'] = hist_sl['avg_pv_gen_kwh'] / hist_sl['charger_num']

hist_dpb = sl_pb1[(sl_pb1['ssp'] == 'ERA5') & (sl_pb1['period'] == '1986-2000')].copy()
hist_dpb = hist_dpb[~hist_dpb.apply(
    lambda r: (r['city'], int(r['site_id'])) in outlier_keys, axis=1)].copy()
npv_col = 'incremental_npv_usd' if 'incremental_npv_usd' in hist_dpb.columns else 'npv_usd'
pay_col = 'incremental_payback_years' if 'incremental_payback_years' in hist_dpb.columns else 'payback_years'
hist_dpb['npv_per_spot'] = hist_dpb[npv_col] / hist_dpb['charger_num']

cf_mean = cf_df[cf_df['Year'].between(1986, 2000)][CITIES].mean()


def life_co2(city, years=15):
    return hist_sl[hist_sl['city'] == city]['pv_kwh_per_spot'] * cf_mean[city] * years / 1e6


npv_city = {c: hist_dpb[hist_dpb['city'] == c]['npv_per_spot'].values for c in CITIES}
pay_city = {c: hist_dpb[hist_dpb['city'] == c][pay_col].values for c in CITIES}

fig = plt.figure(figsize=(fs.FIG_W, fs.FIG_H), dpi=fs.DPI, facecolor='white')

gs_master = gridspec.GridSpec(
    2, 2, figure=fig,
    left=0.135, right=0.915, top=0.945, bottom=0.075,
    hspace=0.50, wspace=0.30,
    height_ratios=[0.56, 0.44], width_ratios=[0.54, 0.46],
)
gs_curves = gridspec.GridSpecFromSubplotSpec(
    2, 3, subplot_spec=gs_master[0, 0], hspace=0.62, wspace=0.38)

ax_rain = fig.add_subplot(gs_master[0, 1])
ax_co2  = fig.add_subplot(gs_master[1, 0])
ax_npv  = fig.add_subplot(gs_master[1, 1])

axes_curves = []
H = np.arange(24, dtype=float)
for idx, city in enumerate(CITIES):
    r, c = divmod(idx, 3)
    ax = fig.add_subplot(gs_curves[r, c])
    axes_curves.append(ax)

    sub = base_prof[base_prof['city'] == city].sort_values('hour')
    pv  = sub['pv_power_mean'].values.astype(float)
    ld  = sub['charge_power_mean'].values.astype(float)
    net = ld - pv

    ax.fill_between(H, net, ld, where=(ld >= net), color=C_FILL, alpha=0.60, zorder=1)
    ax.plot(H, ld,  color=C_LOAD, lw=0.95, ls='--')
    ax.plot(H, net, color=C_NET,  lw=1.3)
    ax.plot(H, pv,  color=C_PV,   lw=0.9, ls='-.')

    er_m = er_df[er_df['city'] == city]['energy_reduction_pct'].median()
    ax.text(0.04, 0.96, f'SSR = {er_m:.1f}%', transform=ax.transAxes,
            ha='left', va='top', fontsize=fs.FS_FOOT,
            color='#1A6E6E', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.22', fc='white',
                      ec=C_NET, lw=0.45, alpha=0.9))

    ax.set_title(f'{city} ({KOP[city]})', fontsize=fs.FS_TITLE, pad=3,
                 color=fs.COL_TEXT)
    ax.set_xlim(-0.5, 23.5)
    ax.set_xticks([0, 6, 12, 18, 23])
    ax.set_xticklabels(['00', '06', '12', '18', '23'])
    ax.set_ylim(0, max(pv.max(), ld.max()) * 1.30)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune='upper'))
    fs.clean_ax(ax)
    ax.tick_params(direction='in', length=1.6, pad=1.2)
    ax.yaxis.grid(True, color='#EEEEEE', lw=0.3, zorder=0)
    ax.set_axisbelow(True)

fig.canvas.draw()


def add_label(row, col, text):
    bb = gs_master[row, col].get_position(fig)
    letter_x = 0.020 if col == 0 else bb.x0 - 0.052
    fig.text(letter_x, bb.y1 + 0.012, text,
             fontsize=fs.FS_PANEL, fontweight='bold',
             color=fs.COL_TEXT, va='bottom', ha='left')


for (r_, c_), t_ in zip([(0, 0), (0, 1), (1, 0), (1, 1)], 'abcd'):
    add_label(r_, c_, t_)

a_bbox     = axes_curves[3].get_position()
panel_bbox = gs_master[0, 0].get_position(fig)

shared_label_x = panel_bbox.x0 - 0.042
for row_ax in (axes_curves[0], axes_curves[3]):
    row_box = row_ax.get_position()
    fig.text(shared_label_x, row_box.y0 + row_box.height / 2,
             'Power per pile (kW)', rotation=90,
             ha='center', va='center', fontsize=fs.FS_LABEL)
fig.text((panel_bbox.x0 + panel_bbox.x1) / 2, a_bbox.y0 - 0.035,
         'Hour of day', ha='center', va='center', fontsize=fs.FS_LABEL)

leg_h  = 0.045
leg_y0 = a_bbox.y0 - 0.115

leg_handles = [
    Line2D([0], [0], color=C_LOAD, lw=0.95, ls='--', label='Original load'),
    Line2D([0], [0], color=C_NET,  lw=1.3,          label='Net load (after PV)'),
    Line2D([0], [0], color=C_PV,   lw=0.9, ls='-.', label='PV output'),
    mpatches.Patch(fc=C_FILL, alpha=0.7, ec='none',  label='Self-supplied energy'),
]
ax_leg = fig.add_axes([panel_bbox.x0, leg_y0,
                       panel_bbox.x1 - panel_bbox.x0, leg_h])
ax_leg.axis('off')
ax_leg.legend(handles=leg_handles, loc='center', ncol=2, frameon=False,
              fontsize=fs.FS_LEGEND, handlelength=2.0,
              columnspacing=1.6, labelspacing=0.35)

X_RIGHT = 92
y_labels = []
for yi, city in enumerate(CITIES[::-1]):
    col  = CITY_COL[city]
    vals = er_df[er_df['city'] == city]['energy_reduction_pct'].values
    cap  = np.percentile(vals, 97)
    vis  = vals[vals <= cap]

    if len(vis) >= 4:
        kde  = gaussian_kde(vis, bw_method='scott')
        xs   = np.linspace(0, cap, 300)
        dens = kde(xs)
        dens = dens / dens.max() * 0.42
        ax_rain.fill_between(xs, yi, yi + dens, color=col, alpha=0.65, zorder=2)
        ax_rain.plot(xs, yi + dens, color=col, lw=0.45, alpha=0.5, zorder=2)

    q25, q50, q75 = np.percentile(vals, [25, 50, 75])
    iqr = q75 - q25
    wlo = max(vals[vals >= q25 - 1.5 * iqr].min(), vals.min())
    whi = min(vals[vals <= q75 + 1.5 * iqr].max(), cap)
    bh  = 0.15

    ax_rain.fill_betweenx([yi - bh, yi + bh], q25, q75, color=col, alpha=0.90, zorder=4)
    ax_rain.plot([q50, q50], [yi - bh, yi + bh], color='white', lw=1.2, zorder=5)
    ax_rain.plot([wlo, q25], [yi, yi], color=col, lw=0.75, zorder=4)
    ax_rain.plot([q75, whi], [yi, yi], color=col, lw=0.75, zorder=4)
    for w in (wlo, whi):
        ax_rain.plot([w, w], [yi - bh * 0.7, yi + bh * 0.7], color=col, lw=0.75, zorder=4)

    rng   = np.random.default_rng(42 + yi)
    ns    = min(len(vis), 300)
    idx_s = rng.choice(len(vis), size=ns, replace=False)
    ax_rain.scatter(vis[idx_s], yi + rng.uniform(-0.42, -0.18, ns),
                    s=1.8, color=col, alpha=0.30, edgecolors='none', zorder=3)

    ax_rain.text(cap + 1.6, yi + 0.20, f'med = {q50:.1f}%',
                 fontsize=fs.FS_FOOT, color=col, ha='left', va='bottom',
                 fontweight='bold')
    y_labels.append(f'{city}\n({KOP[city]})')

ax_rain.set_yticks(range(len(CITIES)))
ax_rain.set_yticklabels(y_labels, fontsize=fs.FS_TICK)
ax_rain.set_xlim(-3, X_RIGHT)
ax_rain.set_ylim(-0.6, len(CITIES) - 0.2)
ax_rain.set_xlabel('Self-sufficiency ratio per pile (%)', fontsize=fs.FS_LABEL, labelpad=2)
ax_rain.axvline(0, color='#CCCCCC', lw=0.4)
ax_rain.xaxis.grid(True, color='#EEEEEE', lw=0.3, zorder=0)
fs.clean_ax(ax_rain)
ax_rain.set_axisbelow(True)
ax_rain.tick_params(direction='in')

co2_vals = [life_co2(c, years=15).median() for c in CITIES]
x = np.arange(len(CITIES))

ax_co2.bar(x, co2_vals, color=[CITY_COL[c] for c in CITIES],
           edgecolor='white', linewidth=0.4, width=0.58, zorder=3, alpha=0.72)
for xi, val in enumerate(co2_vals):
    ax_co2.text(xi, val + max(co2_vals) * 0.02, f'{val:.1f}',
                ha='center', va='bottom', fontsize=fs.FS_ANNOT,
                fontweight='bold', color=fs.COL_TEXT)

ax_co2.set_xticks(x)
ax_co2.set_xticklabels([f'{c}\n({KOP[c]})' for c in CITIES], fontsize=fs.FS_TICK)
ax_co2.set_ylabel(r'Operational-phase $\mathregular{CO_2}$' + '\nreduction (t per pile)',
                  fontsize=fs.FS_LABEL, labelpad=2)
ax_co2.yaxis.grid(True, color='#EEEEEE', lw=0.3, zorder=0)
fs.clean_ax(ax_co2)
ax_co2.set_axisbelow(True)
ax_co2.tick_params(direction='in')
ax_co2.set_ylim(0, max(co2_vals) * 1.22)

npv_meds = np.array([np.median(npv_city[c]) for c in CITIES]) / 1000

ax_npv.bar(x, npv_meds,
           color=[CITY_COL[c] for c in CITIES],
           edgecolor='white', linewidth=0.4, width=0.58, zorder=3, alpha=0.78)
for xi, val in enumerate(npv_meds):
    ax_npv.text(xi, val + max(npv_meds) * 0.04, f'${val:.1f}k',
                ha='center', va='bottom', fontsize=fs.FS_ANNOT,
                fontweight='bold', color=fs.COL_TEXT)

ax_npv.set_xticks(x)
ax_npv.set_xticklabels([f'{c}\n({KOP[c]})' for c in CITIES], fontsize=fs.FS_TICK)
ax_npv.set_ylabel('Incremental NPV per pile\n(k US$, S\u2212G)', fontsize=fs.FS_LABEL, labelpad=2)
ax_npv.yaxis.grid(True, color='#EEEEEE', lw=0.3, zorder=0)
fs.clean_ax(ax_npv)
ax_npv.set_axisbelow(True)
ax_npv.tick_params(direction='in')
ax_npv.set_ylim(0, max(npv_meds) * 2.35)

ax_pay = ax_npv.twinx()
ax_pay.spines['top'].set_visible(False)
ax_pay.spines['right'].set_visible(True)
ax_pay.spines['right'].set_linewidth(fs.LW_AXIS)
ax_pay.spines['right'].set_color('#888888')

pay_meds = np.array([np.median(pay_city[c]) for c in CITIES])
ax_pay.plot(x, pay_meds, color='#444444', lw=0.9, ls='--',
            marker='D', ms=3.8, markerfacecolor='white',
            markeredgecolor='#444444', markeredgewidth=0.9, zorder=6)

for xi, val in enumerate(pay_meds):
    if CITIES[xi] in ('JHB', 'MEL', 'SZH'):
        ax_pay.text(xi, val - 0.40, f'{val:.1f} yr', ha='center', va='top',
                    fontsize=fs.FS_ANNOT, color='#444444', fontweight='bold')
    else:
        ax_pay.text(xi, val + 0.35, f'{val:.1f} yr', ha='center', va='bottom',
                    fontsize=fs.FS_ANNOT, color='#444444', fontweight='bold')

ax_pay.set_ylabel('Incremental payback (yr)', fontsize=fs.FS_LABEL,
                  color='#444444', labelpad=2)
ax_pay.tick_params(axis='y', colors='#444444', direction='in',
                   length=fs.TICK_LEN, labelsize=fs.FS_TICK)
ax_pay.set_ylim(-max(pay_meds) * 1.15, max(pay_meds) * 1.25)
ax_pay.set_yticks([0, 2, 4, 6])

leg_d = [
    mpatches.Patch(facecolor='#555555', alpha=0.80, label='Incremental NPV (S\u2212G)'),
    Line2D([0], [0], marker='D', color='#444444', ms=3.6, ls='--',
           mfc='white', mew=0.9, label='Incremental payback'),
]
ax_npv.legend(handles=leg_d, loc='upper center', bbox_to_anchor=(0.5, 1.12),
              ncol=2, fontsize=fs.FS_LEGEND, frameon=False,
              handlelength=1.6, columnspacing=1.0)

fs.PNG_DPI = 300
fs.save_figure(fig, OUT_BASE)
plt.close(fig)
