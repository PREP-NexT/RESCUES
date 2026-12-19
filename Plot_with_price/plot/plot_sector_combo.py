# -*- coding: utf-8 -*-
"""composite figure for 26-sector hydroclimate value-added losses.
Input: trloss.csv, columns Sector, Scenario, SSP126, SSP585.
Output: publication-quality PNG, PDF and SVG, plus a descriptive top-sector table.
Loss rates are percentages; values in this file represent mean annual sector losses.
"""
#%%
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import LogFormatterMathtext, LogLocator, FuncFormatter
import matplotlib.font_manager as font_manager
font_dir = Path("/Users/sophiazhang/anaconda3/envs/shuoz/lib/python3.11/site-packages/matplotlib/mpl-data/fonts/ttf")
font_paths = [
    font_dir / "Myriad Pro Regular.ttf",
    font_dir / "Myriad Pro Bold.ttf",
    font_dir / "MYRIADPRO-SEMIBOLD.OTF"
]

for path in font_paths:
    font_manager.fontManager.addfont(str(path))

plt.rcParams["font.family"] = "Myriad Pro"

# ---------------- User settings ----------------
INPUT_CSV = Path('/Users/sophiazhang/Documents/Research/RESCUES/Plot_with_price/trloss.csv')
OUTPUT_DIR = Path('/Users/sophiazhang/Documents/Research/RESCUES/Plot_with_price/FigExtreme')
# To test with an uploaded file, change INPUT_CSV above to its local path.
TOP_N = 10
DPI = 450
COLOR_126 = '#168D94'
COLOR_585 = '#BA6CA7'
HEAT_CMAP = 'YlOrRd'
# -----------------------------------------------

SCENARIOS = [
    'Pluvial Extreme', 'Drought Extreme', 'Compound Extreme',
    'Pluvial Severe', 'Drought Severe', 'Compound Severe',
    'Pluvial Moderate', 'Drought Moderate', 'Compound Moderate'
]
SCENARIO_TICK = ['Pluvial', 'Drought', 'Compound'] * 3
SECTOR_RENAME = {
    'Hotels and Restraurants': 'Hotels and Restaurants',
    'Finacial Intermediation and Business Activities': 'Financial and Business Activities',
    'Textiles and Wearing Apparel': 'Textiles and Apparel',
    'Petroleum, Chemical and Non-Metallic Mineral Products': 'Petroleum and Chemicals',
    'Education, Health and Other Services': 'Education, Health and Services',
    'Post and Telecommunications': 'Post and Telecom',
    'Electricity, Gas and Water': 'Electricity, Gas and Water',
    'Re-export & Re-import': 'Re-export and Re-import',
}


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(INPUT_CSV)
    required = {'Sector', 'Scenario', 'SSP126', 'SSP585'}
    if not required.issubset(df.columns):
        raise ValueError(f'Missing columns: {required - set(df.columns)}')
    if df.duplicated(['Sector', 'Scenario']).any():
        raise ValueError('Duplicate Sector/Scenario entries found')
    if not df[['SSP126', 'SSP585']].apply(np.isfinite).all().all():
        raise ValueError('Missing or non-finite loss rates')
    if (df[['SSP126','SSP585']] <= 0).any().any():
        raise ValueError('Log color scale requires all values > 0. Use symlog for zero/negative losses.')
    if set(df.Scenario) != set(SCENARIOS):
        raise ValueError('Scenario categories differ from expected nine scenarios')

    df['Sector_short'] = df['Sector'].replace(SECTOR_RENAME)
    if df.Sector_short.nunique() != df.Sector.nunique():
        raise ValueError('Sector shortened names are not unique')
    # Sector rank based on the descriptive equal-weight mean across all 9 categories and both SSPs.
    rankings = (df.groupby('Sector_short')[['SSP126','SSP585']].mean()
                .assign(overall=lambda x: x[['SSP126','SSP585']].mean(axis=1))
                .sort_values('overall', ascending=False))
    sectors = rankings.index.tolist()
    n_sectors = len(sectors)
    matrices = {}
    for ssp in ['SSP126', 'SSP585']:
        matrices[ssp] = (df.pivot(index='Sector_short',columns='Scenario',values=ssp)
                         .loc[sectors, SCENARIOS].to_numpy())

    plt.rcParams.update({
        'font.size': 8.5,
        'axes.linewidth': 0.8,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'savefig.facecolor': 'none',
        'axes.spines.top': False,
        'axes.spines.right': False,
    })
    fig = plt.figure(figsize=(9, 6), facecolor='none')
    gs = fig.add_gridspec(1, 3, width_ratios=[1,1,1.04], left=0.235,
                          right=0.975, top=0.820, bottom=0.27, wspace=0.13)
    axs = [fig.add_subplot(gs[0,j]) for j in range(3)]

    all_values = df[['SSP126','SSP585']].to_numpy()
    vmin = 1e-5 # fixed lower bound to make log-scale readable and reusable
    vmax = 2.0
    norm = LogNorm(vmin=vmin, vmax=vmax)
    ims = []
    for k, ssp in enumerate(['SSP126','SSP585']):
        ax = axs[k]
        im = ax.imshow(matrices[ssp], cmap=HEAT_CMAP, norm=norm,
                       origin='upper', aspect='auto', interpolation='nearest')
        ims.append(im)
        ax.set_title(f"{'a' if k==0 else 'b'}  {ssp}", loc='left',
                     fontweight='bold', fontsize=12, pad=15)
        ax.set_xticks(np.arange(9))
        ax.set_xticklabels(SCENARIO_TICK, rotation=55, ha='right', fontsize=8)
        ax.set_yticks(np.arange(n_sectors))
        if k == 0:
            ax.set_yticklabels(sectors, fontsize=8)
            ax.tick_params(axis='y', length=0, pad=7)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis='y', length=0)
        ax.tick_params(axis='x', length=0, pad=5)
        for x in [2.5, 5.5]:
            ax.axvline(x, color='white', linewidth=2.3)
        # light cell edges
        ax.set_xticks(np.arange(-.5,9,1), minor=True)
        ax.set_yticks(np.arange(-.5,n_sectors,1), minor=True)
        ax.grid(which='minor', color='white', linewidth=.35, alpha=.7)
        ax.tick_params(which='minor', bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        # Groups: text above panels, no added legend
        for cx, label in zip([1, 4, 7], ['Extreme','Severe','Moderate']):
            ax.text(cx, -0.7, label, ha='center', va='bottom',
                    fontsize=8.5, color='#404040')

    # Panel c: top 10 sectors, dot-and-line chart of descriptive 9-category mean
    ax = axs[2]
    ranking_top = rankings.head(TOP_N).iloc[::-1]
    y = np.arange(TOP_N)
    ax.hlines(y, ranking_top['SSP126'], ranking_top['SSP585'], color='#B7B7B7', lw=1.3, zorder=1)
    ax.scatter(ranking_top['SSP126'], y, s=38, color=COLOR_126,
               edgecolor='white', linewidth=.5, zorder=3, label='SSP126')
    ax.scatter(ranking_top['SSP585'], y, s=38, color=COLOR_585,
               edgecolor='white', linewidth=.5, zorder=3, label='SSP585')
    ax.set_xscale('log')
    ax.set_yticks(y)
    ax.set_yticklabels(ranking_top.index.tolist(), fontsize=8)
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position('right')
    ax.tick_params(axis='y', length=0, pad=8)
    ax.set_xlim(0.001, 1.3)
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=5))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f'{x:g}'))
    ax.grid(axis='x', color='#E6E6E6', linewidth=.8)
    ax.set_axisbelow(True)
    ax.set_xlabel('Mean annual VA loss rate (%)', fontsize=8.5, labelpad=8)
    ax.set_title(f'c  Top {TOP_N} sectors', loc='left', fontweight='bold', fontsize=12, pad=15)
    ax.legend(loc='lower right', frameon=False, fontsize=8, ncol=1)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Shared heatmap color bar below two panels, without overlapping rotated labels
    pos0, pos1 = axs[0].get_position(), axs[1].get_position()
    cax = fig.add_axes([pos0.x0, 0.12, pos1.x1-pos0.x0, 0.016])
    cb = fig.colorbar(ims[0], cax=cax, orientation='horizontal')
    cb.set_label('Mean annual sectoral value-added loss rate (%) — logarithmic colour scale',
                 fontsize=9, labelpad=4)
    cb.set_ticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1])
    cb.set_ticklabels(['0.00001','0.0001','0.001','0.01','0.1','1'])
    cb.ax.tick_params(labelsize=8, length=2)
    cb.outline.set_visible(False)

    stem = OUTPUT_DIR / 'Figure_Sector_Composite'
    for ext in ['png','pdf','svg']:
        fig.savefig(stem.with_suffix('.'+ext), dpi=DPI, bbox_inches='tight', pad_inches=.12)
    plt.close(fig)
    rankings.to_csv(OUTPUT_DIR/'Sector_Ranking_Descriptive.csv', float_format='%.7f')
    print('Saved:', stem)
    print('Number of sectors:', n_sectors)
    print(rankings.head(10).round(6))

if __name__ == '__main__':
    main()

# %%
