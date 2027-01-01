"""Builds notebooks/01_EDA.ipynb (Final Project, section 2: EDA).

Run:  python scripts/build_eda_nb.py
Then: jupyter nbconvert --to notebook --execute --inplace notebooks/01_EDA.ipynb
      jupyter nbconvert --to html notebooks/01_EDA.ipynb
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

# --------------------------------------------------------------------------------------
md(r"""
# Where Was This Photo Taken, and Is It Even Real?
## Part 2: Exploratory Data Analysis

**Dataset:** OpenStreetView-5M (Astruc et al., CVPR 2024). 4.89 M street-view photos with GPS, from the `osv5m/osv5m` Hugging Face repo (CC-BY-SA 4.0).

**Our working sample:** 50 countries × **3,000 photos = 150,000 photos**, drawn at random from the OSV-5M train split (seed 42) with **a cap of 300 photos (10%) per photographer per country**.
Why the cap: OSV-5M is crowd-sourced and some countries are dominated by one person. In our first, uncapped sample, Morocco and Moldova ended up with a *single* training photographer, so models learned one car instead of one country (section 3).
Countries are taken in order of photo count; a country qualifies only if it can fill 3,000 photos under the cap. Pakistan, Moldova and the UAE could not and were skipped, so Bulgaria and Lithuania come in.
Photos were fetched one by one from the remote zips (HTTP byte ranges) and resized to 256 px on the short side. See `scripts/01`–`05` for the pipeline.

**Questions this notebook answers**
1. What information does each photo come with, and what is missing?
2. Where are the photos, and how unbalanced is the full dataset?
3. Who took them and when? Photographers are a source of leakage, so we look at them closely.
4. How do climate, land cover and driving side relate to country?
5. What do the images themselves look like: size, brightness, colour, and bad photos?
6. How do real photos and AI-generated fakes differ (the Problem 2 data)?
""")

code(r"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from IPython.display import display

ROOT = Path('../data/osv50')
FIG = Path('../figures/eda'); FIG.mkdir(parents=True, exist_ok=True)
SEED = 42
rng = np.random.default_rng(SEED)

# ---- chart style (reference palette from our dataviz guide) --------------------------
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
INK, INK2, MUTED, GRID, AXIS, SURF = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7', '#fcfcfb'
SEQ = LinearSegmentedColormap.from_list('seq_blue', ['#f0f5fc', '#cde2fb', '#9ec5f4', '#6da7ec',
                                                     '#3987e5', '#256abf', '#184f95', '#0d366b'])
plt.rcParams.update({
    'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF,
    'font.family': ['Segoe UI', 'DejaVu Sans'], 'font.size': 10,
    'axes.edgecolor': AXIS, 'axes.linewidth': 0.8, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'axes.titlesize': 12, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'axes.titlepad': 10,
    'text.color': INK, 'axes.labelcolor': INK2, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'xtick.labelcolor': INK2, 'ytick.labelcolor': INK2, 'legend.frameon': False, 'figure.dpi': 100,
})
def save(fig, name):
    fig.savefig(FIG / f'{name}.png', dpi=150, bbox_inches='tight')
""")

code(r"""
# ---- code legends ---------------------------------------------------------------------
# OSV-5M does not document its integer codes. We matched them against known geography (checks below):
# climate = Koppen-Geiger classes of Beck et al. 2018 (1-30, 0 = no data),
# land_cover = FAO GLC-SHARE classes (1-11, 0 = no data), drive_side 1 = left-hand traffic.
KOPPEN = dict(enumerate(['none', 'Af', 'Am', 'Aw', 'BWh', 'BWk', 'BSh', 'BSk', 'Csa', 'Csb', 'Csc', 'Cwa', 'Cwb',
                         'Cwc', 'Cfa', 'Cfb', 'Cfc', 'Dsa', 'Dsb', 'Dsc', 'Dsd', 'Dwa', 'Dwb', 'Dwc', 'Dwd',
                         'Dfa', 'Dfb', 'Dfc', 'Dfd', 'ET', 'EF']))
KOPPEN_GROUP = {'A': 'Tropical', 'B': 'Arid', 'C': 'Temperate', 'D': 'Continental', 'E': 'Polar', 'n': 'No data'}
LAND = {0: 'No data', 1: 'Artificial', 2: 'Cropland', 3: 'Grassland', 4: 'Tree cover', 5: 'Shrubland',
        6: 'Flooded veg.', 7: 'Mangroves', 8: 'Sparse veg.', 9: 'Bare soil', 10: 'Snow/glacier', 11: 'Water'}
LEFT_HAND = {'AU', 'CY', 'GB', 'ID', 'IE', 'IN', 'JP', 'NZ', 'TH', 'ZA'}   # ground truth for our 50 countries

NAMES = {'AE': 'UAE', 'AR': 'Argentina', 'AT': 'Austria', 'AU': 'Australia', 'BE': 'Belgium', 'BO': 'Bolivia',
         'BR': 'Brazil', 'BY': 'Belarus', 'CA': 'Canada', 'CH': 'Switzerland', 'CL': 'Chile', 'CO': 'Colombia',
         'CY': 'Cyprus', 'CZ': 'Czechia', 'DE': 'Germany', 'DK': 'Denmark', 'EE': 'Estonia', 'ES': 'Spain',
         'FI': 'Finland', 'FR': 'France', 'GB': 'United Kingdom', 'GR': 'Greece', 'HR': 'Croatia', 'HU': 'Hungary',
         'ID': 'Indonesia', 'IE': 'Ireland', 'IN': 'India', 'IT': 'Italy', 'JP': 'Japan', 'LV': 'Latvia',
         'MA': 'Morocco', 'MD': 'Moldova', 'MX': 'Mexico', 'NL': 'Netherlands', 'NO': 'Norway', 'NZ': 'New Zealand',
         'PE': 'Peru', 'PL': 'Poland', 'PT': 'Portugal', 'RO': 'Romania', 'RS': 'Serbia', 'RU': 'Russia',
         'SE': 'Sweden', 'SK': 'Slovakia', 'TH': 'Thailand', 'TN': 'Tunisia', 'TR': 'Turkey', 'TW': 'Taiwan',
         'US': 'United States', 'ZA': 'South Africa', 'PK': 'Pakistan', 'BG': 'Bulgaria', 'LT': 'Lithuania'}
CONTINENT = {**{c: 'Europe' for c in 'AT BE BG BY CH CY CZ DE DK EE ES FI FR GB GR HR HU IE IT LT LV MD NL NO PL PT RO RS RU SE SK'.split()},
             **{c: 'Asia' for c in 'AE ID IN JP TH TR TW'.split()}, **{c: 'Africa' for c in 'MA TN ZA'.split()},
             **{c: 'North America' for c in 'CA MX US'.split()}, **{c: 'South America' for c in 'AR BO BR CL CO PE'.split()},
             **{c: 'Oceania' for c in 'AU NZ'.split()}}
CONT_ORDER = ['Europe', 'Asia', 'Africa', 'North America', 'South America', 'Oceania']

# ---- load -------------------------------------------------------------------------------
df = pd.read_csv(ROOT / 'meta/index.csv', dtype={'id': str, 'creator_id': str, 'sequence': str, 'captured_at': str})
df = (df.merge(pd.read_csv(ROOT / 'meta/splits.csv', dtype={'id': str})[['id', 'group', 'split', 'split_random']], on='id')
        .merge(pd.read_csv(ROOT / 'meta/quality.csv', dtype={'id': str, 'dhash': str}), on='id'))
full_counts = pd.read_csv(ROOT / 'meta/train_country_counts.csv')

df['continent'] = df['country'].map(CONTINENT)
df['koppen'] = df['climate'].map(KOPPEN)
df['koppen_group'] = df['koppen'].str[0].map(KOPPEN_GROUP)
df['land'] = df['land_cover'].map(LAND)
df['left_hand'] = df['country'].isin(LEFT_HAND).astype(int)
df['date'] = pd.to_datetime(pd.to_numeric(df['captured_at']), unit='ms')
df['aspect'] = np.select([df.width / df.height > 1.6, df.width / df.height > 1.25], ['16:9', '4:3'], 'other')

# One fixed country order for every chart: by continent, then name.
ORDER = sorted(df['country'].unique(), key=lambda c: (CONT_ORDER.index(CONTINENT[c]), NAMES[c]))
print(f'{len(df):,} photos | {df.country.nunique()} countries | {df.creator_id.nunique():,} photographers | '
      f'{df.sequence.nunique():,} drives (sequences)')
""")

# --------------------------------------------------------------------------------------
md(r"""
## 1. What each photo comes with

Each photo has GPS, an administrative location from reverse geocoding (country, region, sub-region, city), four environmental labels looked up from global maps, and who took it and when.
""")

code(r"""
DESCR = {
    'latitude': 'GPS latitude', 'longitude': 'GPS longitude', 'country': 'ISO country code (our label for Problem 1)',
    'region': 'State / province', 'sub-region': 'County / district', 'city': 'Nearest city',
    'climate': 'Koppen-Geiger climate class (Beck et al. 2018)', 'land_cover': 'Land cover class (FAO GLC-SHARE)',
    'soil': 'Soil type (Digital Soil Map of the World)', 'drive_side': 'Driving side flag (1 = left)',
    'road_index': 'Road index (undocumented in OSV-5M)', 'dist_sea': 'Distance to sea (units undocumented)',
    'sequence': 'Drive / capture session ID', 'captured_at': 'Capture time (Unix ms)',
    'creator_id': 'Photographer ID', 'creator_username': 'Photographer name'}
info = pd.DataFrame({'description': DESCR,
                     'missing %': (df[list(DESCR)].isna().mean() * 100).round(2),
                     'unique values': df[list(DESCR)].nunique()})
display(info)
""")

md(r"""
**Checking the undocumented codes.** OSV-5M names the source maps but gives no code-to-label legend, so we checked each code against geography we already know.
""")

code(r"""
checks = pd.DataFrame({
    'most common climate': df.groupby('country')['koppen'].agg(lambda s: s.value_counts().index[0]),
    'share': df.groupby('country')['koppen'].agg(lambda s: s.value_counts(normalize=True).iloc[0]).round(2),
    'drive_side=1 share (OSV-5M)': df.groupby('country')['drive_side'].mean().round(2),
    'truly left-hand': df.groupby('country')['left_hand'].first().map({1: 'yes', 0: ''}),
}).loc[['TN', 'TH', 'IN', 'GB', 'SE', 'RU', 'ES', 'MA', 'JP', 'AU']]
checks.index = checks.index.map(NAMES)
display(checks)
big_cities = df[df.city.isin(['Paris', 'Tokyo', 'London', 'Moscow', 'Berlin', 'Madrid', 'Bangkok', 'Rome'])]
print('Land cover of photos taken in 8 capital cities:',
      big_cities['land'].value_counts(normalize=True).round(2).head(3).to_dict())
""")

md(r"""
* **Climate** matches Beck et al. 2018: Tunisia is mostly `BWh` (hot desert), Thailand `Aw` (tropical savanna), the UK `Cfb` (oceanic), Sweden and Russia `Dfb` (cold continental), Spain `BSk` (semi-arid) and Morocco `Csa` (Mediterranean).
* **Land cover** matches GLC-SHARE: 78% of photos taken in eight capital cities are class 1, *artificial surfaces*.
* **Driving side:** 1 means left-hand traffic. **But all 3,000 UK photos are coded 0 (right-hand).** This is an error in the OSV-5M metadata. We use our own ground-truth list (`LEFT_HAND`, 10 countries) everywhere, especially for the mirror test.
* `road_index` and `dist_sea` are not documented anywhere we could find, so we leave them out of the analysis.
* Missing values are rare and harmless. `sub-region` is empty for 36% of photos because many countries have no such level, `road_index` is missing for 4% and `region` for 1.5%. No photo is missing its country or GPS. 15 photos (0.01%) have no photographer ID; they are grouped by their drive (`sequence`) instead.
""")

# --------------------------------------------------------------------------------------
md(r"""
### 1.1 Univariate distributions of the photo-level features
""")

code(r"""
fig, axes = plt.subplots(2, 3, figsize=(15, 7.2))
def hbar(ax, s, title, top=None):
    s = s.sort_values(ascending=True)
    if top: s = s.tail(top)
    ax.barh([str(i) for i in s.index], s.values, color=BLUE, height=0.7)
    ax.set_title(title, fontsize=11); ax.grid(axis='y', visible=False); ax.tick_params(axis='y', labelsize=8.5)
    ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1))
hbar(axes[0, 0], df.koppen.value_counts(normalize=True), 'Climate class (Koppen), top 12', top=12)
hbar(axes[0, 1], df.land.value_counts(normalize=True), 'Land cover (GLC-SHARE)')
hbar(axes[0, 2], df.soil.astype(int).value_counts(normalize=True), 'Soil class (code; legend undocumented)')
ax = axes[1, 0]
ax.hist(df.latitude, bins=70, color=BLUE, edgecolor=SURF, linewidth=0.5)
ax.set_title('Latitude', fontsize=11); ax.set_xlabel('degrees'); ax.grid(axis='x', visible=False)
ax = axes[1, 1]
ax.hist(df.dist_sea, bins=60, color=BLUE, edgecolor=SURF, linewidth=0.5)
ax.set_title('Distance to sea (units undocumented)', fontsize=11); ax.grid(axis='x', visible=False)
ax = axes[1, 2]
ds = pd.Series({'right-hand': (df.left_hand == 0).mean(), 'left-hand': (df.left_hand == 1).mean()})
hbar(ax, ds, 'Driving side (our corrected labels)')
for a in axes.flat: a.yaxis.label.set_size(9)
fig.suptitle('Univariate distributions of the metadata features (150,000 photos)', x=0.01, ha='left', fontweight='bold')
fig.tight_layout(); save(fig, '00_univariate'); plt.show()

print(f"Climate: {df.koppen.nunique()} classes in use; top 3 = {df.koppen.value_counts(normalize=True).head(3).round(3).to_dict()}")
print(f"Land cover top 3 = {df.land.value_counts(normalize=True).head(3).round(3).to_dict()}")
print(f"Latitude: median {df.latitude.median():.1f}, {(df.latitude < 0).mean():.1%} south of the equator, "
      f"{df.latitude.between(40, 60).mean():.1%} between 40 and 60 N")
print(f"Distance to sea: median {df.dist_sea.median():.2f}, skew {df.dist_sea.skew():.2f}; "
      f"left-hand traffic {df.left_hand.mean():.1%}")
""")
md(r"""
* **Climate is dominated by two temperate/continental classes:** `Dfb` (warm-summer continental, 30%) and `Cfb` (oceanic, 16%) together cover 46.5% of all photos, reflecting the European share of the sample. 28 of the 30 Köppen classes occur at least once.
* **Land cover:** cropland (32%), built-up (30%) and tree cover (20%) make up over 80%. Street-view photos are taken from roads, so they over-represent farmland and towns compared with the land surface as a whole.
* **Soil:** one code covers 43.5% of photos and 14 classes occur. OSV-5M gives no legend, so we only use soil in the association analysis (section 4), not as a named feature.
* **Latitude is bimodal:** 54.8% of photos lie between 40° and 60° N (Europe, the northern US, Russia), and 17.9% are south of the equator. Only 5.0% lie within 10° of the equator, so tropical scenes are scarce.
* **Distance to sea is strongly right-skewed** (median 0.39, skew 1.66; 31.6% below 0.1). Most photos are taken near a coast; the units are undocumented, so we use it only descriptively.
* **Driving side:** 20% of photos come from the 10 left-hand-traffic countries, using our corrected labels.
""")

md(r"""
## 2. Where the photos are

### 2.1 The full dataset is very unbalanced, so we sample evenly
""")

code(r"""
fc = full_counts.head(55).copy()
ours = set(df.country.unique())
fc['color'] = np.where(fc.country.isin(ours), BLUE, AXIS)
fig, ax = plt.subplots(figsize=(14, 4.2))
ax.bar(fc.country, fc.n_train, color=fc.color, width=0.75)
ax.set_yscale('log')
ax.axhline(3000, color=INK2, lw=1)
ax.text(len(fc) - 0.5, 3000 * 1.12, '3,000 sampled per country', ha='right', va='bottom', color=INK2, fontsize=9,
        bbox=dict(fc=SURF, ec='none', pad=2))
ax.set_title('Photos per country in the full OSV-5M train set (top 55, log scale)')
ax.set_ylabel('photos'); ax.grid(axis='x', visible=False)
ax.tick_params(axis='x', labelsize=8, rotation=90)
ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f'{v:,.0f}'))
sel_log = pd.read_csv(ROOT / 'meta/selection_log.csv')
skipped = sel_log.loc[~sel_log.qualified, 'country'].tolist()
for c in skipped:
    i = fc.index[fc.country == c][0]
    ax.text(i, fc.n_train[i] * 1.15, 'skipped', rotation=90, ha='center', va='bottom', fontsize=8, color=INK2)
ax.text(0.99, 0.97, 'blue = in our 50   grey = not used ("skipped" = cannot fill 3,000 under the photographer cap)',
        transform=ax.transAxes, ha='right', va='top', fontsize=9, color=INK2)
save(fig, '01_country_counts_full'); plt.show()

top = full_counts.iloc[0]
last = full_counts[full_counts.country.isin(ours)].iloc[-1]
used = full_counts[full_counts.country.isin(ours)].n_train.sum()
print(f'Largest: {NAMES[top.country]} {top.n_train:,}  |  smallest of ours: {NAMES[last.country]} {last.n_train:,}  '
      f'({top.n_train / last.n_train:.0f}x difference)')
print('Skipped by the photographer-cap rule:', {NAMES[c]: f'rank {r}, {p:,} photos left under the cap'
      for c, r, p in sel_log.loc[~sel_log.qualified, ['country', 'rank_by_count', 'capped_pool']].values})
print(f'Our 50 countries hold {used / full_counts.n_train.sum():.1%} of all {full_counts.n_train.sum():,} train photos; '
      f'the US alone is {top.n_train / full_counts.n_train.sum():.1%}.')
""")

code(r"""
fig, ax = plt.subplots(figsize=(14, 6.4))
hb = ax.hexbin(df.longitude, df.latitude, gridsize=(220, 70), bins='log', cmap=SEQ, mincnt=1,
               extent=(-180, 180, -60, 75), linewidths=0)
ax.set_xlim(-180, 180); ax.set_ylim(-58, 75); ax.set_aspect('equal')
ax.set_title('Where our 150,000 photos were taken (each hexagon coloured by photo count)')
ax.set_xlabel('longitude'); ax.set_ylabel('latitude'); ax.grid(False)
cb = fig.colorbar(hb, ax=ax, shrink=0.6, pad=0.01); cb.set_label('photos per hexagon (log)'); cb.outline.set_visible(False)
save(fig, '02_world_density'); plt.show()

cont = (df.groupby('continent').agg(countries=('country', 'nunique'), photos=('id', 'size'))
          .reindex(CONT_ORDER).assign(share=lambda t: (t.photos / t.photos.sum()).round(3)))
display(cont)
""")

md(r"""
* The full dataset is **dominated by the US, which holds a quarter of all photos (24.9%)**. The US has 95 times as many photos as Lithuania, our smallest country. A classifier trained on it as-is would learn to answer "US" most of the time. Sampling 3,000 per country gives a **balanced 50-class problem**, so plain accuracy is meaningful (chance = 2%).
* Our 50 countries hold 89% of all OSV-5M train photos, so we keep most of the dataset's variety.
* The photographer cap skipped three countries: **Pakistan, Moldova and the UAE**. Under the cap they could only fill 1,829, 2,121 and 2,397 photos. We lose our only Gulf country; that is the price of not training on one person's car.
* **Coverage is uneven.** Europe has 30 of our 50 countries (60% of photos), including many small, visually similar neighbours (Czechia/Slovakia, the three Baltic states, Belgium/Netherlands), so we expect most confusion there. Africa has only 3 countries, and there is no mainland East Asia apart from Japan and Taiwan.
* Within each country, photos follow roads and population: dense along US interstates, coastal Australia and Brazil, and the Trans-Siberian corridor in Russia.
""")

# --------------------------------------------------------------------------------------
md(r"""
## 3. Who took the photos, and when

OSV-5M is crowd-sourced from Mapillary. A single photographer often drives one car with one camera, the same windscreen and dashboard, and sometimes a date stamp burned into the image.
If one photographer dominates a country, a model can learn to recognise **the car instead of the country**. We guard against this twice: the sample caps each photographer at 10% of a country, and the split keeps each photographer (within a country) on one side.
""")

code(r"""
# Full OSV-5M train set (4.9M photos) vs our capped sample. "Photographer" = creator_id (or drive if missing).
full = pd.read_parquet(ROOT / 'meta/_train_slim.parquet', columns=['country', 'creator_id', 'sequence', 'id'])
full['owner'] = full.creator_id.fillna('seq_' + full.sequence.fillna(full.id))
df['owner'] = df.creator_id.fillna('seq_' + df.sequence.fillna(df.id))
fstats = pd.read_csv(ROOT / 'meta/full_photographer_stats.csv', index_col='country')
show = ORDER + skipped                       # our 50 + the countries the cap rule skipped
top1_full = fstats.loc[show, 'top1_share']
top1_ours = df.groupby('country').owner.agg(lambda s: s.value_counts(normalize=True).iloc[0])
order_c = top1_full.sort_values().index

fig, axes = plt.subplots(1, 2, figsize=(14, 10), gridspec_kw={'width_ratios': [1.25, 1]})
ax = axes[0]
yy = np.arange(len(order_c))
ax.barh(yy, top1_full[order_c], color=[AXIS if c in skipped else '#9ec5f4' for c in order_c], height=0.7,
        label='full OSV-5M train set')
ours_c = [c for c in order_c if c in top1_ours.index]
ax.scatter(top1_ours[ours_c], [list(order_c).index(c) for c in ours_c], color=BLUE, s=22, zorder=3,
           edgecolor=SURF, linewidth=1, label='our sample (cap: 10% per photographer)')
ax.set_yticks(yy, [NAMES[c] + (' (skipped)' if c in skipped else '') for c in order_c], fontsize=8)
ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1)); ax.grid(axis='y', visible=False)
ax.set_title("Share of a country's photos taken by its single biggest photographer")
ax.legend(loc='lower right', fontsize=9)

ax = axes[1]
for data, col, lab in [(full, MUTED, 'full OSV-5M train set'), (df, BLUE, 'our capped sample')]:
    per = data.groupby('owner').size().sort_values(ascending=False)
    x = np.arange(1, len(per) + 1) / len(per); y = (per.cumsum() / per.sum()).values
    ax.plot(x, y, color=col, lw=2, label=lab)
    k = int(np.ceil(0.01 * len(per)))
    ax.scatter([x[k - 1]], [y[k - 1]], s=40, color=col, zorder=3, edgecolor=SURF, linewidth=2)
    ax.annotate(f'top 1% ({k:,} people): {y[k - 1]:.0%} of photos', (x[k - 1], y[k - 1]), xytext=(12, -4),
                textcoords='offset points', fontsize=9, color=INK2)
ax.plot([0, 1], [0, 1], color=AXIS, lw=1)
ax.set_xlabel('share of photographers (biggest first)'); ax.set_ylabel('share of photos')
ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1)); ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1))
ax.set_title('How concentrated the photos are'); ax.legend(loc='lower right', fontsize=9)
fig.tight_layout(); save(fig, '03_photographers'); plt.show()

per_full = full.groupby('owner').size()
print(f'Full train set: {len(per_full):,} photographers; median {per_full.median():.0f} photos each; biggest {per_full.max():,}')
print(f'Full train set, our 50 countries: median top-photographer share {top1_full[ORDER].median():.0%}; '
      f'max {top1_full[ORDER].max():.0%} ({NAMES[top1_full[ORDER].idxmax()]})')
print(f'Our sample: {df.owner.nunique():,} photographers; top-photographer share median {top1_ours.median():.1%}, '
      f'max {top1_ours.max():.1%}; photos per drive median {df.groupby("sequence").size().median():.0f}')
del full
""")

code(r"""
sp = (df.groupby('split').agg(photos=('id', 'size'), photographer_groups=('group', 'nunique'))
        .reindex(['train', 'val', 'test']).assign(share=lambda t: (t.photos / t.photos.sum()).round(3)))
display(sp)
per_c = pd.crosstab(df.country, df.split, normalize='index')[['train', 'val', 'test']]
print('Per-country test share: min {:.1%} ({}), median {:.1%}, max {:.1%}'.format(
      per_c.test.min(), NAMES[per_c.test.idxmin()], per_c.test.median(), per_c.test.max()))
trn = df[df.split == 'train']
n_tr = trn.groupby('country').owner.nunique()
t1_tr = trn.groupby('country').owner.agg(lambda s: s.value_counts(normalize=True).iloc[0])
print(f'Training photographers per country: min {n_tr.min()} ({NAMES[n_tr.idxmin()]}), median {n_tr.median():.0f}; '
      f'largest single photographer in any country\'s training set: {t1_tr.max():.1%} ({NAMES[t1_tr.idxmax()]})')
print(f'Test photographers per country: min {df[df.split == "test"].groupby("country").owner.nunique().min()}')
""")

md(r"""
* **The full dataset is extremely concentrated.** Of 20,453 photographers, the top 1% (205 people) took 56% of all photos; the median photographer took 8. One person took 337,238 photos. Within our 50 countries, the biggest photographer holds 22% of a typical country's photos and **85% of Morocco's**. Pakistan (about 95%), Moldova and the UAE are even worse, which is why they were skipped.
* **Our capped sample is far more even:** 9,619 photographers, the top 1% took 19% of the photos, and no photographer holds more than 9.5% of any country (median 2.8%).
* **Why this matters:** in our first, uncapped sample, the split had to put Morocco's and Moldova's dominant photographers in train. Those countries ended up with **one training photographer each**, and the fine-tuned models got 1 of 237 Moroccan test photos right. Accuracy also fell as photographer concentration rose (Spearman −0.42 for fine-tuned ResNet-50, p = 0.003). The archived results are in `results/_archive_before_cap/`.
* **Now** every country has exactly 70 / 15 / 15, at least 25 training photographers (median 72) and at least 16 test photographers. No single person is more than 13.5% of any country's training set.
* `split_random` is kept on purpose. Training on both splits and comparing accuracy measures how much a model gains by memorising photographers (the "cheating check").
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 3.8), gridspec_kw={'width_ratios': [1, 1.2]})
ax = axes[0]
yr = df.date.dt.year.value_counts().sort_index()
ax.bar(yr.index.astype(str), yr.values, color=BLUE, width=0.7)
ax.set_title('Photos by capture year'); ax.grid(axis='x', visible=False)
ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f'{v / 1000:.0f}k'))

ax = axes[1]
df['hemisphere'] = np.where(df.latitude >= 0, 'Northern', 'Southern')
mon = pd.crosstab(df.date.dt.month, df.hemisphere, normalize='columns')
for h, col in [('Northern', BLUE), ('Southern', ORANGE)]:
    ax.plot(mon.index, mon[h], color=col, lw=2, marker='o', ms=5, mec=SURF, mew=1.5, label=h)
    ax.text(12.25, mon[h].iloc[-1], h, color=INK2, va='center', fontsize=9)
ax.set_xticks(range(1, 13), ['J', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D'])
ax.set_xlim(0.6, 13.6); ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
ax.set_title('Capture month, by hemisphere (share of that hemisphere\'s photos)'); ax.legend(loc='upper left')
fig.tight_layout(); save(fig, '04_time'); plt.show()
print('Southern-hemisphere photos:', f'{(df.hemisphere == "Southern").mean():.1%}')
# Local season: northern Dec-Feb = winter; southern seasons are shifted by six months.
m = df.date.dt.month
season_n = m.map({12: 'winter', 1: 'winter', 2: 'winter', 3: 'spring', 4: 'spring', 5: 'spring',
                  6: 'summer', 7: 'summer', 8: 'summer', 9: 'autumn', 10: 'autumn', 11: 'autumn'})
flip = {'winter': 'summer', 'summer': 'winter', 'spring': 'autumn', 'autumn': 'spring'}
df['local_season'] = np.where(df.hemisphere == 'Northern', season_n, season_n.map(flip))
display(pd.crosstab(df.hemisphere, df.local_season, normalize='index')[['spring', 'summer', 'autumn', 'winter']]
        .style.format('{:.1%}').set_caption('Share of each hemisphere\'s photos by LOCAL season'))
""")

md(r"""
* Most photos are from **2015–2022**, peaking in 2018–2019. Some places will have changed since (new signs, road markings), but not enough to matter for country-level labels.
* **Season is a hidden variable, and it differs by hemisphere** (season table above, in each place's *local* season). Northern photos lean to **summer** (34% summer vs 16% winter). Southern photos (17.9% of the sample) lean to **spring** (36%, peaking in October), with summer and winter about equal (23% each). Vegetation, sun angle and snow therefore differ partly because of *when* places were photographed, not only *where*. Keep this in mind when reading the clue analysis.
""")

# --------------------------------------------------------------------------------------
md(r"""
## 4. Climate, land cover and driving side vs country

These labels come from global maps, so they describe *the place*, not the photo. They are useful in two ways: as context for which countries look alike, and as possible extra training targets.
""")

code(r"""
def share_heatmap(col, cats, title, name, label_fn=lambda c: c):
    tab = pd.crosstab(df[col], df.country, normalize='columns').reindex(index=cats, columns=ORDER).fillna(0)
    fig, ax = plt.subplots(figsize=(14, 0.42 * len(cats) + 1.6))
    im = ax.imshow(tab.values, cmap=SEQ, vmin=0, vmax=1, aspect='auto')
    ax.set_xticks(range(len(ORDER)), ORDER, fontsize=8); ax.set_yticks(range(len(cats)), [label_fn(c) for c in cats])
    ax.grid(False); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    # continent separators + names
    bounds = np.cumsum([sum(CONTINENT[c] == k for c in ORDER) for k in CONT_ORDER])
    for b in bounds[:-1]: ax.axvline(b - 0.5, color=SURF, lw=3)
    short = {'North America': 'N. America', 'South America': 'S. America'}
    for k, (a, b) in zip(CONT_ORDER, zip(np.r_[0, bounds[:-1]], bounds)):
        ax.text((a + b - 1) / 2, -0.75, short.get(k, k), ha='center', va='bottom', fontsize=8, color=INK2)
    ax.set_title(title, pad=22)
    cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.01, format=mpl.ticker.PercentFormatter(1))
    cb.set_label("share of country's photos"); cb.outline.set_visible(False)
    save(fig, name); plt.show()
    return tab

clim = share_heatmap('koppen_group', ['Tropical', 'Arid', 'Temperate', 'Continental', 'Polar'],
                     'Climate zone (Koppen main group) of each country\'s photos', '05_climate')
land_cats = [LAND[i] for i in [1, 2, 3, 4, 5, 8, 9, 11]]
land = share_heatmap('land', land_cats, 'Land cover around each country\'s photos', '06_land_cover')
""")

code(r"""
# How much does knowing an attribute narrow down the country?
# Theil's U = mutual information(attribute; country) / entropy(country): 0 = no help, 1 = names the country.
# (Cramer's V is misleading here: driving side scores 1.0 simply because country fixes it,
#  even though it only splits our 50 countries into 10 vs 40.)
from sklearn.metrics import mutual_info_score
H_country = -(df.country.value_counts(normalize=True) * np.log(df.country.value_counts(normalize=True))).sum()
attrs = {'climate (30 classes)': 'koppen', 'soil (15)': 'soil', 'land cover (11)': 'land', 'driving side (2)': 'left_hand'}
u = pd.Series({k: mutual_info_score(df[c].astype(str), df.country) / H_country for k, c in attrs.items()}).sort_values()
fig, ax = plt.subplots(figsize=(8, 2.6))
ax.barh(u.index, u.values, color=BLUE, height=0.6)
for i, val in enumerate(u.values): ax.text(val + 0.005, i, f'{val:.0%}', va='center', fontsize=9, color=INK2)
ax.set_xlim(0, max(0.5, u.max() * 1.15)); ax.grid(axis='y', visible=False)
ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1))
ax.set_title("Share of the uncertainty about country removed by knowing each attribute (Theil's U)")
save(fig, '07_theils_u'); plt.show()
print({k: f'{v:.1%}' for k, v in u.items()})
""")

code(r"""
fig, ax = plt.subplots(figsize=(14, 6))
for val, col, lab in [(0, BLUE, 'right-hand traffic (40 countries)'), (1, ORANGE, 'left-hand traffic (10 countries)')]:
    s = df[df.left_hand == val]
    ax.scatter(s.longitude, s.latitude, s=0.4, color=col, alpha=0.5, linewidths=0, rasterized=True, label=lab)
uk = df[df.country == 'GB']
ax.annotate('UK: coded right-hand in OSV-5M\n(wrong; corrected here)', (uk.longitude.median(), uk.latitude.median()),
            xytext=(-60, 62), fontsize=9, color=INK2, arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.8))
ax.set_xlim(-180, 180); ax.set_ylim(-58, 75); ax.set_aspect('equal'); ax.grid(False)
ax.set_xlabel('longitude'); ax.set_ylabel('latitude')
ax.set_title('Driving side (our corrected labels)')
ax.legend(loc='lower left', markerscale=20)
save(fig, '08_drive_side'); plt.show()
""")

md(r"""
* **Climate splits the world into a few large blocks.** Western Europe is temperate, and eastern and northern Europe continental. Tropical photos come from India, Indonesia, Thailand, Brazil and Colombia, and partly from Mexico, Bolivia, Peru and Taiwan. Arid photos dominate in Tunisia (79%) and **Peru** (56%, its coastal desert), and make up a large share of Morocco (39%), Spain, Mexico, Turkey and Australia. Bolivia is the only country with many polar-class photos (30%, the high Andes). Climate separates groups of countries, not individual ones.
* **Land cover is mostly cropland, trees and built-up areas everywhere.** A few countries stand out: Ireland and Colombia (grassland), Finland, Sweden and Norway (tree cover), Chile (shrubland), Thailand, Denmark and Poland (over half cropland), and the US, Morocco, Tunisia and Mexico (45–54% built-up). Now that the UAE is gone, no country is mainly bare soil (Tunisia is highest at 10%).
* **None of these attributes comes close to naming the country** (Theil's U chart). Fine-grained climate helps most, and it removes only 37% of the uncertainty. Soil removes 15%, driving side 13% and land cover just 6%. Driving side scores low because it only splits our 50 countries 10 vs 40. Still, for a left-hand photo that split rules out 80% of the classes, which is why the mirror test is interesting.
* So the model has to read **local details** (signs, poles, road markings, architecture) to tell neighbours apart. The environment labels could serve as auxiliary training targets, but they won't solve the task.
* The UK error matters for the **mirror test**: if we had trusted the OSV-5M flag, UK photos would count as right-hand.
""")

# --------------------------------------------------------------------------------------
md(r"""
## 5. The images themselves

### 5.1 Image shape is a camera fingerprint
""")

code(r"""
asp = pd.crosstab(df.country, df.aspect, normalize='index').reindex(columns=['16:9', '4:3', 'other']).fillna(0)
asp = asp.sort_values('16:9')
fig, ax = plt.subplots(figsize=(14, 4.2))
bottom = np.zeros(len(asp))
for cat, col in [('16:9', BLUE), ('4:3', ORANGE), ('other', AQUA)]:
    ax.bar(asp.index, asp[cat], bottom=bottom, color=col, width=0.78, label=cat, edgecolor=SURF, linewidth=1)
    bottom += asp[cat].values
ax.set_ylim(0, 1); ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1)); ax.grid(axis='x', visible=False)
ax.tick_params(axis='x', labelsize=8, rotation=90)
ax.set_title('Image aspect ratio by country'); ax.legend(ncol=3, loc='upper left', bbox_to_anchor=(0, 1.0))
save(fig, '09_aspect_ratio'); plt.show()

print('Overall:', df.aspect.value_counts(normalize=True).round(3).to_dict())
pg = df.groupby('creator_id').aspect.agg(['nunique', 'size'])
print(f'Photographers with 10+ photos who use only ONE aspect ratio: {(pg[pg["size"] >= 10]["nunique"] == 1).mean():.0%}')
""")

md(r"""
* Photos come in two main shapes: **4:3** (most phones, 60.5%) and **16:9** (most dashcams and action cameras, 38.8%). The remaining 0.7% are square or 6:5 crops and 207 portrait photos.
* The mix still varies about threefold by country, from 23% 16:9 in Denmark to 67% in Cyprus. That has nothing to do with the place; it follows which photographers happened to map each country. 60% of photographers with 10+ photos only ever use one shape. So **aspect ratio partly identifies the camera, and through the camera the country**: a shortcut the model must not get. (Before the cap the range was 16% to 97%, so the cap already weakened this shortcut.)
* **Decision for modelling:** resize the short side and **center-crop to a square** for every model, so the aspect ratio is never visible to it. The cheating check should still look for other camera fingerprints: dashcam date/speed overlays burned into the frame (visible in the Bulgarian and Romanian samples below), dashboard edges, and fisheye distortion.
""")

md(r"""
### 5.2 Brightness and colour by country
""")

code(r"""
stats = df.groupby('country')[['brightness', 'saturation']].quantile([0.25, 0.5, 0.75]).unstack()
order_sat = stats['saturation'][0.5].sort_values().index
fig, axes = plt.subplots(1, 2, figsize=(12, 11), sharey=True)
for ax, m, ttl in [(axes[0], 'saturation', 'Colour saturation (median and middle 50%)'),
                   (axes[1], 'brightness', 'Brightness (median and middle 50%)')]:
    s = stats[m].loc[order_sat]
    y = np.arange(len(s))
    ax.hlines(y, s[0.25], s[0.75], color='#9ec5f4', lw=3)
    ax.scatter(s[0.5], y, color=BLUE, s=28, zorder=3, edgecolor=SURF, linewidth=1.5)
    ax.set_title(ttl, fontsize=11); ax.grid(axis='y', visible=False)
    ax.set_xlabel('mean HSV saturation (0-255)' if m == 'saturation' else 'mean grey level (0-255)')
axes[0].set_yticks(range(len(order_sat)), [NAMES[c] for c in order_sat], fontsize=8.5)
fig.tight_layout(); save(fig, '10_brightness_saturation'); plt.show()
""")

code(r"""
# Average image per country: 200 random training photos each, squashed to the same size.
def load_small(p, size=(128, 72)):
    return np.asarray(Image.open(ROOT / p).convert('RGB').resize(size, Image.BILINEAR), dtype=np.float32)

samp = df[df.split == 'train'].groupby('country', group_keys=False).sample(200, random_state=SEED)
with ThreadPoolExecutor(16) as ex:
    arrs = list(ex.map(load_small, samp.path))
samp = samp.assign(i=range(len(samp)))
means = {c: np.mean([arrs[i] for i in g.i], axis=0) for c, g in samp.groupby('country')}

fig, axes = plt.subplots(5, 10, figsize=(16, 5.6))
for ax, c in zip(axes.flat, ORDER):
    ax.imshow(means[c].astype(np.uint8)); ax.set_title(NAMES[c], fontsize=8, loc='center', fontweight='normal', pad=3)
    ax.axis('off')
fig.suptitle('The "average photo" of each country (mean of 200 training photos)', x=0.01, ha='left', fontweight='bold')
fig.tight_layout(); save(fig, '11_mean_images'); plt.show()
""")

code(r"""
# One random training photo per country.
pick = df[df.split == 'train'].groupby('country').sample(1, random_state=7).set_index('country')
fig, axes = plt.subplots(5, 10, figsize=(16, 6.2))
for ax, c in zip(axes.flat, ORDER):
    ax.imshow(Image.open(ROOT / pick.loc[c, 'path'])); ax.set_title(NAMES[c], fontsize=8, loc='center', fontweight='normal', pad=3)
    ax.axis('off')
fig.suptitle('One random photo per country', x=0.01, ha='left', fontweight='bold')
fig.tight_layout(); save(fig, '12_samples'); plt.show()
""")

md(r"""
* **Brightness partly follows climate.** The brightest countries are sunny and dry: Tunisia (median grey level 133), Cyprus (125), Morocco (123), Bolivia (121) and Peru (119). The darkest are Indonesia (107), the UK (110) and Taiwan (111).
* **Saturation does not follow climate in any simple way.** The least saturated are Peru, Indonesia, India, Tunisia and Belarus; the most saturated Estonia, South Africa, Argentina, Finland and the US. Haze and dust may wash out tropical and arid photos, but camera settings also matter, so colour is a weak and partly camera-driven clue. The differences between country medians are modest (about 50 to 71 on a 0–255 scale) compared with the spread inside each country.
* **The average photos** all share the street-view layout: sky on top, road in the bottom-centre, often a darker dashboard band at the bottom. The colour of the sky and verge differs by region: browner in Bolivia and Peru, sandier in Cyprus and Tunisia, greener in northern Europe.
* **Effect of the cap:** in the uncapped sample, single cameras showed up clearly in these averages (one car's bonnet in the UAE, dashcam text strips in Moldova, Romania, Russia and others). With no photographer above 10%, no such fingerprint is visible in the averages any more.
* The random samples show the difficulty: many photos are just a road with trees, and only small details (signs, poles, bollards, road paint) tell neighbours apart.
""")

md(r"""
### 5.3 Pixel-level distributions: histograms, violin plot, q-q plots
""")

code(r"""
from scipy import stats
fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
for ax, col, ttl, xl in [(axes[0], 'brightness', 'Brightness', 'mean grey level (0-255)'),
                         (axes[1], 'saturation', 'Saturation', 'mean HSV saturation (0-255)'),
                         (axes[2], 'contrast', 'Contrast', 'std of grey level')]:
    ax.hist(df[col], bins=80, color=BLUE, edgecolor=SURF, linewidth=0.4)
    ax.axvline(df[col].median(), color=INK2, lw=1)
    ax.text(df[col].median(), ax.get_ylim()[1] * 0.95, f' median {df[col].median():.0f}', fontsize=8.5, color=INK2, va='top')
    ax.set_title(ttl, fontsize=11); ax.set_xlabel(xl); ax.grid(axis='x', visible=False)
ax = axes[3]
ax.hist(np.log10(df.blur.clip(lower=1)), bins=80, color=BLUE, edgecolor=SURF, linewidth=0.4)
ax.set_title('Sharpness', fontsize=11); ax.set_xlabel('log10 Laplacian variance'); ax.grid(axis='x', visible=False)
fig.suptitle('Histograms of per-photo image statistics (150,000 photos)', x=0.01, ha='left', fontweight='bold')
fig.tight_layout(); save(fig, '13a_histograms'); plt.show()

# Pixel-value histograms per colour channel, from 1,500 random photos.
samp_px = df.sample(1500, random_state=SEED)
def chan_hist(p):
    a = np.asarray(Image.open(ROOT / p).convert('RGB'))
    return np.stack([np.bincount(a[..., c].ravel(), minlength=256) for c in range(3)])
with ThreadPoolExecutor(16) as ex:
    H = np.sum(list(ex.map(chan_hist, samp_px.path)), axis=0).astype(float)
H /= H.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(10, 3.4))
for c, (col, lab) in enumerate([('#e34948', 'red'), ('#008300', 'green'), (BLUE, 'blue')]):
    ax.plot(np.arange(256), H[c], color=col, lw=1.6, label=lab)
ax.set_xlim(0, 255); ax.set_xlabel('pixel value'); ax.set_ylabel('share of pixels')
ax.set_title('Pixel-value histogram per colour channel (1,500 random photos)'); ax.legend(ncol=3)
save(fig, '13b_rgb_histogram'); plt.show()
print('Mean pixel value per channel (R, G, B):', [round(float((H[c] * np.arange(256)).sum()), 1) for c in range(3)],
      '| share of pixels at 255 (clipped highlights):', [f'{H[c, 255]:.2%}' for c in range(3)])
""")

code(r"""
fig, ax = plt.subplots(figsize=(11, 4))
data = [df.loc[df.continent == k, 'brightness'].values for k in CONT_ORDER]
parts = ax.violinplot(data, showmedians=True, widths=0.8)
for b in parts['bodies']:
    b.set_facecolor('#9ec5f4'); b.set_edgecolor(BLUE); b.set_alpha(1)
for k in ['cmedians', 'cmins', 'cmaxes', 'cbars']:
    parts[k].set_color(INK2); parts[k].set_linewidth(1)
ax.set_xticks(range(1, len(CONT_ORDER) + 1), CONT_ORDER)
ax.set_ylabel('mean grey level (0-255)'); ax.grid(axis='x', visible=False)
ax.set_title('Brightness by continent (violin plot; line = median)')
save(fig, '13c_violin_brightness'); plt.show()
display(df.groupby('continent').brightness.describe()[['count', 'mean', '50%', 'std']].reindex(CONT_ORDER).round(1))
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
qq_sample = df.sample(5000, random_state=SEED)
for ax, vals, ttl in [(axes[0], qq_sample.brightness, 'Brightness vs normal'),
                      (axes[1], np.log10(qq_sample.blur.clip(lower=1)), 'log10 sharpness vs normal'),
                      (axes[2], qq_sample.saturation, 'Saturation vs normal')]:
    (osm, osr), (slope, icpt, r) = stats.probplot(vals, dist='norm')
    ax.scatter(osm, osr, s=4, color=BLUE, alpha=0.5, linewidths=0, rasterized=True)
    ax.plot(osm, slope * osm + icpt, color=INK2, lw=1)
    ax.set_title(f'{ttl} (r = {r:.3f})', fontsize=11)
    ax.set_xlabel('theoretical normal quantiles'); ax.set_ylabel('observed quantiles')
fig.suptitle('Q-Q plots (5,000 random photos)', x=0.01, ha='left', fontweight='bold')
fig.tight_layout(); save(fig, '13d_qq'); plt.show()
for col in ['brightness', 'saturation']:
    print(f'{col}: skew {df[col].skew():.2f}, excess kurtosis {df[col].kurt():.2f}')
lb = np.log10(df.blur.clip(lower=1)); print(f'log10 sharpness: skew {lb.skew():.2f}, excess kurtosis {lb.kurt():.2f}; '
                                          f'raw sharpness skew {df.blur.skew():.2f}')
""")

md(r"""
* **Histograms:** brightness and contrast are close to bell-shaped (medians 116 and 62). Saturation is right-skewed (median 60, skew 0.85): most photos have muted colours, with a long tail of vivid ones. Raw sharpness is very skewed (skew 2.41), so we show it on a log scale, where it is close to symmetric.
* **Colour channels:** blue and green average higher than red (mean pixel values R 106.7, G 117.5, B 119.2), as expected for scenes of sky and vegetation. Blue has a second hump around 200–230 (sky), and 1.2–1.8% of pixels per channel are clipped at 255, mostly blown-out sky.
* **Violin plot:** the brightness distributions of the six continents have similar shapes and spreads (std 18.8–22.5). Africa is the brightest (median 124.7 vs 113.5–117.4 elsewhere), matching the sunny, arid North African countries. The long thin tail down to 0 in Europe is the single black frame from Finland.
* **Q-Q plots against a normal distribution:**
  * **Brightness** is nearly normal in the middle (r = 0.996) but has heavier tails (excess kurtosis 0.87). The upper tail is overexposed photos. The lower tail **stops abruptly near 50**, which suggests OSV-5M already removed darker images: only 2 of our photos are below 40.
  * **log sharpness** is also nearly normal (r = 0.996), with a longer lower tail (blurry photos) and a shorter upper tail.
  * **Saturation** departs most (r = 0.980). It is bounded at 0 and has a long upper tail, the right skew seen in the histogram.
* **Why this matters for modelling:** apart from the handful of broken frames covered in 5.4, the pixel statistics show no group of outliers that needs removing, and per-channel normalisation (ImageNet / CLIP means and standard deviations) suits these near-symmetric distributions. Colour-jitter augmentation keeps the model from relying on the small colour differences between cameras.
""")

md(r"""
### 5.4 Bad photos
""")

code(r"""
q_rows = [
    ('Least sharp (blur, or plain sky)', df.nsmallest(6, 'blur')),
    ('Brightest (glare / overexposed)', df.nlargest(6, 'brightness')),
    ('Lowest contrast (night, uniform)', df.nsmallest(6, 'contrast')),
    ('Least colourful (near greyscale)', df.nsmallest(6, 'saturation')),
]
fig, axes = plt.subplots(4, 6, figsize=(16, 8.2))
for r, (ttl, rows) in enumerate(q_rows):
    for c_, (_, row) in enumerate(rows.iterrows()):
        ax = axes[r, c_]
        ax.imshow(Image.open(ROOT / row.path)); ax.axis('off')
        ax.set_title(NAMES[row.country], fontsize=8, loc='center', fontweight='normal', pad=2)
    axes[r, 0].text(-0.04, 0.5, ttl, transform=axes[r, 0].transAxes, rotation=90, ha='right', va='center',
                    fontsize=9, color=INK2)
fig.suptitle('Lowest-quality photos by four simple measures', x=0.01, ha='left', fontweight='bold')
fig.tight_layout(); save(fig, '13_bad_photos'); plt.show()

night = (df.brightness < 70) & (df.contrast < 25)
print(f'Night photos (brightness < 70 and contrast < 25): {night.sum()}  -> by country {df[night].country.value_counts().head(3).to_dict()}')
print(f'Portrait photos (taller than wide): {(df.width < df.height).sum()}')
print(f'Flagged blurry (bottom 2%): {df.flag_blurry.sum():,}; near-greyscale (saturation < 5): {(df.saturation < 5).sum()}')
blur_by_c = df.groupby('country').flag_blurry.mean().sort_values(ascending=False)
print('Countries with the most blurry-flagged photos:', {NAMES[k]: f'{v:.1%}' for k, v in blur_by_c.head(4).items()})
""")

md(r"""
* **Bad photos are rare.** Each kind below is well under 1% of the sample:
  * **Broken or near-black frames:** one completely black photo (Finland, mean grey level 0.6) and one very dark one (Czechia, 35).
  * **Night photos (20):** for example the Indian dashcam frames in the lowest-contrast row, with overlay text at the bottom. Their purple cast keeps the mean brightness around 50/255, which is why a plain "too dark" threshold misses them.
  * **Overexposed photos** (sun straight ahead, wet lens) and lens flare.
  * **Not street views:** 207 portrait photos, including 10 **road-surface scans** (a camera pointed straight down at the asphalt: 5 US, 4 Canada, 1 Czechia), plus a drone shot of fields (India) and close-ups of the road surface (Portugal, Taiwan).
* **The "least sharp" measure also catches smooth scenes.** Low Laplacian variance flags real blur (motion, a smeared lens) but also photos that are mostly sky or uniform. The `flag_blurry` set is a mix, not pure blur.
* **Blur-flagged photos cluster in a few countries:** Tunisia 5.4%, Cyprus 4.0%, Serbia and Turkey 3.6%, against 2% overall.
* **Decision:** we **keep** all of these in train and test. Real fact-checking photos are often poor quality, and these are too few to bias anything. Center-cropping makes the portrait photos square like the rest. We report accuracy on the blur-flagged subset separately.
* **Duplicates:** we do not rely on the 64-bit image hash. When we inspected identical hashes by eye in the first sample, they were mostly different scenes with the same layout (sky above, dark road below). Near-duplicates from one drive cannot cross the split anyway, because the split is grouped by photographer.
""")

# --------------------------------------------------------------------------------------
md(r"""
## 6. Real vs AI-generated photos (the Problem 2 data)

The Problem 2 set has 10,000 real photos (200 per country) and three kinds of fakes, all put through the same JPEG pipeline and cropped to 256×256 (see `notebooks/03_Problem2_FakeDetection`):
**easy** (5,000 SDXL-Turbo text-to-image), **hard** (5,000 SDXL-Turbo image-to-image from the real photos' originals) and **held-out** (1,000 Kandinsky 2.2, test only).
""")

code(r"""
import cv2
P2 = ROOT.parent / 'p2'
p2 = pd.read_csv(P2 / 'meta/dataset.csv', dtype={'source_id': str})
def p2stats(p):
    g = cv2.imread(str(P2 / p), cv2.IMREAD_GRAYSCALE); c = cv2.imread(str(P2 / p))
    return g.mean(), g.std(), np.log10(max(cv2.Laplacian(g, cv2.CV_64F).var(), 1)), cv2.cvtColor(c, cv2.COLOR_BGR2HSV)[..., 1].mean()
with ThreadPoolExecutor(12) as ex:
    p2[['brightness', 'contrast', 'log_sharpness', 'saturation']] = np.array(list(ex.map(p2stats, p2.path)))
KINDS = ['real', 'easy', 'hard', 'heldout']
KLAB = {'real': 'real', 'easy': 'easy fake\n(SDXL text)', 'hard': 'hard fake\n(SDXL img2img)', 'heldout': 'held-out fake\n(Kandinsky)'}

fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
for ax, col, ttl in zip(axes, ['brightness', 'contrast', 'log_sharpness', 'saturation'],
                        ['Brightness', 'Contrast', 'log10 sharpness', 'Saturation']):
    parts = ax.violinplot([p2.loc[p2.kind == k, col] for k in KINDS], showmedians=True, widths=0.8)
    for b in parts['bodies']: b.set_facecolor('#9ec5f4'); b.set_edgecolor(BLUE); b.set_alpha(1)
    for k in ['cmedians', 'cmins', 'cmaxes', 'cbars']: parts[k].set_color(INK2); parts[k].set_linewidth(1)
    ax.set_xticks(range(1, 5), [KLAB[k] for k in KINDS], fontsize=8); ax.set_title(ttl, fontsize=11); ax.grid(axis='x', visible=False)
fig.suptitle('Image statistics: real vs fake (violin plots; line = median)', x=0.01, ha='left', fontweight='bold')
fig.tight_layout(); save(fig, '14_real_vs_fake_stats'); plt.show()
display(p2.groupby('kind')[['brightness', 'contrast', 'log_sharpness', 'saturation', 'file_bytes']].median().reindex(KINDS).round(2))
""")

code(r"""
def small(p, size=(128, 128)):
    return np.asarray(Image.open(P2 / p).convert('RGB').resize(size, Image.BILINEAR), dtype=np.float32)
fig, axes = plt.subplots(2, 4, figsize=(14, 7.4))
rngs = np.random.default_rng(SEED)
for j, k in enumerate(KINDS):
    sub = p2[p2.kind == k]
    with ThreadPoolExecutor(12) as ex:
        m = np.mean(list(ex.map(small, sub.sample(min(500, len(sub)), random_state=SEED).path)), axis=0)
    axes[0, j].imshow(m.astype(np.uint8)); axes[0, j].set_title(f'average of 500: {KLAB[k].replace(chr(10), " ")}', fontsize=9, loc='center', fontweight='normal')
    ex1 = sub[sub.country == 'JP'].sample(1, random_state=4).path.iloc[0]
    axes[1, j].imshow(Image.open(P2 / ex1)); axes[1, j].set_title(f'example (Japan): {KLAB[k].replace(chr(10), " ")}', fontsize=9, loc='center', fontweight='normal')
for a in axes.flat: a.axis('off')
fig.suptitle('Average image and one example per kind', x=0.01, ha='left', fontweight='bold')
fig.tight_layout(); save(fig, '15_real_vs_fake_means'); plt.show()
""")

md(r"""
* **Text-to-image fakes are less varied than real photos.** Easy (SDXL) and held-out (Kandinsky) fakes have about half the spread in contrast (standard deviation 7.3 and 8.2 vs 14.0 for real photos) and a narrower brightness range (1st–99th percentile 83–154 for SDXL vs 70–173 for real). Generators produce well-exposed "average" scenes, while real dashcams capture glare, shadows and overcast flatness. **Hard fakes** keep the real scene, so their spread is almost the same as real photos (contrast standard deviation 13.1).
* **Typical differences** (medians): easy fakes are darker (112.8 vs 121.3), lower in contrast (51.3 vs 61.2) and sharper (log sharpness 3.01 vs 2.85). Hard fakes are smoother (2.61), which we traced to SDXL's image encoder/decoder plus the one diffusion step. Kandinsky fakes are more saturated (63.7 vs 57.9).
* **Average images:** the real average is the familiar street-view layout without a sharp focal point, because dashcams point in many directions. Both text-to-image generators produce a **centred, symmetric road with a vanishing point in the middle**, the "textbook" street composition. The SDXL average even shows faint vertical bands from repeated building facades on both sides. The hard-fake average is nearly identical to the real one, as expected.
* **Why this matters:** these differences explain why text-to-image fakes are caught almost perfectly (Problem 2 notebook), and why the hard fakes, which share the real photos' composition and variety, are the real test of a detector.
""")

# --------------------------------------------------------------------------------------
md(r"""
## 7. What this means for the models

| Finding | Decision |
|---|---|
| Full dataset is dominated by the US (a quarter of all photos) | Balanced sample, 3,000 per country; chance accuracy = 2% |
| In the full dataset the top 1% of photographers took 56% of photos (85% of Morocco is one person) | Sample with a cap of 10% per photographer per country (skips Pakistan, Moldova, UAE); split grouped by photographer within country; keep `split_random` for the cheating check |
| Aspect ratio (16:9 vs 4:3) follows the camera: 23% 16:9 in Denmark vs 67% in Cyprus | Center-crop every image to a square before any model sees it |
| Dashcam overlays and dashboard edges are camera fingerprints (clearly visible before the cap) | Cheating check: mask the bottom strip and compare accuracy; also test only on photographers unseen in training (the grouped split already does this) |
| OSV-5M marks the UK as right-hand traffic | Use our corrected `LEFT_HAND` list for the mirror test |
| Climate, soil, land cover and driving side narrow countries down only partly (at most 37% of the uncertainty) | Expect confusion between neighbours (Czechia/Slovakia, Baltics, Benelux); possible auxiliary targets |
| Brightness partly follows climate; saturation is weak and partly camera-driven | The clue analysis must separate "colour/vegetation" from "objects" (signs, poles); colour-jitter augmentation in training |
| Northern photos lean to summer, southern photos to spring | Interpret vegetation clues with care |
| Black, night, overexposed, blurry and non-street-view photos are each well under 1% | Keep them; report accuracy on the blur-flagged subset separately |
""")

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                  'language_info': {'name': 'python'}}
out = Path(__file__).resolve().parents[1] / 'notebooks' / '01_EDA.ipynb'
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print('wrote', out)
