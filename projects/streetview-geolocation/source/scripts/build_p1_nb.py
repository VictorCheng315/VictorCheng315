"""Builds notebooks/02_Problem1_Country.ipynb (Final Project, Problem 1: which country?).

The notebook only READS results produced by the scripts (no training inside):
  scripts/p1_10_extract_features.py   frozen CLIP / ResNet-50 features
  scripts/p1_20_frozen_models.py      zero-shot, kNN, linear probes (+ --split split_random)
  scripts/p1_30_finetune.py           full fine-tuning (resnet50, clip_b16)

Commentary cells are filled from COMMENTARY below, written only after looking at the outputs.
"""
from pathlib import Path

import nbformat as nbf

C = {}  # commentary, keyed by section; written after reviewing outputs
COMMENTARY_FILE = Path(__file__).with_name("p1_commentary.py")
if COMMENTARY_FILE.exists():
    exec(COMMENTARY_FILE.read_text(encoding="utf-8"), {"C": C})

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))
note = lambda key: md(C.get(key, f"*(commentary `{key}` to be written after reviewing the output)*"))

md(r"""
# Where Was This Photo Taken, and Is It Even Real?
## Part 3a: Problem 1, which country is this street photo from?

**Task:** 50-way classification. Input: one street-view photo. Output: one of 50 countries (3,000 photos each, balanced, so chance = 2%).

**Two competing models, compared step by step:**

| Stage | CLIP ViT-B/16 (OpenAI) | ResNet-50 (ImageNet) |
|---|---|---|
| 1. No training | **zero-shot**: compare the photo with the text "a street view photo taken in {country}" (8 phrasings averaged) | **k-nearest neighbours** on frozen features (ResNet has no text side) |
| 2. Train only the last layer | linear probe (logistic regression) on frozen features | linear probe on frozen features |
| 3. Fine-tune the whole model | head initialised from the zero-shot text embeddings, layer-wise learning-rate decay | new head, lower learning rate for the backbone |

For completeness we also run kNN on CLIP features, so stage 1 has a like-for-like comparison.

**Fair-testing rules (from the EDA):**
* **Grouped split:** all photos of one photographer in one country are on the same side of train / val / test (70.4 / 14.9 / 14.7). The model is always tested on photographers it never saw.
* Every image is **center-cropped to a square**, so the 16:9 vs 4:3 shape (a camera fingerprint) is hidden.
* **No horizontal flips** in training: flipping swaps the driving side and mirrors sign text.
* Every choice (k, weight decay, best epoch) is made on **val**. **Test** is scored once at the end.

**Metrics:** accuracy, top-5 accuracy, macro-F1, macro one-vs-rest ROC-AUC, confusion matrix, and distance error in km. A country is not a point, so the km error runs from the true GPS to the centre of the *predicted* country (the spherical mean of that country's training photos). A perfect classifier still has a median error of about 180 km.
""")

md(r"""
### The algorithms, and their pros and cons for this data

**The two backbones**

| | CLIP ViT-B/16 (Radford et al., 2021) | ResNet-50 (He et al., 2016) |
|---|---|---|
| Architecture | Vision Transformer: the 224×224 image is cut into 196 patches of 16×16 px, and self-attention relates every patch to every other | 50-layer convolutional network with residual (skip) connections; each layer looks at a small neighbourhood, and later layers see larger areas |
| Pre-training | Contrastive: 400 million web image–caption pairs, learning to match each image with its own caption | Supervised: ImageNet-1k, 1.28 million photos in 1,000 object classes |
| Size (image side) | 86.2 M parameters | 25.6 M parameters |
| Measured speed on our GPU | training 218 photos/s (52 min for 6 epochs); feature extraction ~640 photos/s | training ~600 photos/s (26 min for 8 epochs); feature extraction ~1,140 photos/s |

**CLIP: pros for our data**
* Web captions can name places ("a street in Lisbon"), so CLIP's features already encode geography. With no training at all it gets 39.7%.
* Self-attention can combine clues from distant parts of the frame (a sign on the left, vegetation on the right, road markings below).
* It has a text side. That enables zero-shot classification, and lets us start the fine-tuning head from the prompt embeddings instead of from random.

**CLIP: cons**
* 3.4× more parameters and 2.75× slower to train than ResNet-50, so it is costlier to deploy.
* At 224 px, small details such as sign text become hard to read.
* It is pre-trained on uncurated web data, so its idea of a country can include stereotypes (we test this on generated images in Problem 2).
* It needs careful fine-tuning (low learning rate, layer-wise decay) to avoid forgetting what it already knows. Fine-tuned, it becomes very decisive between near-identical neighbours, which lowers their AUC.

**ResNet-50: pros**
* Small and fast, and easy to quantise and serve.
* Convolutions are good at local textures such as road surfaces, kerbs and vegetation.

**ResNet-50: cons**
* ImageNet classes are objects, not places, so frozen ResNet features are weak for this task (13–19%). It only becomes competitive after full fine-tuning (+22.7 points).
* Without a text side, zero-shot classification is impossible.

**The four ways of using a backbone**

| Method | How it works | Pros | Cons on this data |
|---|---|---|---|
| Zero-shot (CLIP only) | Cosine similarity between the photo and the text "a street view photo taken in {country}", averaged over 8 phrasings | No training, no labels needed | Limited by prompt wording and by CLIP's own notion of each country; cannot learn dataset specifics |
| k-nearest neighbours | Find the k most similar training photos (cosine similarity) and let them vote, weighted by similarity | No training; interpretable (we can show the neighbours); new classes need only new photos | Memorises photographers: +17 to +18 points on a random split. Must store and search all 105k training photos per query |
| Linear probe | Multinomial logistic regression on frozen features | Trains in seconds; convex, so stable and reproducible | Capped by the quality of the frozen features |
| Full fine-tuning | Update every weight with a low learning rate | Best accuracy (57.1%); adapts features to street views | Much more compute (26–52 min of GPU time vs seconds for a linear probe); starts memorising training photographers (≈90% train vs 58% val accuracy); needs careful tuning |
""")

code(r"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix, roc_curve, auc
from IPython.display import display

sys.path.insert(0, '../scripts')
from p1_common import (COUNTRIES, RESULTS, load_meta, country_centroids, haversine_km, evaluate, LEFT_HAND)

FIG = Path('../figures/problem1'); FIG.mkdir(parents=True, exist_ok=True)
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
    'xtick.labelcolor': INK2, 'ytick.labelcolor': INK2, 'legend.frameon': False})
save = lambda fig, name: fig.savefig(FIG / f'{name}.png', dpi=150, bbox_inches='tight')

NAMES = {'AE': 'UAE', 'AR': 'Argentina', 'AT': 'Austria', 'AU': 'Australia', 'BE': 'Belgium', 'BO': 'Bolivia',
         'BR': 'Brazil', 'BY': 'Belarus', 'CA': 'Canada', 'CH': 'Switzerland', 'CL': 'Chile', 'CO': 'Colombia',
         'CY': 'Cyprus', 'CZ': 'Czechia', 'DE': 'Germany', 'DK': 'Denmark', 'EE': 'Estonia', 'ES': 'Spain',
         'FI': 'Finland', 'FR': 'France', 'GB': 'UK', 'GR': 'Greece', 'HR': 'Croatia', 'HU': 'Hungary',
         'ID': 'Indonesia', 'IE': 'Ireland', 'IN': 'India', 'IT': 'Italy', 'JP': 'Japan', 'LV': 'Latvia',
         'MA': 'Morocco', 'MD': 'Moldova', 'MX': 'Mexico', 'NL': 'Netherlands', 'NO': 'Norway', 'NZ': 'New Zealand',
         'PE': 'Peru', 'PL': 'Poland', 'PT': 'Portugal', 'RO': 'Romania', 'RS': 'Serbia', 'RU': 'Russia',
         'SE': 'Sweden', 'SK': 'Slovakia', 'TH': 'Thailand', 'TN': 'Tunisia', 'TR': 'Turkey', 'TW': 'Taiwan',
         'US': 'USA', 'ZA': 'South Africa', 'BG': 'Bulgaria', 'LT': 'Lithuania'}
CONTINENT = {**{c: 'Europe' for c in 'AT BE BG BY CH CY CZ DE DK EE ES FI FR GB GR HR HU IE IT LT LV MD NL NO PL PT RO RS RU SE SK'.split()},
             **{c: 'Asia' for c in 'AE ID IN JP TH TR TW'.split()}, **{c: 'Africa' for c in 'MA TN ZA'.split()},
             **{c: 'N. America' for c in 'CA MX US'.split()}, **{c: 'S. America' for c in 'AR BO BR CL CO PE'.split()},
             **{c: 'Oceania' for c in 'AU NZ'.split()}}
CONT_ORDER = ['Europe', 'Asia', 'Africa', 'N. America', 'S. America', 'Oceania']
ORDER = sorted(COUNTRIES, key=lambda c: (CONT_ORDER.index(CONTINENT[c]), NAMES[c]))

df = load_meta().set_index('id')
CENT = country_centroids(df.reset_index(), 'split')

MODELS = {  # name -> (backbone, stage label)
    'clip_zeroshot': ('CLIP', '1. no training'), 'clip_knn': ('CLIP', '1. no training (kNN)'),
    'resnet50_knn': ('ResNet-50', '1. no training'),
    'clip_linear': ('CLIP', '2. last layer'), 'resnet50_linear': ('ResNet-50', '2. last layer'),
    'clip_b16_finetune': ('CLIP', '3. fine-tune'), 'resnet50_finetune': ('ResNet-50', '3. fine-tune')}

def load_preds(name, split='test'):
    z = np.load(RESULTS / 'preds' / f'{name}__{split}.npz')
    d = pd.DataFrame({'id': z['ids'], 'y': z['y']})
    assert (df.loc[d.id, 'label'].values == d.y.values).all(), 'id/label mismatch'
    return z['probs'], d

available = [m for m in MODELS if (RESULTS / 'preds' / f'{m}__test.npz').exists()]
print('models with results:', available)
""")

md("## 1. Results on the test set")

code(r"""
rng = np.random.default_rng(0)
def group_ci(ok, groups, n=1000):
    # 95% CI for accuracy, resampling whole photographer groups (the independent unit).
    g = pd.DataFrame({'ok': ok, 'g': groups}).groupby('g').ok.agg(['sum', 'size']).values
    bs = [(lambda i: g[i, 0].sum() / g[i, 1].sum())(rng.integers(0, len(g), len(g))) for _ in range(n)]
    return np.percentile(bs, [2.5, 97.5])

rows = []
for m in available:
    pt, dt = load_preds(m, 'test'); pv, dv = load_preds(m, 'val')
    lat, lon = df.loc[dt.id, 'latitude'].values, df.loc[dt.id, 'longitude'].values
    r = evaluate(pt, dt.y.values, lat, lon, CENT)
    lo, hi = group_ci(pt.argmax(1) == dt.y.values, df.loc[dt.id, 'group'].values)
    rows.append({'model': m, 'backbone': MODELS[m][0], 'stage': MODELS[m][1],
                 'val acc': (pv.argmax(1) == dv.y.values).mean(), 'test acc': r['accuracy'],
                 'test acc 95% CI': f'{lo:.3f}-{hi:.3f}', 'top-5': r['top5_accuracy'], 'macro-F1': r['macro_f1'],
                 'macro AUC': r['macro_auc_ovr'], 'median km': r['median_km'], '<=500 km': r['within_500km'],
                 '<=2500 km': r['within_2500km']})
res = pd.DataFrame(rows).set_index('model')
# Oracle row: always the right country -> the floor for the km metric.
_, d0 = load_preds(available[0], 'test')
oracle_km = haversine_km(CENT[d0.y, 0], CENT[d0.y, 1], df.loc[d0.id, 'latitude'].values, df.loc[d0.id, 'longitude'].values)
print(f'Oracle (always correct country): median {np.median(oracle_km):.0f} km, within 500 km {np.mean(oracle_km <= 500):.1%}')
fmt = {c: '{:.3f}' for c in ['val acc', 'test acc', 'top-5', 'macro-F1', 'macro AUC', '<=500 km', '<=2500 km']}
fmt['median km'] = '{:,.0f}'
display(res.style.format(fmt))
""")
note("results")

code(r"""
stages = ['1. no training', '2. last layer', '3. fine-tune']
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for ax, metric, ttl, f in [(axes[0], 'test acc', 'Test accuracy by stage', mpl.ticker.PercentFormatter(1)),
                           (axes[1], 'median km', 'Median distance error (km, lower is better)', None)]:
    x = np.arange(len(stages)); w = 0.36
    for k, (bb, col) in enumerate([('CLIP', BLUE), ('ResNet-50', ORANGE)]):
        vals = [res.loc[(res.backbone == bb) & (res.stage == s), metric].squeeze() if ((res.backbone == bb) & (res.stage == s)).any() else np.nan for s in stages]
        bars = ax.bar(x + (k - 0.5) * w, vals, w * 0.92, color=col, label=bb)
        for xi, v in zip(x + (k - 0.5) * w, vals):
            if not np.isnan(v):
                ax.text(xi, v, f'{v:.0%}' if f else f'{v:,.0f}', ha='center', va='bottom', fontsize=9, color=INK2)
    ax.set_xticks(x, stages); ax.set_title(ttl); ax.grid(axis='x', visible=False)
    ax.set_xlim(-0.75, len(stages) - 0.25)
    if f:
        ax.yaxis.set_major_formatter(f); ax.axhline(0.02, color=MUTED, lw=1)
        ax.text(-0.72, 0.028, 'chance 2%', fontsize=8, color=INK2, ha='left', va='bottom', bbox=dict(fc=SURF, ec='none', pad=1))
    else:
        fl = np.median(oracle_km); ax.axhline(fl, color=MUTED, lw=1)
        ax.text(-0.72, fl + 25, f'perfect-country floor ({fl:.0f} km)', fontsize=8, color=INK2, ha='left', va='bottom',
                bbox=dict(fc=SURF, ec='none', pad=1))
axes[0].legend(loc='upper left')
fig.tight_layout(); save(fig, '01_stages'); plt.show()
""")
note("stages")

md("## 2. How the models were tuned (validation set only)")

code(r"""
tune = pd.read_csv(RESULTS / 'tuning_frozen.csv')
zs = tune[tune.model == 'clip_zeroshot'].assign(template=lambda t: t.param.str.replace('template: ', ''))
print('Zero-shot accuracy (val) for each single prompt, vs the 8-prompt ensemble:')
display(zs[['template', 'val_accuracy']].sort_values('val_accuracy', ascending=False).style.format({'val_accuracy': '{:.3f}'}).hide(axis='index'))
print(f"ensemble: {res.loc['clip_zeroshot', 'val acc']:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
for ax, pref, key, ttl in [(axes[0], 'knn', 'k=', 'kNN: number of neighbours k'),
                           (axes[1], 'linear', 'weight_decay=', 'Linear probe: weight decay')]:
    for name, col, lab in [(f'clip_{pref}', BLUE, 'CLIP'), (f'resnet50_{pref}', ORANGE, 'ResNet-50')]:
        t = tune[tune.model == name].copy(); t['v'] = t.param.str.replace(key, '').astype(float); t = t.sort_values('v')
        ax.plot(t.v, t.val_accuracy, marker='o', ms=5, color=col, lw=2, mec=SURF, mew=1.5, label=lab)
        b = t.loc[t.val_accuracy.idxmax()]
        ax.scatter([b.v], [b.val_accuracy], s=90, facecolor='none', edgecolor=col, lw=1.5, zorder=3)
    ax.set_xscale('log'); ax.set_title(ttl); ax.set_ylabel('val accuracy')
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1)); ax.legend()
fig.tight_layout(); save(fig, '02_tuning'); plt.show()
""")
note("tuning")

code(r"""
hist = {m: pd.read_csv(RESULTS / f'history_{m}.csv') for m in ['resnet50_finetune', 'clip_b16_finetune']
        if (RESULTS / f'history_{m}.csv').exists()}
if hist:
    fig, axes = plt.subplots(1, len(hist), figsize=(6.5 * len(hist), 3.6), squeeze=False)
    for ax, (m, h) in zip(axes[0], hist.items()):
        ax.plot(h.epoch, h.train_acc, color=MUTED, lw=2, marker='o', ms=5, mec=SURF, mew=1.5, label='train (with augmentation)')
        ax.plot(h.epoch, h.val_acc, color=BLUE, lw=2, marker='o', ms=5, mec=SURF, mew=1.5, label='val (unseen photographers)')
        b = h.loc[h.val_acc.idxmax()]
        ax.annotate(f'best val {b.val_acc:.1%} (epoch {int(b.epoch)})', (b.epoch, b.val_acc), xytext=(0, -22),
                    textcoords='offset points', ha='center', fontsize=9, color=INK2)
        ax.set_title(f"{'CLIP ViT-B/16' if 'clip' in m else 'ResNet-50'}: fine-tuning curves")
        ax.set_xlabel('epoch'); ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1)); ax.legend(loc='upper left')
        ax.set_ylim(0, 1)
    fig.tight_layout(); save(fig, '03_finetune_curves'); plt.show()
    for m, h in hist.items():
        display(h.round(3).set_index('epoch').rename_axis(m))
""")
note("curves")

md("## 3. Where the best model succeeds and fails")

code(r"""
BEST = res['val acc'].idxmax()          # chosen on VAL, not test
print('best model by validation accuracy:', BEST)
pb, db = load_preds(BEST, 'test')
pred = pb.argmax(1); y = db.y.values
per = pd.Series((pred == y), index=db.index).groupby(y).mean(); per.index = [COUNTRIES[i] for i in per.index]
per = per.sort_values()
fig, ax = plt.subplots(figsize=(14, 4))
cols = [ORANGE if c in LEFT_HAND else BLUE for c in per.index]
ax.bar([NAMES[c] for c in per.index], per.values, color=cols, width=0.75)
ax.axhline((pred == y).mean(), color=INK2, lw=1)
ax.text(0, (pred == y).mean() + 0.015, f'overall {(pred == y).mean():.1%}', fontsize=9, color=INK2)
ax.set_ylim(0, 1); ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1)); ax.grid(axis='x', visible=False)
ax.tick_params(axis='x', rotation=90, labelsize=8.5)
ax.set_title(f'Test accuracy per country ({BEST}); orange = left-hand traffic')
save(fig, '04_per_country'); plt.show()
""")

code(r"""
cm = confusion_matrix(y, pred, labels=range(50), normalize='true')
o = [COUNTRIES.index(c) for c in ORDER]
cmo = cm[np.ix_(o, o)]
fig, ax = plt.subplots(figsize=(11, 10))
im = ax.imshow(cmo, cmap=SEQ, vmin=0, vmax=1)
ax.set_xticks(range(50), ORDER, fontsize=7, rotation=90); ax.set_yticks(range(50), [NAMES[c] for c in ORDER], fontsize=7)
ax.set_xlabel('predicted country'); ax.set_ylabel('true country'); ax.grid(False); ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
b = np.cumsum([sum(CONTINENT[c] == k for c in ORDER) for k in CONT_ORDER])[:-1]
for v in b: ax.axvline(v - 0.5, color=SURF, lw=2); ax.axhline(v - 0.5, color=SURF, lw=2)
ax.set_title(f'Confusion matrix ({BEST}, rows sum to 100%), countries grouped by continent')
cb = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.01, format=mpl.ticker.PercentFormatter(1)); cb.outline.set_visible(False)
save(fig, '05_confusion'); plt.show()

pairs = [(COUNTRIES[i], COUNTRIES[j], cm[i, j]) for i in range(50) for j in range(50) if i != j]
top = pd.DataFrame(sorted(pairs, key=lambda t: -t[2])[:12], columns=['true', 'predicted as', 'share of true'])
top['true'] = top['true'].map(NAMES); top['predicted as'] = top['predicted as'].map(NAMES)
display(top.style.format({'share of true': '{:.1%}'}).hide(axis='index'))
same_cont = np.mean([CONTINENT[COUNTRIES[t]] == CONTINENT[COUNTRIES[p]] for t, p in zip(y, pred) if t != p])
print(f'Of all mistakes, {same_cont:.0%} stay on the right continent.')
""")
note("errors")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
ax = axes[0]
yb = np.eye(50)[y]
for c, col in [(None, INK), ('JP', BLUE), ('BR', ORANGE), ('SK', AQUA)]:
    if c is None:   # macro-average ROC: mean TPR over classes on a common FPR grid
        grid = np.linspace(0, 1, 501)
        tprs = [np.interp(grid, *roc_curve(yb[:, k], pb[:, k])[:2]) for k in range(50)]
        ax.plot(grid, np.mean(tprs, 0), color=col, lw=2, label=f'macro average (AUC {res.loc[BEST, "macro AUC"]:.3f})')
    else:
        k = COUNTRIES.index(c); fpr, tpr, _ = roc_curve(yb[:, k], pb[:, k])
        ax.plot(fpr, tpr, color=col, lw=1.6, label=f'{NAMES[c]} (AUC {auc(fpr, tpr):.3f}, acc {per[c]:.0%})')
ax.plot([0, 1], [0, 1], color=AXIS, lw=1)
ax.set_xlabel('false positive rate'); ax.set_ylabel('true positive rate'); ax.set_title(f'ROC curves, one-vs-rest ({BEST})')
ax.legend(loc='lower right', fontsize=8.5)

ax = axes[1]
xs = np.logspace(1, 4.3, 300)
for m, col, lab in [(BEST, BLUE, BEST), ('clip_zeroshot', MUTED, 'clip_zeroshot'),
                    ('resnet50_finetune' if 'resnet50_finetune' in available else 'resnet50_linear', ORANGE, None)]:
    p_, d_ = load_preds(m, 'test')
    dk = haversine_km(CENT[p_.argmax(1), 0], CENT[p_.argmax(1), 1], df.loc[d_.id, 'latitude'].values, df.loc[d_.id, 'longitude'].values)
    ax.plot(xs, [(dk <= x).mean() for x in xs], color=col, lw=2, label=lab or m)
ax.plot(xs, [(oracle_km <= x).mean() for x in xs], color=INK, lw=1, label='perfect country (floor)')
ax.set_xscale('log'); ax.set_xlabel('distance error (km, log scale)'); ax.set_ylabel('share of test photos')
ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1)); ax.set_title('Distance error: share of photos within x km')
ax.legend(loc='upper left', fontsize=8.5)
fig.tight_layout(); save(fig, '06_roc_distance'); plt.show()
""")
note("roc_distance")

md("""
## 4. Fair testing: what a random split would have shown

All results above use the **grouped split**, where test photographers are unseen.
Here the frozen models are re-trained on a **random split** (same 70/15/15 sizes, photographers shared across train and test).
CLIP zero-shot never sees training photos, so it serves as the **control**: it cannot memorise photographers.
""")

code(r"""
mr = json.loads((RESULTS / 'metrics_frozen__randomsplit.json').read_text())
fair = pd.DataFrame({m: {'grouped split (fair)': res.loc[m, 'test acc'], 'random split': mr[m]['test']['accuracy']}
                     for m in mr if m in res.index}).T
fair['inflation (points)'] = 100 * (fair['random split'] - fair['grouped split (fair)'])
display(fair.style.format({'grouped split (fair)': '{:.1%}', 'random split': '{:.1%}', 'inflation (points)': '{:+.1f}'}))

fig, ax = plt.subplots(figsize=(10, 3.6))
x = np.arange(len(fair)); w = 0.38
ax.bar(x - w / 2, fair['grouped split (fair)'], w * 0.92, color=BLUE, label='grouped split (unseen photographers)')
ax.bar(x + w / 2, fair['random split'], w * 0.92, color=ORANGE, label='random split (photographers shared)')
for xi, (a, b) in enumerate(zip(fair['grouped split (fair)'], fair['random split'])):
    ax.text(xi + w / 2, b, f'{100 * (b - a):+.0f} pts', ha='center', va='bottom', fontsize=9, color=INK2)
ax.set_xticks(x, fair.index); ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1)); ax.grid(axis='x', visible=False)
ax.set_title('Same models, two ways of splitting the data'); ax.legend(loc='upper left', fontsize=9); ax.set_ylim(0, 0.8)
save(fig, '07_grouped_vs_random'); plt.show()
""")
note("fairness")

md(r"""
## 5. Code we wrote ourselves (no library does this)

| Component | File | Why it was needed |
|---|---|---|
| Byte-range photo fetcher | `scripts/02_map_shards.py`, `03_download.py` | Reads only the table of contents of each remote zip, then downloads each chosen photo by HTTP range. This avoided a 246 GB download (4.4 GB on disk) |
| Photographer-capped sampler | `scripts/01_select.py` | At most 10% of a country from one photographer; countries that cannot fill 3,000 photos under the cap are skipped |
| Photographer-grouped, country-stratified split | `scripts/04_split.py` | scikit-learn's `StratifiedGroupKFold` gave a 91/6/3 split because some groups are huge. Our greedy fill gives exactly 70/15/15 per country |
| Photographer-group bootstrap | this notebook, section 1 | Confidence intervals that resample whole photographers, the unit that is really independent |
| Distance error with spherical centroids | `scripts/p1_common.py` | Turns a country prediction into km: the spherical mean of each country's training photos, then haversine distance |
| Zero-shot-initialised cosine head with layer-wise LR decay | `scripts/p1_30_finetune.py` | CLIP fine-tuning starts at zero-shot accuracy (verified on 3,000 val photos before training: 39.63% vs 39.53%, same prediction for 96.4%; the rest are near-ties under bf16) |
| Photo quality measures + difference hash | `scripts/05_quality.py` | Brightness, contrast, sharpness, colourfulness and a 64-bit dHash, without extra libraries |

**Reused code and models (cited):** CLIP weights `openai/clip-vit-base-patch16` via Hugging Face `transformers`; ResNet-50 `IMAGENET1K_V2` weights via `torchvision`; metrics from `scikit-learn`; data from OSV-5M (Astruc et al., CVPR 2024; CC-BY-SA 4.0).
""")

md("## 6. Summary")
note("summary")

nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                  'language_info': {'name': 'python'}}
out = Path(__file__).resolve().parents[1] / 'notebooks' / '02_Problem1_Country.ipynb'
nbf.write(nb, out)
print('wrote', out)
