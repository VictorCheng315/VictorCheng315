"""Builds notebooks/03_Problem2_FakeDetection.ipynb (Final Project, Problem 2: real or AI-generated?).

Reads results produced by p2_10 ... p2_70. Commentary lives in p2_commentary.py and is written only
after reviewing the outputs.
"""
from pathlib import Path

import nbformat as nbf

C = {}
CF = Path(__file__).with_name("p2_commentary.py")
if CF.exists():
    exec(CF.read_text(encoding="utf-8"), {"C": C})

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))
note = lambda key: md(C.get(key, f"*(commentary `{key}` to be written after reviewing the output)*"))

md(r"""
# Where Was This Photo Taken, and Is It Even Real?
## Part 3b: Problem 2, is this street photo real or AI-generated?

**Task:** binary classification. Input: a 256×256 street photo. Output: real or AI-generated.

**Data (all built by `scripts/p2_10` … `p2_30`):**

| | per country | total | splits | how it was made |
|---|---|---|---|---|
| Real | 200 | 10,000 | 70 / 15 / 15 | OSV-5M photos, taken from the Problem 1 splits (so test photographers are unseen) |
| Easy fake | 100 | 5,000 | 70 / 15 / 15 | SDXL-Turbo **text-to-image** from prompts like "a dashcam photo of a rural road in Japan, after rain"; 144 prompt variants |
| Hard fake | 100 | 5,000 | same as its source photo | SDXL-Turbo **image-to-image** on the **original 512-px photo** (fetched again from OSV-5M), with its last diffusion step re-generated, so the scene stays the same (CLIP similarity to the source 0.885 in a 16-photo check; 2 re-generated steps drifted too far) |
| Held-out fake | 20 | 1,000 | **test only** | **Kandinsky 2.2**, a different model family with a different image decoder; never seen in training |

**Fair-testing rules:**
* **Same file format for both classes.** The original OSV-5M photos are JPEG quality 75 (their quantisation tables are identical to PIL's quality 75), and our copies were halved during decoding and re-saved at quality 90. Every fake goes through exactly the same chain, using the same code. Then both classes are centre-cropped to 256×256 and saved at a random JPEG quality of 75–95, with no metadata.
* **Balanced countries:** every country has the same number of real, easy and hard images, so the country cannot predict "fake".
* **No leakage of pairs:** a hard fake is always in the same split as the real photo it came from.
* **Same starting resolution:** hard fakes start from the same 512-px originals as the real photos. Our first attempt started from our 256-px copies upscaled to 512. Those fakes came out far blurrier than real photos (median sharpness 220 vs 664), and sharpness *alone* separated them with AUC 0.83, a shortcut our own pipeline had created. They were discarded.
* **Toughest test:** a generator the detector never saw (Kandinsky 2.2).
* The threshold is chosen on validation and applied unchanged to test and to the held-out generator.

### The detectors, and their pros and cons for this data

| | A. CLIP features + logistic regression | B. Fine-tuned ResNet-50 | C. Frequency spectrum + logistic regression |
|---|---|---|---|
| Idea | "UnivFD" (Ojha et al., CVPR 2023): features of a large pre-trained model are general enough that a linear classifier separates real from fake, even for unseen generators | Wang et al. (CVPR 2020): train a CNN end to end on real vs fake; low-level artifacts of the generator are learned directly | Our own code after Durall et al. (CVPR 2020): up-sampling layers leave periodic traces, so the radially averaged Fourier spectrum (128 numbers per image) is fed to a linear classifier |
| Input | centre 224 crop, **no resizing** (resizing smooths away pixel traces) | random / centre 224 crop, no resizing | full 256×256 grey image |
| Pros | Nothing to fine-tune; trains in seconds; known to generalise across generators | Can learn very fine pixel-level artifacts; usually the most accurate on the generator it was trained on | Fully interpretable; tiny model; shows whether frequency traces alone are enough |
| Cons | CLIP looks at content more than pixels, so near-identical img2img fakes may fool it | Tends to over-fit to the training generator's fingerprint, so it may fail on a new generator | JPEG compression and resizing blur the spectrum, so it may be weak after our matching pipeline |
""")

code(r"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, matplotlib as mpl
from PIL import Image, ImageDraw
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, f1_score
from IPython.display import display

sys.path.insert(0, '../scripts')
from p1_common import PROJECT, COUNTRIES
P2 = PROJECT / 'data' / 'p2'; RES = PROJECT / 'results' / 'problem2'
FIG = PROJECT / 'figures' / 'problem2'; FIG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
INK, INK2, MUTED, GRID, AXIS, SURF = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7', '#fcfcfb'
plt.rcParams.update({
    'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF,
    'font.family': ['Segoe UI', 'DejaVu Sans'], 'font.size': 10,
    'axes.edgecolor': AXIS, 'axes.linewidth': 0.8, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'axes.titlesize': 12, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'axes.titlepad': 10,
    'text.color': INK, 'axes.labelcolor': INK2, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'xtick.labelcolor': INK2, 'ytick.labelcolor': INK2, 'legend.frameon': False})
save = lambda fig, name: fig.savefig(FIG / f'{name}.png', dpi=150, bbox_inches='tight')

ds = pd.read_csv(P2 / 'meta' / 'dataset.csv', dtype={'source_id': str})  # ids as text: as numbers they lose digits
jobs = pd.read_csv(P2 / 'meta' / 'jobs.csv', dtype={'source_id': str})
display(pd.crosstab(ds.kind, ds.split, margins=True))
""")

md("## 1. What the images look like")

code(r"""
T = 190
def tile(path, txt):
    im = Image.open(path).convert('RGB').resize((T, T)); d = ImageDraw.Draw(im)
    d.rectangle((0, 0, T, 15), fill='black'); d.text((3, 2), txt, fill='white'); return im
rng = np.random.default_rng(3)
cs = rng.choice(COUNTRIES, 6, replace=False)
rows = []
for kind in ['real', 'easy', 'heldout']:
    rows.append([tile(P2 / ds[(ds.kind == kind) & (ds.country == c)].sample(1, random_state=1).path.iloc[0], f'{kind.upper()} {c}') for c in cs])
hard = ds[ds.kind == 'hard'].sample(3, random_state=2)
pair = []
for r in hard.itertuples():
    pair += [tile(P2 / f'images/real_{r.source_id}.jpg', f'REAL {r.country}'), tile(P2 / r.path, f'HARD (from left)')]
rows.insert(2, pair)
sheet = Image.new('RGB', (T * 6, T * 4), 'white')
for i, row in enumerate(rows):
    for j, im in enumerate(row): sheet.paste(im, (j * T, i * T))
sheet.save(FIG / '01_samples.png')
fig, ax = plt.subplots(figsize=(15, 10)); ax.imshow(sheet); ax.axis('off')
ax.set_title('Rows: real, easy fake (text-to-image), hard fake pairs (real | regenerated), held-out generator (Kandinsky 2.2)')
plt.show()
""")
note("samples")

md("## 2. Shortcut check: can trivial cues separate the classes?")

code(r"""
import cv2
def stats(p):
    g = cv2.imread(str(P2 / p), cv2.IMREAD_GRAYSCALE); c = cv2.imread(str(P2 / p))
    return g.mean(), g.std(), cv2.Laplacian(g, cv2.CV_64F).var(), cv2.cvtColor(c, cv2.COLOR_BGR2HSV)[..., 1].mean()
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(12) as ex:
    st = np.array(list(ex.map(stats, ds.path)))
ds[['brightness', 'contrast', 'sharpness', 'saturation']] = st
ev = ds[ds.split == 'test']
rows = []
for feat in ['final_quality', 'file_bytes', 'brightness', 'contrast', 'sharpness', 'saturation']:
    for kind in ['easy', 'hard']:
        sub = ev[ev.kind.isin(['real', kind])]
        a = roc_auc_score(sub.label, sub[feat]); rows.append({'cue': feat, 'fake type': kind, 'AUC': max(a, 1 - a),
                                                             'real median': sub[sub.label == 0][feat].median(),
                                                             'fake median': sub[sub.label == 1][feat].median()})
sc = pd.DataFrame(rows).pivot(index='cue', columns='fake type', values='AUC')
display(pd.DataFrame(rows).round(3))
print('AUC 0.5 = useless cue, 1.0 = perfectly separating. (AUC is folded: max(AUC, 1-AUC).)')
""")
note("shortcuts")

md("## 3. Results")

code(r"""
models = {'clip_linear': 'A. CLIP + logistic regression', 'resnet50_finetune': 'B. Fine-tuned ResNet-50',
          'fft_linear': 'C. Frequency spectrum + logistic regression'}
thr = {**{k: v['threshold'] for k, v in json.loads((RES / 'metrics_frozen.json').read_text()).items()},
       **{k: v['threshold'] for k, v in json.loads((RES / 'metrics_resnet50_finetune.json').read_text()).items()}}
P = {m: pd.read_csv(P2 / 'meta' / f'preds_{m}.csv') for m in models}
rng = np.random.default_rng(0)
def boot_auc(y, p, n=1000):
    idx = [rng.integers(0, len(y), len(y)) for _ in range(n)]
    return np.percentile([roc_auc_score(y[i], p[i]) for i in idx], [2.5, 97.5])
rows = []
for m, name in models.items():
    d = P[m]; t = thr[m]
    te = d[(d.split == 'test') & d.kind.isin(['real', 'easy', 'hard'])]
    ho = d[(d.split == 'test') & d.kind.isin(['real', 'heldout'])]
    pred = (te.p_fake >= t).astype(int)
    lo, hi = boot_auc(te.label.values, te.p_fake.values)
    rows.append({'model': name, 'test AUC': roc_auc_score(te.label, te.p_fake), 'AUC 95% CI': f'{lo:.3f}-{hi:.3f}',
                 'test accuracy': (pred == te.label).mean(), 'F1 (fake)': f1_score(te.label, pred),
                 'real kept (TNR)': (te[te.label == 0].p_fake < t).mean(),
                 'easy caught': (te[te.kind == 'easy'].p_fake >= t).mean(),
                 'hard caught': (te[te.kind == 'hard'].p_fake >= t).mean(),
                 'AUC easy only': roc_auc_score(te[te.kind != 'hard'].label, te[te.kind != 'hard'].p_fake),
                 'AUC hard only': roc_auc_score(te[te.kind != 'easy'].label, te[te.kind != 'easy'].p_fake),
                 'HELD-OUT AUC': roc_auc_score(ho.label, ho.p_fake),
                 'held-out caught': (ho[ho.kind == 'heldout'].p_fake >= t).mean()})
R = pd.DataFrame(rows).set_index('model')
display(R.style.format({c: '{:.3f}' for c in R.columns if c != 'AUC 95% CI'}))
print('Thresholds chosen on validation:', {m: round(t, 3) for m, t in thr.items()})
""")
note("results")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
for ax, (title, kinds) in zip(axes, [('Easy fakes (text-to-image) vs real', ['real', 'easy']),
                                     ('Hard fakes (img2img) vs real', ['real', 'hard']),
                                     ('HELD-OUT generator (Kandinsky 2.2) vs real', ['real', 'heldout'])]):
    for (m, name), col in zip(models.items(), [BLUE, ORANGE, AQUA]):
        d = P[m]; s = d[(d.split == 'test') & d.kind.isin(kinds)]
        fpr, tpr, _ = roc_curve(s.label, s.p_fake)
        ax.plot(fpr, tpr, color=col, lw=2, label=f'{name.split(". ")[1]} (AUC {roc_auc_score(s.label, s.p_fake):.3f})')
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1); ax.set_title(title, fontsize=11)
    ax.set_xlabel('false positive rate (real flagged as fake)'); ax.set_ylabel('true positive rate (fake caught)')
    ax.legend(loc='lower right', fontsize=8.5)
fig.tight_layout(); save(fig, '02_roc'); plt.show()

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, (m, name) in zip(axes, models.items()):
    d = P[m]; te = d[(d.split == 'test') & d.kind.isin(['real', 'easy', 'hard'])]
    cm = confusion_matrix(te.label, (te.p_fake >= thr[m]).astype(int))
    ax.imshow(cm, cmap=mpl.colors.LinearSegmentedColormap.from_list('b', ['#f0f5fc', '#2a78d6']))
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{cm[i, j]:,}', ha='center', va='center', color=INK if cm[i, j] < cm.max() * 0.6 else 'white', fontsize=12)
    ax.set_xticks([0, 1], ['pred real', 'pred fake']); ax.set_yticks([0, 1], ['real', 'fake'])
    ax.grid(False); ax.set_title(name, fontsize=10)
fig.suptitle('Confusion matrices on the test set (threshold from validation)', x=0.01, ha='left', fontweight='bold')
fig.tight_layout(); save(fig, '03_confusion'); plt.show()
""")
note("roc")

code(r"""
h = pd.read_csv(RES / 'history_resnet50_finetune.csv')
display(h.round(4).set_index('epoch'))
t_ = json.loads((RES / 'metrics_frozen.json').read_text())
print('Logistic-regression C chosen on validation:', {k: v['C'] for k, v in t_.items()})
""")
note("training")

md("## 4. Where the detectors fail")

code(r"""
BEST = R['test AUC'].idxmax(); bm = [k for k, v in models.items() if v == BEST][0]
d = P[bm].merge(ds[['id', 'final_quality', 'sharpness']], on='id')
te = d[(d.split == 'test') & d.kind.isin(['real', 'easy', 'hard'])]
t = thr[bm]
print('best detector by test AUC:', BEST)
# accuracy by final JPEG quality
te = te.assign(qbin=pd.cut(te.final_quality, [74, 80, 85, 90, 95]), correct=((te.p_fake >= t).astype(int) == te.label))
display(te.groupby('qbin', observed=True).correct.mean().rename('accuracy').to_frame().T.round(3))
# per country
pc = te.groupby('country').correct.mean().sort_values()
print('per-country test accuracy: min', pc.index[0], f'{pc.iloc[0]:.1%}', '| max', pc.index[-1], f'{pc.iloc[-1]:.1%}',
      '| std across countries', f'{pc.std():.3f}')
# examples of mistakes
miss = te[(te.label == 1) & (te.p_fake < t)].sort_values('p_fake').head(4)
fp = te[(te.label == 0) & (te.p_fake >= t)].sort_values('p_fake', ascending=False).head(4)
ims = [tile(P2 / f'images/{i}.jpg', f'missed {k} p={p:.2f}') for i, k, p in zip(miss.id, miss.kind, miss.p_fake)] + \
      [tile(P2 / f'images/{i}.jpg', f'real flagged p={p:.2f}') for i, p in zip(fp.id, fp.p_fake)]
sheet = Image.new('RGB', (T * 4, T * 2), 'white')
for k, im in enumerate(ims): sheet.paste(im, ((k % 4) * T, (k // 4) * T))
fig, ax = plt.subplots(figsize=(12, 6)); ax.imshow(sheet); ax.axis('off')
ax.set_title(f'{BEST}: most confident mistakes (top: fakes it missed; bottom: real photos it flagged)'); plt.show()
sheet.save(FIG / '04_mistakes.png')
""")
note("errors")

md("## 5. How well do image generators picture each country?")

code(r"""
cc = pd.read_csv(P2 / 'meta' / 'country_of_images.csv')
real_te = cc[(cc.kind == 'real') & (cc.split == 'test')]
rows = {}
for k, sub in [('real (test)', real_te), ('SDXL-Turbo easy', cc[cc.kind == 'easy']), ('Kandinsky', cc[cc.kind == 'heldout'])]:
    rows[k] = sub.assign(ok=sub.pred == sub.country).groupby('country').ok.mean()
G = pd.DataFrame(rows)
print('Share recognised as the intended country:', {k: f'{(cc_.pred == cc_.country).mean():.1%}' for k, cc_ in
      [('real (test)', real_te), ('SDXL-Turbo easy', cc[cc.kind == 'easy']), ('Kandinsky', cc[cc.kind == 'heldout'])]})
G = G.sort_values('SDXL-Turbo easy')
fig, ax = plt.subplots(figsize=(14, 4.4))
x = np.arange(len(G))
ax.bar(x - 0.2, G['real (test)'], 0.4, color=AXIS, label='real test photos (30 per country)')
ax.bar(x + 0.2, G['SDXL-Turbo easy'], 0.4, color=BLUE, label='SDXL-Turbo fakes (100 per country)')
ax.set_xticks(x, G.index, rotation=90, fontsize=8); ax.set_ylim(0, 1); ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1))
ax.grid(axis='x', visible=False); ax.legend(loc='upper left')
ax.set_title('Does the country model recognise the prompted country in generated images?')
save(fig, '05_generator_countries'); plt.show()
easy = cc[cc.kind == 'easy']
conf = easy[easy.pred != easy.country].groupby(['country', 'pred']).size().sort_values(ascending=False).head(12)
display(conf.rename('n of 100').to_frame())
""")
note("generators")

md("## 6. Code we wrote ourselves")
note("custom")

md("## 7. Summary")
note("summary")

nb = nbf.v4.new_notebook(); nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                  'language_info': {'name': 'python'}}
out = Path(__file__).resolve().parents[1] / 'notebooks' / '03_Problem2_FakeDetection.ipynb'
nbf.write(nb, out); print('wrote', out)
