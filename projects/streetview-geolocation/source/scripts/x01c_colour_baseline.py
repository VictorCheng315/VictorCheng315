"""Low-level baselines for Problem 1 (added 2026-11-30 after the macro review; descriptive).

How much country information is in global colour statistics and coarse layout alone?
  colour_hist : 8x8x8 RGB histogram of the 224 centre view (512-d, no spatial information)
  tiny_image  : the view downsampled to 16x16 RGB (768-d, colour + coarse layout)
Multinomial logistic regression on standardised features, C chosen on val. Reported like E1 (unseen-creator test,
country-standardised, photographer-cluster bootstrap). Output: results/analysis/e1c_colour_baseline.json
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats import cluster_bootstrap_std_acc
from x01_unseen_photographer import ROOT, load_meta

IMG = ROOT / "data/osv50"
CACHE = ROOT / "data/osv50/features/lowlevel.npz"


def feats(path):
    im = Image.open(IMG / path).convert("RGB")
    s = 224 / min(im.size)
    im = im.resize((max(224, round(im.width * s)), max(224, round(im.height * s))), Image.BICUBIC)
    l, t = (im.width - 224) // 2, (im.height - 224) // 2
    a = np.asarray(im.crop((l, t, l + 224, t + 224)))
    q = (a // 32).reshape(-1, 3).astype(np.int32)
    h = np.bincount(q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2], minlength=512) / q.shape[0]
    tiny = np.asarray(Image.fromarray(a).resize((16, 16), Image.BOX), dtype=np.float32).ravel() / 255
    return h.astype(np.float32), tiny


def main():
    df, test, _ = load_meta()
    if not CACHE.exists():
        with Pool(4) as p:
            r = p.map(feats, df.path.tolist(), chunksize=256)
        np.savez(CACHE, ids=df.index.values.astype(str), hist=np.stack([x[0] for x in r]), tiny=np.stack([x[1] for x in r]))
    z = np.load(CACHE, allow_pickle=True)
    pos = {i: k for k, i in enumerate(z["ids"])}
    out = {}
    for name in ["hist", "tiny"]:
        X = z[name]
        get = lambda part: (X[[pos[i] for i in part.index]], part.label.values)
        Xtr, ytr = get(df[df.split == "train"]); Xva, yva = get(df[df.split == "val"])
        sc = StandardScaler().fit(Xtr); Xtr, Xva = sc.transform(Xtr), sc.transform(Xva)
        best = None
        for C in [0.01, 0.1, 1.0]:
            m = LogisticRegression(C=C, max_iter=300).fit(Xtr, ytr)
            acc = (m.predict(Xva) == yva).mean()
            print(name, C, round(acc, 4), flush=True)
            if best is None or acc > best[0]:
                best = (acc, C, m)
        t = test.copy()
        t["ok"] = best[2].predict(sc.transform(X[[pos[i] for i in t.index]])) == t.label.values
        s = t[t.subset == "unseen"]
        pt, lo, hi = cluster_bootstrap_std_acc(s.ok.values, s.country.values, s.creator_id.values)
        out[name] = {"C": best[1], "val_acc": float(best[0]), "unseen_std_acc": pt, "ci": [lo, hi]}
        print(name, out[name], flush=True)
    (ROOT / "results/analysis/e1c_colour_baseline.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
