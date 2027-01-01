"""Location leakage check (added 2026-11-30 after the macro review; not pre-registered, reported as such).

Unseen-creator test photos can still be on the same street as training photos taken by others. For every test photo,
distance (haversine) to the nearest training photo. Accuracy by distance bin for the fine-tuned models and for
zero-shot CLIP (never trained on these photos: its curve shows how much harder remote places are by themselves).
Memorisation signal = how much faster the fine-tuned curve falls with distance than the zero-shot curve.
Headline: country-standardised accuracy of unseen-creator photos farther than 1 / 5 / 25 km from any training photo.
Output: results/analysis/e1b_location_leakage.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.neighbors import BallTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats import cluster_bootstrap_std_acc
from x01_unseen_photographer import PREDS, ROOT, load_meta

BINS = [0, 0.1, 1, 5, 25, 100, 1e9]  # km
LABELS = ["<0.1km", "0.1-1km", "1-5km", "5-25km", "25-100km", ">100km"]
MODELS = ["streetclip_finetune_336", "clip_b16_finetune", "resnet50_finetune", "clip_linear", "clip_zeroshot"]


def main():
    df, test, _ = load_meta()
    train = df[df.split == "train"]
    tree = BallTree(np.radians(train[["latitude", "longitude"]].values), metric="haversine")
    d, _ = tree.query(np.radians(test[["latitude", "longitude"]].values), k=1)
    test["nn_km"] = d[:, 0] * 6371.0
    test["bin"] = np.digitize(test.nn_km, BINS[1:-1])
    out = {"nn_km_quantiles": {q: float(test.nn_km.quantile(q)) for q in [0.1, 0.25, 0.5, 0.75, 0.9]},
           "bins": LABELS, "models": {}}
    u = test.subset == "unseen"
    out["count_by_bin_unseen"] = {LABELS[b]: int(((test.bin == b) & u).sum()) for b in range(len(LABELS))}
    out["countries_by_bin_unseen"] = {LABELS[b]: int(test[(test.bin == b) & u].country.nunique()) for b in range(len(LABELS))}
    for m in MODELS:
        z = np.load(PREDS / f"{m}__test.npz")
        t = test.loc[z["ids"].astype(str)].copy()
        assert (t.label.values == z["y"]).all()
        t["ok"] = z["probs"].argmax(1) == z["y"]
        r = {"raw_acc_by_bin_unseen": {LABELS[b]: float(t[(t.bin == b) & (t.subset == "unseen")].ok.mean())
                                       for b in range(len(LABELS))}}
        for km in [1, 5, 25]:
            s = t[(t.subset == "unseen") & (t.nn_km > km)]
            keep = s.country.value_counts()
            s = s[s.country.isin(keep[keep >= 20].index)]
            pt, lo, hi = cluster_bootstrap_std_acc(s.ok.values, s.country.values, s.creator_id.values)
            r[f"unseen_gt{km}km"] = {"n": len(s), "countries": int(s.country.nunique()), "std_acc": pt, "ci": [lo, hi]}
            # same countries, all distances, for a like-for-like comparison
            a = t[(t.subset == "unseen") & t.country.isin(s.country.unique())]
            r[f"unseen_all_same_countries_as_gt{km}km"] = float(a.groupby("country").ok.mean().mean())
        out["models"][m] = r
        print(m, {k: round(v, 3) for k, v in r["raw_acc_by_bin_unseen"].items()},
              {km: (r[f"unseen_gt{km}km"]["n"], r[f"unseen_gt{km}km"]["countries"], round(r[f"unseen_gt{km}km"]["std_acc"], 3),
                    round(r[f"unseen_all_same_countries_as_gt{km}km"], 3)) for km in [1, 5, 25]}, flush=True)
    print(out["count_by_bin_unseen"], out["nn_km_quantiles"])
    (ROOT / "results/analysis/e1b_location_leakage.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
