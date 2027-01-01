"""E2a: do models predict the photographer's *training* countries more often than geography explains?

For each test photo whose photographer appears in train (always under other countries, by construction of the
photographer x country split), S = that photographer's training countries; hit = predicted country in S.
Baseline (geography-matched): the 50 unseen-photographer test photos of the same true country whose distance to the
nearest training photo of any country in S is closest to this photo's distance; baseline = their rate of predicting
a country in S. Effect = mean(hit - baseline), photographer-cluster bootstrap. Pre-registered in analysis/PREREG.md.
Output: results/analysis/e2a_photographer_association.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.neighbors import BallTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats import cluster_bootstrap_mean
from x01_unseen_photographer import PREDS, ROOT, load_meta

K = 50


def main():
    df, test, countries = load_meta()
    train = df[df.split == "train"]
    rad = lambda f: np.radians(f[["latitude", "longitude"]].values)
    D = np.zeros((len(test), len(countries)))  # km from each test photo to nearest training photo of each country
    for k, c in enumerate(countries):
        D[:, k] = BallTree(rad(train[train.country == c]), metric="haversine").query(rad(test))[0][:, 0] * 6371
    pos = {i: n for n, i in enumerate(test.index)}
    creator_countries = train.groupby("creator_id").label.agg(lambda s: set(s.unique()))
    out = {}
    for model in ["streetclip_finetune_336", "clip_b16_finetune", "resnet50_finetune"]:
        z = np.load(PREDS / f"{model}__test.npz")
        pred = dict(zip(z["ids"].astype(str), z["probs"].argmax(1)))
        t = test.assign(pred=[pred[i] for i in test.index])
        unseen = t[t.subset == "unseen"]
        by_country = {c: g for c, g in unseen.groupby("label")}
        rows = []
        for i, r in t[t.subset == "seen"].iterrows():
            S = sorted(creator_countries[r.creator_id])
            d_i = D[pos[i], S].min()
            ctrl = by_country[r.label]
            d_c = D[[pos[j] for j in ctrl.index]][:, S].min(1)
            nn = np.argsort(np.abs(d_c - d_i))[:K]
            base = np.isin(ctrl.pred.values[nn], S).mean()
            base_unmatched = np.isin(ctrl.pred.values, S).mean()
            rows.append((r.creator_id, float(r.pred in S), base, base_unmatched, d_i, bool(r.seq_in_train)))
        cid, hit, base, base_u, dist, seq = map(np.array, zip(*rows))
        eff = cluster_bootstrap_mean(hit - base, cid)
        eff_u = cluster_bootstrap_mean(hit - base_u, cid)
        out[model] = {"n_seen": len(rows), "n_creators": int(len(set(cid))),
                      "hit_rate": float(hit.mean()), "baseline_matched": float(base.mean()),
                      "baseline_unmatched": float(base_u.mean()),
                      "effect_matched": eff[:3], "p_matched": eff[3],
                      "effect_unmatched": eff_u[:3], "median_km_to_S": float(np.median(dist)),
                      "n_seq_in_train": int(seq.sum()),
                      "effect_matched_excl_shared_drives": cluster_bootstrap_mean((hit - base)[~seq], cid[~seq])[:3]}
        print(model, json.dumps(out[model]), flush=True)
    (ROOT / "results/analysis/e2a_photographer_association.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
