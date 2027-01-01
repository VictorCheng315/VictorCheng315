"""Problem 2, step 5: detectors on frozen features (CLIP + logistic regression; FFT spectrum + logistic regression).

Trained on TRAIN (7,000 real vs 3,500 easy + 3,500 hard fakes); regularisation chosen on VAL by ROC-AUC;
the decision threshold is chosen on VAL (maximum balanced accuracy) and then applied unchanged to TEST and
to the held-out generator (Kandinsky 2.2, never seen in training).

Output: data/p2/meta/preds_<model>.csv with id, kind, split, label, p_fake (val + test rows)
        results/problem2/metrics_frozen.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from p1_common import PROJECT

P2 = PROJECT / "data" / "p2"
RES = PROJECT / "results" / "problem2"


def val_threshold(y, p):
    ts = np.unique(np.quantile(p, np.linspace(0.001, 0.999, 999)))
    bacc = [((p[y == 1] >= t).mean() + (p[y == 0] < t).mean()) / 2 for t in ts]
    return float(ts[int(np.argmax(bacc))])


def main():
    ds = pd.read_csv(P2 / "meta" / "dataset.csv")
    tr, va = (ds.split == "train").values, (ds.split == "val").values
    ev = ds.split.isin(["val", "test"]).values
    RES.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, fname in [("clip_linear", "clip_b16_pre"), ("fft_linear", "fft_radial")]:
        X = np.load(P2 / "features" / f"{fname}.npy").astype(np.float64)
        sc = StandardScaler().fit(X[tr])
        Xs = sc.transform(X)
        best = None
        for C in [1e-4, 1e-3, 1e-2, 1e-1, 1, 10]:
            m = LogisticRegression(C=C, max_iter=5000).fit(Xs[tr], ds.label[tr])
            auc = roc_auc_score(ds.label[va], m.predict_proba(Xs[va])[:, 1])
            print(f"  {name} C={C}: val AUC {auc:.4f}", flush=True)
            if best is None or auc > best[1]:
                best = (C, auc, m)
        C, auc, m = best
        p = m.predict_proba(Xs)[:, 1]
        thr = val_threshold(ds.label[va].values, p[va])
        out = ds.loc[ev, ["id", "kind", "split", "label", "country"]].assign(p_fake=p[ev])
        out.to_csv(P2 / "meta" / f"preds_{name}.csv", index=False)
        report[name] = {"C": C, "val_auc": auc, "threshold": thr}
        print(f"{name}: chose C={C} (val AUC {auc:.4f}), threshold {thr:.3f}", flush=True)
    (RES / "metrics_frozen.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
