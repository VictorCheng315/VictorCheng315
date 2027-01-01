"""Problem 2: refit the chosen CLIP + logistic-regression and FFT + logistic-regression detectors and save them, so the app and later analyses can
score new images. The original run (p2_50) kept only predictions.

Same training rows, features and hyper-parameter (C chosen on validation in p2_50, read from metrics_frozen.json).
Parity check: the refitted model must reproduce the stored validation/test probabilities. CLIP reproduces to ~1e-13;
the FFT features are poorly conditioned, so L-BFGS stops at a slightly different point across machines (max diff ~3e-3);
for it we require max diff < 1e-2 and identical test AUC to 4 decimals.
Output: checkpoints/p2_<name>.joblib  {scaler, model, threshold, feature}
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
P2 = ROOT / "data" / "p2"


def main():
    ds = pd.read_csv(P2 / "meta" / "dataset.csv")
    cfgs = json.loads((ROOT / "results/problem2/metrics_frozen.json").read_text())
    tr = (ds.split == "train").values
    for name, feature in [("clip_linear", "clip_b16_pre"), ("fft_linear", "fft_radial")]:
        X = np.load(P2 / "features" / f"{feature}.npy").astype(np.float64)
        scaler = StandardScaler().fit(X[tr])
        model = LogisticRegression(C=cfgs[name]["C"], max_iter=5000).fit(scaler.transform(X[tr]), ds.label[tr])
        p = model.predict_proba(scaler.transform(X))[:, 1]
        stored = pd.read_csv(P2 / "meta" / f"preds_{name}.csv").set_index("id").p_fake
        diff = np.abs(pd.Series(p, index=ds.id).loc[stored.index].values - stored.values).max()
        print(f"{name}: max |refit - stored| = {diff:.2e}")
        te = (ds.split == "test").values
        from sklearn.metrics import roc_auc_score
        st_te = stored.reindex(ds.id[te]).values
        auc_new, auc_old = roc_auc_score(ds.label[te], p[te]), roc_auc_score(ds.label[te], st_te)
        tol = 1e-6 if name == "clip_linear" else 1e-2
        if diff > tol or abs(auc_new - auc_old) > 1e-4:
            sys.exit(f"parity check failed for {name}: diff {diff:.2e}, test AUC {auc_new:.5f} vs {auc_old:.5f}")
        print(f"  test AUC refit {auc_new:.5f} vs stored {auc_old:.5f}")
        out = ROOT / "checkpoints" / f"p2_{name}.joblib"
        joblib.dump({"scaler": scaler, "model": model, "threshold": cfgs[name]["threshold"], "feature": feature}, out)
        print(f"saved {out}")


if __name__ == "__main__":
    main()
