"""Shared Problem-2 evaluation protocol (analysis/DESIGN.md E10), used by every P2 analysis script.

Thresholds come from VALIDATION reals only, at 1% and 5% false-positive rate, and are then frozen.
For a set of fakes compared against the TEST reals we report: AUC, TPR at each frozen threshold, the achieved test FPR,
and balanced accuracy at the 5% threshold. Intervals:
  - conditional (thresholds fixed): cluster bootstrap over the test rows,
  - threshold-re-estimated: additionally resample validation reals (by photographer) and recompute the thresholds.
Clusters: photographer of the source photo (reals, and fakes derived from a real photo); otherwise each fake alone.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
P2 = ROOT / "data" / "p2"
DETECTORS = ["clip_linear", "resnet50_finetune", "fft_linear"]
FPRS = (0.01, 0.05)


def p2_table():
    """dataset.csv + stored predictions of all detectors + photographer cluster per row."""
    ds = pd.read_csv(P2 / "meta" / "dataset.csv", dtype={"source_id": str})
    idx = pd.read_csv(ROOT / "data/osv50/meta/index.csv", dtype={"id": str, "creator_id": str}).set_index("id")
    ds["cluster"] = ds.source_id.map(idx.creator_id)
    ds["cluster"] = ds.cluster.fillna("solo_" + ds.id)
    for d in DETECTORS:
        ds[d] = ds.id.map(pd.read_csv(P2 / "meta" / f"preds_{d}.csv").set_index("id").p_fake)
    return ds


def thresholds(val_real_scores, fprs=FPRS):
    return {f: float(np.quantile(val_real_scores, 1 - f)) for f in fprs}


def _metrics(real, fake, thr):
    y = np.r_[np.zeros(len(real)), np.ones(len(fake))]
    out = {"auc": roc_auc_score(y, np.r_[real, fake])}
    for f, t in thr.items():
        out[f"tpr@{f:g}"] = float((fake >= t).mean())
        out[f"fpr@{f:g}"] = float((real >= t).mean())
    out["bacc@0.05"] = 0.5 * (out["tpr@0.05"] + 1 - out["fpr@0.05"])
    return out


def _cluster_resample(values, clusters, rng):
    codes = pd.factorize(clusters)[0]
    order = np.argsort(codes, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(codes[order])) + 1)
    return values[np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])]


def evaluate(real: pd.DataFrame, fake: pd.DataFrame, val_real: pd.DataFrame, det: str, n=1000, seed=0):
    """real/fake/val_real: frames with columns [det, 'cluster']. Returns point estimates and both intervals."""
    thr = thresholds(val_real[det].values)
    point = _metrics(real[det].values, fake[det].values, thr)
    rng = np.random.default_rng(seed)
    scores = np.r_[real[det].values, fake[det].values]
    y = np.r_[np.zeros(len(real)), np.ones(len(fake))]
    codes = pd.factorize(np.r_[real.cluster.values, fake.cluster.values])[0]
    order = np.argsort(codes, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(codes[order])) + 1)
    vr = val_real[det].values
    cond, reest = [], []
    for _ in range(n):
        b = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        r, fk = scores[b][y[b] == 0], scores[b][y[b] == 1]
        if len(r) == 0 or len(fk) == 0:
            continue
        cond.append(_metrics(r, fk, thr))
        reest.append(_metrics(r, fk, thresholds(_cluster_resample(vr, val_real.cluster.values, rng))))
    res = {"n_real": len(real), "n_fake": len(fake), "thresholds": thr}
    for k, v in point.items():
        res[k] = float(v)
        res[k + "_ci"] = [float(x) for x in np.percentile([c[k] for c in cond], [2.5, 97.5])]
        if k.startswith(("tpr", "fpr", "bacc")):
            res[k + "_ci_reest"] = [float(x) for x in np.percentile([c[k] for c in reest], [2.5, 97.5])]
    return res
