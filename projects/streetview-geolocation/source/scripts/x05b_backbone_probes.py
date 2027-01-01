"""E5: linear probes on the extra frozen backbones (features from x05_backbone_features.py), with the SAME probe
recipe and weight-decay grid as the original clip_linear / resnet50_linear (p1_20_frozen_models.linear_probe),
weight decay chosen on VAL, TEST scored once. Reported on the unseen-creator test subset (E1), with paired,
photographer-clustered differences for the two pre-registered contrasts:
  C1 geo-specialised pretraining: streetclip_336 - clip_l14_336
  C2 text supervision:            clip_l14_224 - dinov2_l14_224
Output: results/analysis/e5_backbones.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1_20_frozen_models as fm
from device import get_device
from stats import cluster_bootstrap_mean, cluster_bootstrap_std_acc
from x01_unseen_photographer import ROOT, load_meta

fm.DEV = get_device().type
FEATS = ["clip_l14_224", "dinov2_l14_224", "clip_l14_336", "streetclip_336"]
WDS = [1e-3, 1e-2, 1e-1, 1.0, 3.0, 10.0, 30.0]
CONTRASTS = {"C1_geo_pretraining": ("streetclip_336", "clip_l14_336"), "C2_text_supervision": ("clip_l14_224", "dinov2_l14_224")}


def main():
    df, test, _ = load_meta()
    idx = df.reset_index()
    y = idx.label.values
    sets = {s: np.flatnonzero(idx.split.values == s) for s in ["train", "val", "test"]}
    test_ids = idx.id.values[sets["test"]]
    sub = test.loc[test_ids]
    unseen = (sub.subset == "unseen").values
    out, ok = {}, {}
    for name in FEATS:
        f = ROOT / "data/osv50/features" / f"{name}.npy"
        if not f.exists():
            print("missing", name); continue
        X = torch.as_tensor(np.load(f).astype(np.float32), device=fm.DEV)
        best = None
        for wd in WDS:
            pv, = fm.linear_probe(X[sets["train"]], y[sets["train"]], [X[sets["val"]]], wd)
            acc = float((pv.argmax(1) == y[sets["val"]]).mean())
            print(f"  {name} wd={wd}: val {acc:.4f}", flush=True)
            if best is None or acc > best[1]:
                best = (wd, acc)
        pv, pt = fm.linear_probe(X[sets["train"]], y[sets["train"]], [X[sets["val"]], X[sets["test"]]], best[0])
        o = pt.argmax(1) == y[sets["test"]]
        ok[name] = o
        pt_, lo, hi = cluster_bootstrap_std_acc(o[unseen], sub.country.values[unseen], sub.creator_id.values[unseen])
        out[name] = {"wd": best[0], "val_acc": best[1], "test_acc_all": float(o.mean()),
                     "unseen_std_acc": pt_, "unseen_ci": [lo, hi]}
        print(name, out[name], flush=True)
        del X
    out["contrasts"] = {}
    for k, (a, b) in CONTRASTS.items():
        if a in ok and b in ok:
            d = (ok[a].astype(float) - ok[b].astype(float))[unseen]
            pt_, lo, hi, p = cluster_bootstrap_mean(d, sub.creator_id.values[unseen])
            out["contrasts"][k] = {"diff_acc_unseen": pt_, "ci": [lo, hi], "p": p}
    (ROOT / "results/analysis/e5_backbones.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["contrasts"], indent=1))


if __name__ == "__main__":
    main()
