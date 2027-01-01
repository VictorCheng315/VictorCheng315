"""E12: the external Community Forensics detector (zero-shot) on every Problem-2 set, with the same protocol
(thresholds from validation reals at 1%/5% FPR; test reals as negatives).
Sets: easy / hard / heldout test fakes; E7 reconstruction variants; E8 Google Street View reals (false-positive rate).
Output: results/analysis/e12_external_detector.json
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2_eval import P2, ROOT, evaluate, p2_table
from p2_score import Detectors

A = P2 / "analysis"


def main():
    ds = p2_table()
    det = Detectors()
    rows = ds[ds.split.isin(["val", "test"])].copy()
    rows["commfor"] = det.commfor([str(P2 / p) for p in rows.path])
    val_real = rows[(rows.split == "val") & (rows.kind == "real")]
    te = rows[rows.split == "test"]
    te_real = te[te.kind == "real"]
    out = {"sets": {k: evaluate(te_real, te[te.kind == k], val_real, "commfor") for k in ["easy", "hard", "heldout"]}}
    src = pd.read_csv(A / "scores_identity.csv") if (A / "scores_identity.csv").exists() else None
    for v in ["identity", "sdxl_vae", "movq", "blur", "s025", "s050", "s075"]:
        d = A / "images" / v
        if d.exists() and src is not None:
            f = pd.DataFrame({"commfor": det.commfor([str(d / f"{s}.jpg") for s in src.source_id]), "cluster": src.cluster})
            out["sets"][f"e7_{v}"] = evaluate(te_real, f, val_real, "commfor")
    g = A / "images" / "gsv_meta.csv"  # written there by x08_camera_source.py
    if g.exists():
        gm = pd.read_csv(g)
        s = det.commfor([str(A / "images/gsv" / f"{i}.jpg") for i in gm.gid])
        thr = evaluate(te_real, te[te.kind == "easy"], val_real, "commfor", n=10)["thresholds"]
        out["gsv_fpr"] = {f"fpr@{f:g}": float((s >= t).mean()) for f, t in thr.items()}
    (ROOT / "results/analysis/e12_external_detector.json").write_text(json.dumps(out, indent=2))
    for k, v in out["sets"].items():
        print(f"{k:14s} AUC {v['auc']:.4f} TPR@1% {v['tpr@0.01']:.3f} TPR@5% {v['tpr@0.05']:.3f}")
    print("GSV", out.get("gsv_fpr"))


if __name__ == "__main__":
    main()
