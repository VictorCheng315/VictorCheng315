"""E10: re-evaluate the three existing detectors with the shared protocol (frozen val-FPR thresholds, achieved FPR,
clustered intervals), per fake set. Model choice is by VALIDATION AUC only. Output: results/analysis/e10_detectors.json
"""
import json
import sys
from pathlib import Path

from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2_eval import DETECTORS, ROOT, evaluate, p2_table


def main():
    ds = p2_table()
    val, te = ds[ds.split == "val"], ds[ds.split == "test"]
    val_real, te_real = val[val.kind == "real"], te[te.kind == "real"]
    out = {"val_auc_easy_hard": {d: float(roc_auc_score(val.label, val[d])) for d in DETECTORS}}
    out["chosen_on_val"] = max(out["val_auc_easy_hard"], key=out["val_auc_easy_hard"].get)
    for d in DETECTORS:
        out[d] = {}
        for kind in ["easy", "hard", "heldout"]:
            r = evaluate(te_real, te[te.kind == kind], val_real, d)
            out[d][kind] = r
            print(f"{d:18s} {kind:8s} AUC {r['auc']:.4f} [{r['auc_ci'][0]:.4f},{r['auc_ci'][1]:.4f}]  "
                  f"TPR@1% {r['tpr@0.01']:.3f} (FPR {r['fpr@0.01']:.3f})  TPR@5% {r['tpr@0.05']:.3f} "
                  f"(FPR {r['fpr@0.05']:.3f})  bAcc {r['bacc@0.05']:.3f}", flush=True)
    (ROOT / "results/analysis/e10_detectors.json").write_text(json.dumps(out, indent=2))
    print("chosen on val:", out["chosen_on_val"], out["val_auc_easy_hard"])


if __name__ == "__main__":
    main()
