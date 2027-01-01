"""E1: accuracy of every saved Problem-1 model on test photos whose photographer never appears in train
(under any country), with drive sequences that also occur in train removed. Pre-registered in analysis/PREREG.md.

Country-standardised accuracy = mean of per-country accuracies (the subset is not balanced across countries).
CI: photographer-cluster bootstrap. Output: results/analysis/e1_unseen_photographer.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats import cluster_bootstrap_std_acc

ROOT = Path(__file__).resolve().parents[1]
PREDS = ROOT / "results" / "problem1" / "preds"


def load_meta():
    idx = pd.read_csv(ROOT / "data/osv50/meta/index.csv", dtype={"id": str, "creator_id": str})
    spl = pd.read_csv(ROOT / "data/osv50/meta/splits.csv", dtype={"id": str})
    df = idx.merge(spl[["id", "split"]], on="id").set_index("id")
    countries = sorted(df.country.unique())
    df["label"] = df.country.map({c: i for i, c in enumerate(countries)})
    train = df[df.split == "train"]
    test = df[df.split == "test"].copy()
    test["creator_id"] = test.creator_id.fillna("seq_" + test.sequence.astype(str))  # 5 photos lack a creator id
    test["seen_creator"] = test.creator_id.isin(set(train.creator_id))
    test["seq_in_train"] = test.sequence.isin(set(train.sequence))
    test["subset"] = np.where(test.seen_creator, "seen", np.where(test.seq_in_train, "excluded_seq", "unseen"))
    return df, test, countries


def std_acc(f):
    return f.groupby("country").ok.mean().mean()


def main():
    _, test, _ = load_meta()
    out = {"counts": test.subset.value_counts().to_dict(),
           "countries_in_unseen": int(test[test.subset == "unseen"].country.nunique()),
           "min_unseen_per_country": int(test[test.subset == "unseen"].country.value_counts().min()),
           "models": {}}
    for f in sorted(PREDS.glob("*__test.npz")):
        name = f.name.replace("__test.npz", "")
        if "randomsplit" in name:
            continue
        z = np.load(f)
        t = test.loc[z["ids"].astype(str)].copy()
        assert (t.label.values == z["y"]).all()
        t["ok"] = z["probs"].argmax(1) == z["y"]
        res = {"all_raw_acc": float(t.ok.mean()), "all_std_acc": float(std_acc(t))}
        for sub in ["unseen", "seen"]:
            s = t[t.subset == sub]
            pt, lo, hi = cluster_bootstrap_std_acc(s.ok.values, s.country.values, s.creator_id.values)
            res[f"{sub}_std_acc"], res[f"{sub}_ci"] = pt, [lo, hi]
            res[f"{sub}_raw_acc"] = float(s.ok.mean())
        res["drop_all_to_unseen"] = res["all_std_acc"] - res["unseen_std_acc"]
        out["models"][name] = res
        print(f"{name:22s} all {res['all_std_acc']:.3f} | unseen {res['unseen_std_acc']:.3f} "
              f"[{res['unseen_ci'][0]:.3f},{res['unseen_ci'][1]:.3f}] | seen {res['seen_std_acc']:.3f}", flush=True)
    dst = ROOT / "results/analysis/e1_unseen_photographer.json"
    dst.write_text(json.dumps(out, indent=2))
    print(json.dumps(out["counts"]), out["min_unseen_per_country"])


if __name__ == "__main__":
    main()
