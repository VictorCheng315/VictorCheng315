"""Recompute every headline metric from the saved per-image predictions and compare with the stored numbers.

Problem 1: results/problem1/preds/<model>__{val,test}.npz  vs  results/problem1/metrics_*.json
Problem 2: data/p2/meta/preds_<detector>.csv              vs  results/problem2/headline.json
Exits non-zero on any mismatch, misaligned row, or split leak. Run with `make verify`.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
P1 = ROOT / "results" / "problem1"
TOL = 1e-3
failures = []


def check(name, got, want, tol=TOL):
    ok = abs(got - want) <= tol
    print(f"  {'ok ' if ok else 'BAD'} {name}: recomputed {got:.4f}, stored {want:.4f}")
    if not ok:
        failures.append(name)


def problem1():
    print("Problem 1")
    idx = pd.read_csv(ROOT / "data/osv50/meta/index.csv", dtype={"id": str})
    spl = pd.read_csv(ROOT / "data/osv50/meta/splits.csv", dtype={"id": str})
    df = idx.merge(spl[["id", "split", "split_random"]], on="id").set_index("id")
    countries = sorted(df.country.unique())
    df["label"] = df.country.map({c: i for i, c in enumerate(countries)})
    stored = {}
    for f in ["metrics_frozen.json", "metrics_clip_b16_finetune.json", "metrics_resnet50_finetune.json"]:
        stored.update(json.loads((P1 / f).read_text()))
    stored_random = json.loads((P1 / "metrics_frozen__randomsplit.json").read_text())
    for f in sorted((P1 / "preds").glob("*__test.npz")):
        model = f.name.replace("__test.npz", "")
        random = model.endswith("__randomsplit")
        key, col = model.replace("__randomsplit", ""), ("split_random" if random else "split")
        ref = (stored_random if random else stored).get(key) or (stored_random if random else stored).get(model)
        for split in ["val", "test"]:
            z = np.load(P1 / "preds" / f"{model}__{split}.npz")
            ids, p, y = z["ids"].astype(str), z["probs"], z["y"]
            sub = df.loc[ids]
            if len(set(ids)) != len(ids) or not (sub.label.values == y).all() or not (sub[col] == split).all():
                failures.append(f"{model}/{split} alignment")
                print(f"  BAD {model}/{split}: ids, labels or split membership do not match the metadata")
                continue
            pred = p.argmax(1)
            check(f"{model} {split} accuracy", (pred == y).mean(), ref[split]["accuracy"])
            if split == "test":
                top5 = (np.argsort(-p, 1)[:, :5] == y[:, None]).any(1).mean()
                check(f"{model} test top-5", top5, ref[split]["top5_accuracy"], tol=2e-3)  # float ties
                check(f"{model} test macro-F1", f1_score(y, pred, average="macro"), ref[split]["macro_f1"])
                auc = roc_auc_score(y, p / p.sum(1, keepdims=True), multi_class="ovr", labels=np.arange(50))
                check(f"{model} test macro AUC", auc, ref[split]["macro_auc_ovr"])


def problem2():
    print("Problem 2")
    meta = ROOT / "data/p2/meta"
    want = json.loads((ROOT / "results/problem2/headline.json").read_text())
    thr = {**json.loads((ROOT / "results/problem2/metrics_frozen.json").read_text()),
           **json.loads((ROOT / "results/problem2/metrics_resnet50_finetune.json").read_text())}
    for det, ref in want.items():
        d = pd.read_csv(meta / f"preds_{det}.csv")
        te = d[d.split == "test"]
        known = te[te.kind != "heldout"]
        held = te[te.kind.isin(["real", "heldout"])]
        t = thr[det]["threshold"]
        check(f"{det} test AUC", roc_auc_score(known.label, known.p_fake), ref["test_auc"])
        check(f"{det} test accuracy", ((known.p_fake >= t) == known.label).mean(), ref["test_acc"])
        check(f"{det} held-out AUC", roc_auc_score(held.label, held.p_fake), ref["heldout_auc"])
        check(f"{det} held-out caught", (te[te.kind == "heldout"].p_fake >= t).mean(), ref["heldout_caught"])


if __name__ == "__main__":
    problem1()
    problem2()
    if failures:
        print(f"\nFAILED: {len(failures)} mismatches: {failures}")
        sys.exit(1)
    print("\nAll headline metrics reproduce.")
