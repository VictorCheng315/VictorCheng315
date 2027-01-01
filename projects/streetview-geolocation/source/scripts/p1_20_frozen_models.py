"""Problem 1, stages 1-2: models on frozen features (no backbone training).

Stage 1 "no training"
  clip_zeroshot   CLIP text prompts ("a street view photo taken in {country}."), 8 templates averaged
  clip_knn        k-nearest neighbours on CLIP image embeddings (cosine)
  resnet50_knn    k-nearest neighbours on ResNet-50 features (cosine) - ResNet has no text side,
                  so for it "no training" has to mean nearest neighbours
Stage 2 "train only the last layer"
  clip_linear     logistic regression on CLIP pooled features (768-d)
  resnet50_linear logistic regression on ResNet-50 features (2048-d)

Hyper-parameters (k, weight decay) are chosen on VAL; TEST is scored once with the chosen value.
Usage: python scripts/p1_20_frozen_models.py [--split split|split_random]
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
import torch.nn.functional as F

from p1_common import FEATS, RESULTS, country_centroids, evaluate, load_meta, save_predictions

DEV = "cuda"
N_CLASSES = 50


def knn_probs(train_x, train_y, query_x, k, tau=0.07, chunk=4096):
    """Similarity-weighted vote of the k nearest training photos (features already L2-normalised)."""
    out = []
    ty = torch.as_tensor(train_y, device=DEV)
    for s in range(0, len(query_x), chunk):
        sims = query_x[s:s + chunk] @ train_x.T
        v, i = sims.topk(k, dim=1)
        w = torch.exp(v / tau)
        p = torch.zeros(len(v), N_CLASSES, device=DEV).scatter_add_(1, ty[i], w)
        out.append(p / p.sum(1, keepdim=True))
    return torch.cat(out).cpu().numpy()


def linear_probe(xtr, ytr, xev_list, wd, epochs=40, bs=4096, lr=2e-3):
    """Multinomial logistic regression trained with AdamW on standardised features."""
    mu, sd = xtr.mean(0, keepdim=True), xtr.std(0, keepdim=True) + 1e-6
    xtr = (xtr - mu) / sd
    torch.manual_seed(0)                       # same init every call -> tuning run == final run
    model = torch.nn.Linear(xtr.shape[1], N_CLASSES).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * int(np.ceil(len(xtr) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    y = torch.as_tensor(ytr, device=DEV)
    g = torch.Generator(device=DEV).manual_seed(0)
    for _ in range(epochs):
        perm = torch.randperm(len(xtr), device=DEV, generator=g)
        for s in range(0, len(xtr), bs):
            b = perm[s:s + bs]
            loss = F.cross_entropy(model(xtr[b]), y[b])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        return [F.softmax(model((x - mu) / sd), 1).cpu().numpy() for x in xev_list]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="split", choices=["split", "split_random"])
    args = ap.parse_args()
    tag = "" if args.split == "split" else "__randomsplit"

    df = load_meta()
    cent = country_centroids(df, args.split)
    sets = {s: np.where(df[args.split].values == s)[0] for s in ["train", "val", "test"]}
    y = df["label"].values
    geo = lambda s: (df["latitude"].values[sets[s]], df["longitude"].values[sets[s]])
    load = lambda name: torch.as_tensor(np.load(FEATS / f"{name}.npy").astype(np.float32), device=DEV)

    results, tuning = {}, []

    def record(name, probs_val, probs_test, chosen):
        for s, p in [("val", probs_val), ("test", probs_test)]:
            save_predictions(name + tag, s, df["id"].values[sets[s]], p, y[sets[s]])
        results[name] = {"chosen": chosen,
                         "val": evaluate(probs_val, y[sets["val"]], *geo("val"), cent),
                         "test": evaluate(probs_test, y[sets["test"]], *geo("test"), cent)}
        print(f"  {name:16s} {chosen}  val acc {results[name]['val']['accuracy']:.3f}  "
              f"test acc {results[name]['test']['accuracy']:.3f}  top5 {results[name]['test']['top5_accuracy']:.3f}  "
              f"median km {results[name]['test']['median_km']:.0f}", flush=True)

    # ---- CLIP zero-shot -------------------------------------------------------------
    clip = load("clip_b16")
    text = np.load(FEATS / "clip_b16_text.npy")                         # (T, 50, 512)
    if args.split == "split":
        for t_i, tpl in enumerate((FEATS / "clip_b16_templates.txt").read_text().splitlines()):
            w = torch.as_tensor(text[t_i], device=DEV)
            acc = ((clip[sets["val"]] @ w.T).argmax(1).cpu().numpy() == y[sets["val"]]).mean()
            tuning.append({"model": "clip_zeroshot", "param": f"template: {tpl}", "val_accuracy": float(acc)})
    w = F.normalize(torch.as_tensor(text.mean(0), device=DEV), dim=-1)
    zs = lambda s: F.softmax(100.0 * clip[sets[s]] @ w.T, 1).cpu().numpy()
    record("clip_zeroshot", zs("val"), zs("test"), "8-template ensemble")

    # ---- kNN ------------------------------------------------------------------------
    for name, feat in [("clip_knn", clip), ("resnet50_knn", F.normalize(load("resnet50"), dim=-1))]:
        best = None
        for k in [1, 5, 10, 20, 50, 100, 200, 500, 1000]:
            p = knn_probs(feat[sets["train"]], y[sets["train"]], feat[sets["val"]], k)
            acc = (p.argmax(1) == y[sets["val"]]).mean()
            tuning.append({"model": name, "param": f"k={k}", "val_accuracy": float(acc)})
            if best is None or acc > best[1]:
                best = (k, acc, p)
        k = best[0]
        record(name, best[2], knn_probs(feat[sets["train"]], y[sets["train"]], feat[sets["test"]], k), f"k={k}")

    # ---- linear probes --------------------------------------------------------------
    for name, fname in [("clip_linear", "clip_b16_pre"), ("resnet50_linear", "resnet50")]:
        feat = load(fname)
        best = None
        for wd in [1e-3, 1e-2, 1e-1, 1.0, 3.0, 10.0, 30.0]:
            t = time.time()
            (p,) = linear_probe(feat[sets["train"]], y[sets["train"]], [feat[sets["val"]]], wd)
            acc = (p.argmax(1) == y[sets["val"]]).mean()
            tuning.append({"model": name, "param": f"weight_decay={wd}", "val_accuracy": float(acc)})
            print(f"    {name} wd={wd}: val acc {acc:.3f} ({time.time() - t:.0f}s)", flush=True)
            if best is None or acc > best[1]:
                best = (wd, acc)
        pv, pt = linear_probe(feat[sets["train"]], y[sets["train"]], [feat[sets["val"]], feat[sets["test"]]], best[0])
        record(name, pv, pt, f"weight_decay={best[0]}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"metrics_frozen{tag}.json").write_text(json.dumps(results, indent=2))
    if tuning:
        import pandas as pd
        pd.DataFrame(tuning).to_csv(RESULTS / f"tuning_frozen{tag}.csv", index=False)
    print("saved", RESULTS / f"metrics_frozen{tag}.json")


if __name__ == "__main__":
    main()
