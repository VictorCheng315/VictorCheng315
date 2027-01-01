"""E4: mirror test (analysis/DESIGN.md E4, pre-registered in analysis/PREREG.md).

m(x) = probability mass the fine-tuned CLIP puts on the 10 left-driving countries (our LEFT_HAND list).
net(x) = [m(flip x) - m(x)] - [m(ctrl x) - m(x)], where ctrl is a non-mirror perturbation (rotation + crop) whose
accuracy drop is matched to the flip's on VALIDATION (pilot). D = mean net over left-driving photos - mean net over
right-driving photos; photographer-cluster bootstrap within each group.
Strata (secondary): images without detected scene text (EasyOCR detector); ego vehicle mean-filled in all versions.
Stages: --stage pilot (val: choose ctrl) | --stage test
Output: results/analysis/e4_mirror_pilot<suffix>.json, results/analysis/e4_mirror<suffix>.json (suffix from P1_MODEL;
the pilot is re-run per model because the matched control depends on the model)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torchvision.transforms.functional as TF
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_common import COUNTRIES, LEFT_HAND
from p1_model import LEFT_IDX, VIEW, image_path, load_classifier, log_probs, out_suffix, to_view
from x01_unseen_photographer import ROOT, load_meta

GRID = [(a, s) for a in (2, 4, 6, 8, 12) for s in (1.0, 0.9, 0.8, 0.7)]


def ctrl(view, angle, scale, rng):
    sgn = float(rng.choice([-1, 1]))
    v = TF.rotate(view, sgn * float(angle), interpolation=TF.InterpolationMode.BILINEAR)
    if scale < 1:
        n = v.size[0]  # 224 or 336, depending on P1_MODEL
        c = int(n * scale)
        x0, y0 = rng.integers(0, n - c + 1, 2)
        v = v.crop((x0, y0, x0 + c, y0 + c)).resize((n, n), Image.BICUBIC)
    return v


def run(model, dev, frame, angle=None, scale=None, ego=None):
    """Returns dict of log-prob arrays for orig, flip (and ctrl) views. ego: optional {id: bool mask} to mean-fill."""
    rng = np.random.default_rng(0)
    views = []
    for i, r in frame.iterrows():
        v = VIEW(Image.open(image_path(r.path)).convert("RGB"))
        if ego is not None and i in ego:
            a = np.asarray(v).copy(); a[to_view(ego[i])] = a.reshape(-1, 3).mean(0).astype(np.uint8); v = Image.fromarray(a)
        views.append(v)
    out = {"orig": log_probs(model, dev, views), "flip": log_probs(model, dev, [ImageOps.mirror(v) for v in views])}
    if angle is not None:
        out["ctrl"] = log_probs(model, dev, [ctrl(v, angle, scale, rng) for v in views])
    return out


def left_mass(lp):
    return np.exp(lp[:, LEFT_IDX]).sum(1)


def pilot():
    df, _, _ = load_meta()
    val = df[df.split == "val"].sample(4500, random_state=0)
    model, dev = load_classifier()
    y = val.label.values
    base = run(model, dev, val)
    acc = lambda lp: float((lp.argmax(1) == y).mean())
    a0, af = acc(base["orig"]), acc(base["flip"])
    rows = []
    for angle, scale in GRID:
        rng = np.random.default_rng(0)
        views = [ctrl(VIEW(Image.open(image_path(p)).convert("RGB")), angle, scale, rng) for p in val.path]
        rows.append({"angle": angle, "scale": scale, "acc": acc(log_probs(model, dev, views))})
        print(rows[-1], flush=True)
    target = a0 - af
    best = min(rows, key=lambda r: abs((a0 - r["acc"]) - target))
    res = {"n_val": len(val), "acc_orig": a0, "acc_flip": af, "flip_drop": target, "grid": rows, "chosen": best,
           "matched_within_1pt": abs((a0 - best["acc"]) - target) <= 0.01}
    (ROOT / f"results/analysis/e4_mirror_pilot{out_suffix()}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "grid"}))


def group_diff(net, is_left, clusters, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"v": net, "L": is_left, "c": clusters})
    stats = []
    parts = {}
    for L in (True, False):
        g = d[d.L == L].groupby("c").v.agg(["sum", "size"])
        parts[L] = (g["sum"].values, g["size"].values)
    point = parts[True][0].sum() / parts[True][1].sum() - parts[False][0].sum() / parts[False][1].sum()
    for _ in range(n):
        m = []
        for L in (True, False):
            s, k = parts[L]; i = rng.integers(0, len(s), len(s)); m.append(s[i].sum() / k[i].sum())
        stats.append(m[0] - m[1])
    lo, hi = np.percentile(stats, [2.5, 97.5])
    p = 2 * min(np.mean(np.array(stats) >= 0), np.mean(np.array(stats) <= 0))
    return float(point), float(lo), float(hi), float(min(p, 1.0))


def test_stage():
    pil = json.loads((ROOT / f"results/analysis/e4_mirror_pilot{out_suffix()}.json").read_text())["chosen"]
    _, test, _ = load_meta()
    model, dev = load_classifier()
    lp = run(model, dev, test, pil["angle"], pil["scale"])
    is_left = test.country.isin(LEFT_HAND).values
    m = {k: left_mass(v) for k, v in lp.items()}
    net = (m["flip"] - m["orig"]) - (m["ctrl"] - m["orig"])
    y = test.label.values
    out = {"control": pil, "n": len(test), "n_left": int(is_left.sum()),
           "acc": {k: float((v.argmax(1) == y).mean()) for k, v in lp.items()},
           "acc_left": {k: float((v.argmax(1) == y)[is_left].mean()) for k, v in lp.items()},
           "acc_right": {k: float((v.argmax(1) == y)[~is_left].mean()) for k, v in lp.items()},
           "mean_left_mass": {g: {k: float(v[sel].mean()) for k, v in m.items()}
                              for g, sel in [("left_photos", is_left), ("right_photos", ~is_left)]}}
    out["D"] = group_diff(net, is_left, test.creator_id.values)
    out["D_raw_no_control"] = group_diff(m["flip"] - m["orig"], is_left, test.creator_id.values)
    pred_o, pred_f = lp["orig"].argmax(1), lp["flip"].argmax(1)
    L = np.isin(np.arange(50), LEFT_IDX)
    out["switch_to_opposite_side"] = {
        "left_photos_pred_left_then_right": float(((L[pred_o]) & (~L[pred_f]))[is_left].mean()),
        "right_photos_pred_right_then_left": float(((~L[pred_o]) & (L[pred_f]))[~is_left].mean())}
    per = {}
    for c in sorted(LEFT_HAND):
        s = test.country.values == c
        per[c] = {"acc_orig": float((pred_o == y)[s].mean()), "acc_flip": float((pred_f == y)[s].mean()),
                  "left_mass_orig": float(m["orig"][s].mean()), "left_mass_flip": float(m["flip"][s].mean())}
    out["per_left_country"] = per
    np.savez_compressed(ROOT / f"results/analysis/e4_mirror_scores{out_suffix()}.npz", ids=test.index.values.astype(str),
                        **{f"m_{k}": v for k, v in m.items()}, pred_orig=pred_o, pred_flip=pred_f)
    (ROOT / f"results/analysis/e4_mirror{out_suffix()}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ["acc", "D", "D_raw_no_control", "switch_to_opposite_side"]}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=["pilot", "test"])
    a = ap.parse_args()
    pilot() if a.stage == "pilot" else test_stage()
