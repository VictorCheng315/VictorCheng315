"""E15 (issue #22): is the best country model also a better fake detector?

Same recipe as the CLIP + LR detector (p2_50_detectors), with the image embedding of the fine-tuned StreetCLIP
(Problem 1 champion; vision tower + projection, L2-normalised) instead of the pretrained CLIP ViT-B/16:
standardise on TRAIN, logistic regression with C chosen on VAL ROC-AUC, threshold frozen at 1% / 5% FPR on VAL real
photos (p2_eval.thresholds), then the same evaluation as every other detector (p2_eval.evaluate, photographer-cluster
bootstrap). Pre-registered in analysis/PREREG.md (E15) before this was run.

Input view: Problem 2 images are 256 x 256, so StreetCLIP sees them upsampled to 336 (as in E14).
Sets: seen generator (SDXL-Turbo easy / hard), unseen Kandinsky 2.2, GPT-Image (downscaled and native 512 crop),
FLUX.2 (31), false alarms on Street View reals and on JPEG q50 test reals (E11 images).
Precision at 1% / 10% prevalence uses the worst real-photo FPR across sources, as in x13_p2_summary.
Output: data/p2/features/streetclip_ft*.npy (cache), results/analysis/e15_streetclip_detector.json
"""
import json
import os
import sys
from pathlib import Path

os.environ["P1_MODEL"] = "streetclip"  # before importing p1_model
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_model import NORM, VIEW, load_classifier
from p2_eval import evaluate, p2_table
from x01_unseen_photographer import ROOT

P2 = ROOT / "data/p2"
A = P2 / "analysis"
FEAT = P2 / "features"
NAME = "streetclip_linear"


@torch.no_grad()
def embed(model, dev, paths, cache, chunk=32):  # 32 keeps ViT-L/336 attention under ~1 GB on a 16 GB Mac
    if cache.exists():
        return np.load(cache)
    out = []
    for s in range(0, len(paths), chunk):
        x = torch.stack([NORM(VIEW(Image.open(p).convert("RGB"))) for p in paths[s:s + chunk]]).to(dev)
        out.append(F.normalize(model.proj(model.vision(pixel_values=x).pooler_output), dim=-1).float().cpu().numpy())
        if s % (chunk * 80) == 0:
            print(f"  {cache.name}: {s + len(out[-1])}/{len(paths)}", flush=True)
    a = np.concatenate(out).astype(np.float32)
    assert np.isfinite(a).all()
    np.save(cache, a)
    return a


def prec(p, tpr, fpr):
    return p * tpr / (p * tpr + (1 - p) * fpr) if (tpr + fpr) > 0 else 0.0


def main():
    model, dev = load_classifier(True)
    ds = p2_table()
    X = embed(model, dev, [P2 / p for p in ds.path], FEAT / "streetclip_ft.npy")
    tr, va = (ds.split == "train").values, (ds.split == "val").values
    sc = StandardScaler().fit(X[tr])
    best = None
    for C in [1e-4, 1e-3, 1e-2, 1e-1, 1, 10]:
        m = LogisticRegression(C=C, max_iter=5000).fit(sc.transform(X[tr]), ds.label[tr])
        auc = roc_auc_score(ds.label[va], m.predict_proba(sc.transform(X[va]))[:, 1])
        print(f"C={C}: val AUC {auc:.4f}", flush=True)
        best = (C, auc, m) if best is None or auc > best[1] else best
    C, val_auc, m = best
    score = lambda Z: m.predict_proba(sc.transform(Z))[:, 1]
    ds[NAME] = score(X)
    val_real = ds[(ds.split == "val") & (ds.kind == "real")]
    te_real = ds[(ds.split == "test") & (ds.kind == "real")]
    out = {"C": C, "val_auc": val_auc, "tpr": {}, "fpr": {}}
    for k, name in [("easy", "sdxl_easy_seen"), ("hard", "sdxl_hard_seen"), ("heldout", "kandinsky")]:
        out[name] = evaluate(te_real, ds[(ds.split == "test") & (ds.kind == k)], val_real, NAME, n=1000)
    pr = pd.read_csv(ROOT / "analysis/e9_prompts_250.csv")
    for g in ["gpt_image", "gpt_image_native512", "flux2_klein4b"]:
        p = pr[[(A / "images" / g / f"{x}.jpg").exists() for x in pr.pid]]
        Z = embed(model, dev, [A / "images" / g / f"{x}.jpg" for x in p.pid], FEAT / f"streetclip_ft_{g}.npy")
        out[g] = evaluate(te_real, pd.DataFrame({NAME: score(Z), "cluster": p.pid.values}), val_real, NAME, n=1000)
    thr = out["kandinsky"]["thresholds"]
    g = pd.read_csv(A / "images" / "gsv_meta.csv")
    s_gsv = score(embed(model, dev, [A / "images" / "gsv" / f"{x}.jpg" for x in g.gid], FEAT / "streetclip_ft_gsv.npy"))
    jp = [A / "robust" / "jpeg50" / f"{i}.jpg" for i in te_real.id]
    s_jpg = score(embed(model, dev, jp, FEAT / "streetclip_ft_jpeg50_real.npy"))
    for f in ["0.01", "0.05"]:
        t = thr[float(f)] if float(f) in thr else thr[f]
        out["fpr"][f] = {"osv_test": float((te_real[NAME].values >= t).mean()), "street_view": float((s_gsv >= t).mean()),
                         "osv_jpeg50": float((s_jpg >= t).mean())}
    worst = max(out["fpr"]["0.01"].values())
    out["worst_real_fpr@0.01"] = worst
    for name in ["kandinsky", "gpt_image", "gpt_image_native512", "flux2_klein4b"]:
        t = out[name]["tpr@0.01"]
        out["tpr"][name] = t
        out[name]["precision_worst_fpr"] = {"p1%": prec(0.01, t, worst), "p10%": prec(0.10, t, worst)}
    for k in ["sdxl_easy_seen", "sdxl_hard_seen", "kandinsky", "gpt_image", "gpt_image_native512", "flux2_klein4b"]:
        print(f"{k:22s} AUC {out[k]['auc']:.3f}  TPR@1% {out[k]['tpr@0.01']:.3f} {[round(v, 3) for v in out[k]['tpr@0.01_ci']]}",
              flush=True)
    print("FPR@1%", out["fpr"]["0.01"], flush=True)
    (ROOT / "results/analysis/e15_streetclip_detector.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
