"""E5 (revised 2026-11-30): which open backbone should Problem 1 move to?

Candidates (strongest open encoders with geolocation evidence as of late 2026):
  dinov3_l16_256    timm vit_large_patch16_dinov3.lvd1689m at 256 px, its pre-training size (CLS + mean patch token)
  siglip2_so400m_256 timm vit_so400m_patch16_siglip_256.v2_webli at 256 px (attention-pooled embedding)
  streetclip_336    geolocal/StreetCLIP (CLIP ViT-L/14-336 tuned on Street View; pooled CLS)
  clip_l14_224      reference: already extracted on all rows by x05_backbone_features.py
Input caveat: the stored photos are 256 px on the short side, so DINOv3 and SigLIP 2 run at 256 (their native sizes
for this input) and StreetCLIP (336) sees upsampled images; this screen compares backbones at the resolution we have. A real high-resolution model needs the 512 px
originals (fine-tune on the 5070 Ti).
Rows (revised again 16:47 for speed, before any DINOv3/SigLIP/StreetCLIP result): 150 train and 50 val photos per
country and up to 100 unseen-creator test photos per country (seed 0). Because fewer training rows lower a linear probe,
clip_l14_224 is probed both on these rows and on the full train/val; the gap is reported as the small-train penalty.
Probe: standardised features, converged multinomial logistic regression (sklearn lbfgs), C chosen on val, test once
(the AdamW probe of p1_20 is kept only for the full-train CLIP-L reference, where it takes ~1,000 steps).
Report: unseen-creator test, country-standardised accuracy with photographer-cluster bootstrap, next to the
fine-tuned CLIP ViT-B/16 (58.6%). Decision rule (fixed before results): if a frozen probe reaches >= 56% (within
~3 pt of the fine-tuned B/16), fine-tuning it at higher resolution is expected to beat the current model and is run
on the RTX 5070 Ti.
Usage: x05c_strong_backbones.py extract [names...] | probe
Output: data/osv50/features/e5c_<name>.npy (+ e5c_rows.npy), results/analysis/e5c_backbones.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from device import get_device
from x01_unseen_photographer import ROOT, load_meta

DATA = ROOT / "data/osv50"
FEAT = DATA / "features"
IMNET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
CLIPN = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
DT = torch.bfloat16  # fp16 overflowed in DINOv3 (all-NaN features); bf16 keeps the fp32 range
HALF = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
MODELS = {
    "dinov3_l16_256": ("timm", "vit_large_patch16_dinov3.lvd1689m", 256, IMNET),
    "siglip2_so400m_256": ("timm", "vit_so400m_patch16_siglip_256.v2_webli", 256, HALF),
    "streetclip_336": ("hf_clip", "geolocal/StreetCLIP", 336, CLIPN),
    # same architecture and input size as StreetCLIP without the geolocation training (review E5c-5)
    "clip_l14_336": ("hf_clip", "openai/clip-vit-large-patch14-336", 336, CLIPN),
}


def rows():
    df, test, _ = load_meta()
    idx = df.reset_index()
    g = lambda d, **k: d.groupby("country", group_keys=False).sample(random_state=0, **k).index.values
    unseen = idx.split.eq("test") & idx.id.map(test.subset).eq("unseen")
    cap = lambda d, n: d.groupby("country", group_keys=False).apply(
        lambda x: x.sample(min(n, len(x)), random_state=0)).index.values
    keep = np.sort(np.concatenate([g(idx[idx.split == "train"], n=150), g(idx[idx.split == "val"], n=50),
                                   cap(idx[unseen], 100)]))
    return idx, keep


class Images(Dataset):
    def __init__(self, paths, tf):
        self.paths, self.tf = list(paths), tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(DATA / self.paths[i]).convert("RGB"))


def load(kind, hub, dev):
    if kind == "timm":
        import timm
        m = timm.create_model(hub, pretrained=True, num_classes=0).to(dev).to(DT).eval()
        if "dinov3" in hub:
            def f(x):
                t = m.forward_features(x)
                n = getattr(m, "num_prefix_tokens", 1)
                return torch.cat([t[:, 0], t[:, n:].mean(1)], 1)
            return f
        return lambda x: m(x)  # num_classes=0 -> pooled pre-logits embedding
    from transformers import CLIPVisionModel
    m = CLIPVisionModel.from_pretrained(hub).to(dev).to(DT).eval()
    return lambda x: m(pixel_values=x).pooler_output


def extract(names):
    dev = get_device()
    idx, keep = rows()
    np.save(FEAT / "e5c_rows.npy", keep)
    paths = idx.path.values[keep]
    for name in names or MODELS:
        out = FEAT / f"e5c_{name}.npy"
        if out.exists():
            continue
        kind, hub, size, (mean, std) = MODELS[name]
        f = load(kind, hub, dev)
        tf = T.Compose([T.Resize(size, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(size),
                        T.ToTensor(), T.Normalize(mean, std)])
        parts = FEAT / "_parts"; parts.mkdir(parents=True, exist_ok=True)
        t0, step = time.time(), 10_000
        with torch.no_grad():  # pre-flight: 64 images must give finite features before a long run
            x0 = torch.stack([tf(Image.open(DATA / q).convert("RGB")) for q in paths[:64]])
            assert torch.isfinite(f(x0.to(dev, DT)).float()).all(), f"{name}: non-finite features in pre-flight"
            for k, s in enumerate(range(0, len(paths), step)):
                part = parts / f"e5c_{name}_{k:02d}.npy"
                if part.exists():
                    continue
                dl = DataLoader(Images(paths[s:s + step], tf), batch_size=32, num_workers=0)  # worker processes hung under -I on macOS
                np.save(part, np.concatenate([f(x.to(dev, DT)).float().cpu().numpy() for x in dl]).astype(np.float16))
                print(f"{name}: {min(s + step, len(paths))}/{len(paths)} ({time.time() - t0:.0f}s)", flush=True)
        a = np.concatenate([np.load(parts / f"e5c_{name}_{k:02d}.npy") for k in range(-(-len(paths) // step))])
        assert a.shape[0] == len(paths) and np.isfinite(a).all()
        np.save(out, a)
        print(f"{name}: saved {a.shape} in {(time.time() - t0) / 60:.1f} min", flush=True)
        del f
        if dev.type == "mps":
            torch.mps.empty_cache()


def probe():
    import p1_20_frozen_models as fm
    from stats import cluster_bootstrap_mean, cluster_bootstrap_std_acc
    fm.DEV = get_device().type
    df, test, _ = load_meta()
    idx, keep = rows()
    sub = idx.iloc[keep]
    y = sub.label.values
    sets = {s: np.flatnonzero(sub.split.values == s) for s in ["train", "val", "test"]}
    tmeta = test.loc[sub.id.values[sets["test"]]]
    unseen = (tmeta.subset == "unseen").values
    feats = {n: np.load(FEAT / f"e5c_{n}.npy") for n in MODELS if (FEAT / f"e5c_{n}.npy").exists()}
    full = np.load(FEAT / "clip_l14_224.npy", mmap_mode="r")
    feats["clip_l14_224"] = full[keep]
    out, oks = {"n_train": len(sets["train"]), "finetuned_clip_b16_reference_unseen_std_acc": 0.586}, {}
    for name, X in feats.items():
        # Converged probe (review E5c): with 7,500 train rows the AdamW probe ran only ~80 steps. Standardised
        # features, multinomial logistic regression (lbfgs), C chosen on val, test once.
        X = np.asarray(X, dtype=np.float32)
        sc = StandardScaler().fit(X[sets["train"]]); Z = sc.transform(X)
        best = None
        for C in [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 1.0]:
            lr = LogisticRegression(C=C, max_iter=3000).fit(Z[sets["train"]], y[sets["train"]])
            acc = float(lr.score(Z[sets["val"]], y[sets["val"]]))
            best = (acc, C, lr) if best is None or acc > best[0] else best
        ok = best[2].predict(Z[sets["test"]]) == y[sets["test"]]
        s, lo, hi = cluster_bootstrap_std_acc(ok[unseen], tmeta.country.values[unseen], tmeta.creator_id.values[unseen])
        out[name] = {"dim": int(X.shape[1]), "C": best[1], "val_acc": best[0], "unseen_std_acc": s, "ci": [lo, hi]}
        oks[name] = ok
        print(name, out[name], flush=True)
    # small-train penalty, measured on CLIP-L: full train/val vs the reduced rows, same test rows
    Xf = torch.as_tensor(np.asarray(full, dtype=np.float32), device=fm.DEV)
    tr_f, va_f = np.flatnonzero(idx.split.values == "train"), np.flatnonzero(idx.split.values == "val")
    te_f = keep[sets["test"]]
    yf = idx.label.values
    pv, pt = fm.linear_probe(Xf[tr_f], yf[tr_f], [Xf[va_f], Xf[te_f]], 10.0)  # AdamW probe is adequate at 105k rows; wd 10 as chosen there
    okf = pt.argmax(1) == yf[te_f]
    s, lo, hi = cluster_bootstrap_std_acc(okf[unseen], tmeta.country.values[unseen], tmeta.creator_id.values[unseen])
    out["clip_l14_224_full_train"] = {"unseen_std_acc": s, "ci": [lo, hi],
                                     "small_train_penalty": s - out["clip_l14_224"]["unseen_std_acc"]}
    print("clip_l14_224_full_train", out["clip_l14_224_full_train"], flush=True)
    z = np.load(ROOT / "results/problem1/preds/clip_b16_finetune__test.npz", allow_pickle=True)
    pos = pd.Series(np.arange(len(z["ids"])), index=z["ids"].astype(str))
    zi = pos.loc[sub.id.values[sets["test"]].astype(str)].values
    oks["clip_b16_finetuned_full_train"] = z["probs"][zi].argmax(1) == z["y"][zi]
    s, lo, hi = cluster_bootstrap_std_acc(oks["clip_b16_finetuned_full_train"][unseen], tmeta.country.values[unseen],
                                         tmeta.creator_id.values[unseen])
    out["clip_b16_finetuned_full_train_same_rows"] = {"unseen_std_acc": s, "ci": [lo, hi]}
    names = list(oks)
    for a in names:
        for b in names:
            if a < b:
                d = oks[a][unseen].astype(float) - oks[b][unseen].astype(float)
                pt_, lo, hi, p = cluster_bootstrap_mean(d, tmeta.creator_id.values[unseen])
                out[f"diff_{a}_minus_{b}"] = {"raw_acc_diff": pt_, "ci": [lo, hi], "p": p}
    (ROOT / "results/analysis/e5c_backbones.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    extract(sys.argv[2:]) if sys.argv[1] == "extract" else probe()
