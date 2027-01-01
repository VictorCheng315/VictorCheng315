"""E8: camera-source control — real street photos NOT from OSV-5M (Google Street View panoramas,
stochastic/random_streetview_images_pano_v0.0.2, MIT licence), through the identical Problem-2 chain.

Each panorama (~3030x561) is three stitched ~1010-px tiles; we take the central tile's centred 561x561 square (no
seam), resize to 512 and apply the same chain as the generated images (q75 -> DCT halve -> q90 -> centre 256 ->
random q75-95). Only countries among our 50; at most 15 panoramas per country, seed 0.
Also used for a Problem-1 out-of-domain check (country accuracy of the fine-tuned CLIP on Google Street View).
Stages: --stage prepare (CPU) | --stage score (detectors + country model)
Output: results/analysis/e8_camera_source.json
"""
import argparse
import glob
import hashlib
import importlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_common import COUNTRIES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "p2" / "analysis" / "images" / "gsv"
PARQ = sorted(glob.glob(str(Path.home() / ".cache/huggingface/hub/datasets--stochastic--random_streetview_images_pano_v0.0.2/snapshots/*/data/*.parquet")))


def prepare():
    fmt = importlib.import_module("p2_30_format")
    d = pd.concat([pd.read_parquet(p) for p in PARQ], ignore_index=True)
    d = d[d.country_iso_alpha2.isin(COUNTRIES)].copy()
    d["gid"] = [f"gsv_{i:05d}" for i in d.index]
    d = d.sample(frac=1, random_state=0).groupby("country_iso_alpha2").head(15)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in d.itertuples():
        im = Image.open(io.BytesIO(r.image["bytes"])).convert("RGB")
        w, h = im.size
        tile = w / 3
        cx = int(tile * 1.5)
        sq = im.crop((cx - h // 2, 0, cx - h // 2 + h, h)).resize((512, 512), Image.LANCZOS)
        out = fmt.osv_chain(sq).convert("RGB")
        s = min(out.size); l, t = (out.width - s) // 2, (out.height - s) // 2
        out = out.crop((l, t, l + s, t + s)).resize((256, 256), Image.LANCZOS) if out.size != (256, 256) else out
        q = 75 + int(hashlib.md5(r.gid.encode()).hexdigest(), 16) % 21
        out.save(OUT / f"{r.gid}.jpg", "JPEG", quality=q)
        rows.append({"gid": r.gid, "country": r.country_iso_alpha2, "lat": float(r.latitude), "lon": float(r.longitude),
                     "w": w, "h": h})
    meta = pd.DataFrame(rows)
    meta.to_csv(OUT.parent / "gsv_meta.csv", index=False)
    print(len(meta), "images,", meta.country.nunique(), "countries; panorama sizes", meta[["w", "h"]].drop_duplicates().head().values.tolist())


def score():
    from p1_model import VIEW, load_classifier, log_probs
    from p2_eval import DETECTORS, evaluate, p2_table
    from p2_score import Detectors
    meta = pd.read_csv(OUT.parent / "gsv_meta.csv")
    paths = [OUT / f"{g}.jpg" for g in meta.gid]
    sc = Detectors().score_paths(paths)
    sc["cluster"] = meta.gid.values
    ds = p2_table()
    val_real = ds[(ds.split == "val") & (ds.kind == "real")]
    te_real = ds[(ds.split == "test") & (ds.kind == "real")]
    out = {"n": len(meta), "n_countries": int(meta.country.nunique()), "detectors": {}}
    for d in DETECTORS:
        thr = evaluate(te_real, sc, val_real, d, n=10)["thresholds"]
        flags = {f"fpr@{f:g}": float((sc[d].values >= t).mean()) for f, t in thr.items()}
        osv = {f"osv_test_fpr@{f:g}": float((te_real[d].values >= t).mean()) for f, t in thr.items()}
        # AUC of "GSV real vs OSV real" — how separable the two camera sources are for this detector
        from sklearn.metrics import roc_auc_score
        sep = roc_auc_score(np.r_[np.zeros(len(te_real)), np.ones(len(sc))], np.r_[te_real[d].values, sc[d].values])
        out["detectors"][d] = {**flags, **osv, "auc_gsv_vs_osv_real": float(sep)}
        print(d, out["detectors"][d])
    model, dev = load_classifier()
    lp = log_probs(model, dev, [VIEW(Image.open(p).convert("RGB")) for p in paths])
    y = meta.country.map({c: i for i, c in enumerate(COUNTRIES)}).values
    ok = lp.argmax(1) == y
    out["p1_country_accuracy_gsv"] = float(ok.mean())
    out["p1_country_std_accuracy_gsv"] = float(pd.Series(ok).groupby(meta.country.values).mean().mean())
    out["p1_top5_gsv"] = float((np.argsort(-lp, 1)[:, :5] == y[:, None]).any(1).mean())
    print("P1 on GSV:", out["p1_country_accuracy_gsv"], out["p1_top5_gsv"])
    (ROOT / "results/analysis/e8_camera_source.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=["prepare", "score"])
    a = ap.parse_args()
    prepare() if a.stage == "prepare" else score()
