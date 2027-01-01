"""E14 (issue #21): run the Problem 1 country model on Problem 2 images, for Q9 and the country part of Q7b.

Q9  Do generated streets look like the country they were prompted for? Share of images the country model assigns to
    the prompted country, for P2 test real photos (baseline) and every generator we have.
Q7b How well does the country model transfer to real photos from another source (615 Google Street View photos)?

The model is chosen with P1_MODEL (see p1_model): run once per model so both are compared on identical images.
All Problem 2 images are 256 x 256 by design (one pipeline for real and fake, so detectors cannot use format cues).
The model view is VIEW (224 for clip_b16; 336 for streetclip, i.e. an upsampled 256 image). Every set below is
treated the same way, so real-vs-fake comparisons are fair; StreetCLIP's absolute accuracy is lower than on the
512 px photos it was trained on.

Sets
  real_test         P2 real photos from the Problem 1 TEST split (1,500; the others were seen in training)
  sdxl_easy         SDXL-Turbo text-to-image (5,000)
  kandinsky         Kandinsky 2.2 text-to-image, the held-out generator (1,000)
  gpt_image         GPT-Image, downscaled to 512 like the other generators (250)
  gpt_image_native512  GPT-Image, central 512 crop without resampling (250)
  flux2_klein4b     FLUX.2 klein 4B (31, exploratory)
  sdxl_matched_gpt  SDXL-Turbo easy fakes on the same rows (country, scene, style, seed) as the GPT-Image prompts
  gsv               Google Street View real photos (615, 41 countries)
CI: bootstrap over photographers for real_test, over prompt rows otherwise (2,000 resamples).
Output: results/analysis/e14_country_of_images<suffix>.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_common import COUNTRIES
from p1_model import P1_MODEL, VIEW, load_classifier, log_probs, out_suffix
from p2_eval import p2_table
from stats import cluster_bootstrap_mean
from x01_unseen_photographer import ROOT

P2 = ROOT / "data/p2"
A = P2 / "analysis"
IDX = {c: i for i, c in enumerate(COUNTRIES)}


def sets():
    ds = p2_table()
    pr = pd.read_csv(ROOT / "analysis/e9_prompts_250.csv")
    out = {}
    r = ds[(ds.kind == "real") & (ds.split == "test")]
    out["real_test"] = (list(P2 / r.path), r.country.values, r.cluster.values, None)
    for kind, name in [("easy", "sdxl_easy"), ("heldout", "kandinsky")]:
        f = ds[ds.kind == kind]
        out[name] = (list(P2 / f.path), f.country.values, f.id.values, None)
    for g in ["gpt_image", "gpt_image_native512", "flux2_klein4b"]:
        p = pr[[(A / "images" / g / f"{x}.jpg").exists() for x in pr.pid]]
        out[g] = ([A / "images" / g / f"{x}.jpg" for x in p.pid], p.country.values, p.pid.values, p["style"].values)
    p = pr[[(A / "images" / "gpt_image" / f"{x}.jpg").exists() for x in pr.pid]]
    out["sdxl_matched_gpt"] = ([P2 / "images" / f"{e}.jpg" for e in p.easy_id], p.country.values, p.pid.values,
                               p["style"].values)
    g = pd.read_csv(A / "images" / "gsv_meta.csv")
    g = g[g.country.isin(IDX)]
    out["gsv"] = ([A / "images" / "gsv" / f"{x}.jpg" for x in g.gid], g.country.values, g.gid.values, None)
    return out


def predict(model, dev, paths, chunk=256):
    lp = []
    for s in range(0, len(paths), chunk):
        lp.append(log_probs(model, dev, [VIEW(Image.open(p).convert("RGB")) for p in paths[s:s + chunk]]))
    return np.concatenate(lp)


def main():
    model, dev = load_classifier(True)
    out = {"model": P1_MODEL, "view_px": VIEW.transforms[1].size, "sets": {}}
    for name, (paths, country, cluster, style) in sets().items():
        y = np.array([IDX[c] for c in country])
        lp = predict(model, dev, paths)
        ok = (lp.argmax(1) == y).astype(float)
        pt, lo, hi, _ = cluster_bootstrap_mean(ok, cluster)
        res = {"n": len(y), "n_countries": int(len(set(country))), "accuracy": pt, "ci": [lo, hi],
               "top5": float((np.argsort(-lp, 1)[:, :5] == y[:, None]).any(1).mean()),
               "country_std_accuracy": float(pd.Series(ok).groupby(country).mean().mean())}
        if style is not None:
            res["by_style"] = {s: float(ok[style == s].mean()) for s in sorted(set(style))}
        out["sets"][name] = res
        print(f"{name:20s} n={len(y):5d} acc {pt:.3f} [{lo:.3f}, {hi:.3f}] top5 {res['top5']:.3f}", flush=True)
    (ROOT / f"results/analysis/e14_country_of_images{out_suffix()}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
