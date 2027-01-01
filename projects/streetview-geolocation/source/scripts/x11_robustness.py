"""E11: robustness of the three detectors to common re-sharing degradations (analysis/DESIGN.md E11).

Applied to the final 256x256 TEST images (reals and every fake kind):
  jpeg50   re-save at JPEG quality 50
  down05   downscale 0.5x (bicubic) then bicubic upsample back to 256
  crop80   central 80% crop, bicubic resize back to 256
  blur1    Gaussian blur sigma 1, re-saved at the image's own quality
Thresholds stay frozen at the CLEAN validation values. Fakes of each kind vs. the equally degraded test reals.
Output: results/analysis/e11_robustness.json (+ data/p2/analysis/robust/<cond>/<id>.jpg)
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2_eval import DETECTORS, P2, ROOT, evaluate, p2_table
from p2_score import Detectors

OUT = P2 / "analysis" / "robust"


def q_of(i):
    return 75 + int(hashlib.md5(i.encode()).hexdigest(), 16) % 21


def degrade(im, cond, iid):
    if cond == "jpeg50":
        return im, 50
    if cond == "down05":
        return im.resize((128, 128), Image.BICUBIC).resize((256, 256), Image.BICUBIC), q_of(iid)
    if cond == "crop80":
        return im.crop((26, 26, 230, 230)).resize((256, 256), Image.BICUBIC), q_of(iid)
    if cond == "blur1":
        return im.filter(ImageFilter.GaussianBlur(1)), q_of(iid)


def main():
    ds = p2_table()
    val_real = ds[(ds.split == "val") & (ds.kind == "real")]
    te = ds[ds.split == "test"].copy()
    det = Detectors()
    out = {}
    for cond in ["jpeg50", "down05", "crop80", "blur1"]:
        (OUT / cond).mkdir(parents=True, exist_ok=True)
        paths = []
        for r in te.itertuples():
            p = OUT / cond / f"{r.id}.jpg"
            if not p.exists():
                im, q = degrade(Image.open(P2 / r.path).convert("RGB"), cond, r.id)
                im.save(p, "JPEG", quality=q)
            paths.append(p)
        sc = det.score_paths(paths)
        t = te.copy()
        for d in DETECTORS:
            t[d] = sc[d].values
        real = t[t.kind == "real"]
        out[cond] = {d: {k: evaluate(real, t[t.kind == k], val_real, d, n=500) for k in ["easy", "hard", "heldout"]}
                     for d in DETECTORS}
        for d in DETECTORS:
            print(cond, d, {k: round(v["auc"], 4) for k, v in out[cond][d].items()},
                  "FPR@1%", round(out[cond][d]["easy"]["fpr@0.01"], 3), flush=True)
    (ROOT / "results/analysis/e11_robustness.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
