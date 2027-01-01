"""E7 add-on (requested by review_E7): non-generative controls MATCHED ON DISTORTION to the img2img-0.25 outputs.
The original blur control was matched on file size (PSNR 35.6 dB) while img2img 0.25 sits at ~22.3 dB, so no
non-generative control reached the denoiser's level of change. Here, per source photo:
  blur22   Gaussian blur with sigma chosen so PSNR(identity) ≈ that source's s025 PSNR
  noise22  SDXL-VAE round trip + Gaussian pixel noise with std chosen so PSNR ≈ that source's s025 PSNR
Same final chain, same detectors, same frozen thresholds. Also reports Holm within each detector (the 4 pre-registered
contrasts), which is the family PREREG specifies; x07 had adjusted across all 12.
Output: results/analysis/e7b_distortion_controls.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats import cluster_bootstrap_mean, holm
from x07_reconstruction_controls import A, FMT, RAW, ROOT, final_image, final_q, osv_chain, sources


def psnr(a, b):
    return 10 * np.log10(255 ** 2 / ((np.asarray(a, float) - np.asarray(b, float)) ** 2).mean())


def main():
    from p2_eval import DETECTORS, evaluate, p2_table
    from p2_score import Detectors
    src = sources()
    rng = np.random.default_rng(0)
    for v in ["blur22", "noise22"]:
        (RAW / v).mkdir(parents=True, exist_ok=True); (FMT / v).mkdir(parents=True, exist_ok=True)
    achieved = {"blur22": [], "noise22": [], "target": []}
    for sid in src.source_id:
        idn = Image.open(RAW / "identity" / f"{sid}.png")
        target = psnr(idn, Image.open(RAW / "s025" / f"{sid}.png"))
        achieved["target"].append(target)
        sig = min([float(x) for x in np.linspace(0.5, 12, 47)], key=lambda s: abs(psnr(idn, idn.filter(ImageFilter.GaussianBlur(s))) - target))
        b = idn.filter(ImageFilter.GaussianBlur(sig)); b.save(RAW / "blur22" / f"{sid}.png"); achieved["blur22"].append(psnr(idn, b))
        vae = np.asarray(Image.open(RAW / "sdxl_vae" / f"{sid}.png"), float)
        mse_needed = 255 ** 2 / 10 ** (target / 10) - ((vae - np.asarray(idn, float)) ** 2).mean()
        n = np.clip(vae + rng.normal(0, np.sqrt(max(mse_needed, 0)), vae.shape), 0, 255).astype(np.uint8)
        Image.fromarray(n).save(RAW / "noise22" / f"{sid}.png"); achieved["noise22"].append(psnr(idn, n))
        for v in ["blur22", "noise22"]:
            final_image(osv_chain(Image.open(RAW / v / f"{sid}.png")), sid).save(FMT / v / f"{sid}.jpg", "JPEG", quality=final_q(f"{v}_{sid}"))
    ds = p2_table()
    val_real = ds[(ds.split == "val") & (ds.kind == "real")]
    te_real = ds[(ds.split == "test") & (ds.kind == "real")]
    det = Detectors()
    out = {"psnr_mean": {k: float(np.mean(v)) for k, v in achieved.items()}, "variants": {}, "holm_within_detector": {}}
    scores = {v: pd.read_csv(A / f"scores_{v}.csv") for v in ["identity", "sdxl_vae", "movq", "blur", "s025"]}
    for v in ["blur22", "noise22"]:
        s = det.score_paths([FMT / v / f"{sid}.jpg" for sid in src.source_id])
        s["cluster"] = scores["identity"].cluster.values
        s.to_csv(A / f"scores_{v}.csv", index=False)
        scores[v] = s
        out["variants"][v] = {d: evaluate(te_real, s, val_real, d) for d in DETECTORS}
    for d in DETECTORS:
        thr = out["variants"]["blur22"][d]["thresholds"][0.01]
        flag = {v: (scores[v][d].values >= thr).astype(float) for v in scores}
        cl = scores["identity"].cluster.values
        pv, res = {}, {}
        for a, b in [("sdxl_vae", "identity"), ("movq", "identity"), ("blur", "identity"), ("sdxl_vae", "blur")]:
            pt, lo, hi, p = cluster_bootstrap_mean(flag[a] - flag[b], cl); res[f"{a}-{b}"] = {"diff": pt, "ci": [lo, hi], "p": p}; pv[f"{a}-{b}"] = p
        for k, p in holm(pv).items():
            res[k]["p_holm_within"] = p
        for a in ["blur22", "noise22"]:
            pt, lo, hi, p = cluster_bootstrap_mean(flag["s025"] - flag[a], cl); res[f"s025-{a}"] = {"diff": pt, "ci": [lo, hi], "p": p}
        res["flag_rates"] = {v: float(f.mean()) for v, f in flag.items()}
        out["holm_within_detector"][d] = res
        print(d, {k: round(v, 3) for k, v in res["flag_rates"].items()})
    print("PSNR", out["psnr_mean"])
    (ROOT / "results/analysis/e7b_distortion_controls.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
