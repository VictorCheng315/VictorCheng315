"""E9 + E13: evaluate detectors on the strong-generator test sets and their prompt-country recognizability.

For each generator in data/p2/analysis/raw/<gen>/ (512 px PNG from x09_generate_strong.py): apply the identical fake
chain (p2_30_format.osv_chain + centre 256 + random q75-95). Paired baseline: the SDXL-Turbo easy fakes made from
the SAME prompts and seeds (easy_id in analysis/e9_prompts_250.csv).
E9: detector AUC / TPR at frozen val-FPR thresholds vs the test reals, overall and per prompt style; plus the
external Community Forensics detector. E13: fine-tuned CLIP country accuracy on each set vs the P2 test reals.
Output: results/analysis/e9_strong_generators.json
"""
import hashlib
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_common import COUNTRIES
from p1_model import VIEW, load_classifier, log_probs
from p2_eval import DETECTORS, P2, ROOT, evaluate, p2_table
from p2_score import Detectors

A = P2 / "analysis"
GENS = ["gpt_image", "flux2_klein4b", "z_image_turbo"]


def fmt(gen, pids, native_crop=False):
    """native_crop: resize control for generators that render above 512 px (GPT-Image, ~1254 px). Instead of
    downscaling the whole frame to 512 (which may smooth away generator traces), take the central 512 x 512 pixels
    with no resampling, then the same chain."""
    f = importlib.import_module("p2_30_format")
    tag = gen + ("_native512" if native_crop else "")
    (A / "images" / tag).mkdir(parents=True, exist_ok=True)
    for pid in pids:
        out = A / "images" / tag / f"{pid}.jpg"
        if out.exists():
            continue
        src = Image.open(A / "raw" / gen / f"{pid}.png").convert("RGB")
        if src.size != (512, 512) and native_crop:
            l, t = (src.width - 512) // 2, (src.height - 512) // 2
            src = src.crop((l, t, l + 512, t + 512))
        elif src.size != (512, 512):  # centre square, then 512 like the other generators
            q = min(src.size); src = src.crop(((src.width - q) // 2, (src.height - q) // 2, (src.width + q) // 2, (src.height + q) // 2)).resize((512, 512), Image.LANCZOS)
        im = f.osv_chain(src)
        s = min(im.size); l, t = (im.width - s) // 2, (im.height - s) // 2
        im = im.crop((l, t, l + s, t + s))
        im = im if im.size == (256, 256) else im.resize((256, 256), Image.LANCZOS)
        im.save(out, "JPEG", quality=75 + int(hashlib.md5(f"{gen}_{pid}".encode()).hexdigest(), 16) % 21)  # same q per pid for both variants


def main():
    pr_all = pd.read_csv(ROOT / "analysis/e9_prompts_250.csv")
    ds = p2_table()
    val_real = ds[(ds.split == "val") & (ds.kind == "real")]
    te_real = ds[(ds.split == "test") & (ds.kind == "real")]
    det, (cls, dev) = Detectors(), load_classifier()
    dets = DETECTORS + ["commfor"]
    real_ext = det.score_paths([P2 / p for p in te_real.path], external=True)
    val_ext = det.score_paths([P2 / p for p in val_real.path], external=True)
    te_real = te_real.assign(commfor=real_ext.commfor.values)
    val_real = val_real.assign(commfor=val_ext.commfor.values)
    present = [g for g in GENS if (A / "raw" / g).exists() and any((A / "raw" / g).glob("*.png"))]
    out = {"generators": present, "sets": {}}
    # Each generator is evaluated on the prompts it has; its paired baseline is the SDXL-Turbo easy fake of the same
    # prompts and seeds. GPT-Image prompts are re-worded versions of the same rows (analysis/e9_prompts_gpt.csv).
    for g in present:
        pr = pr_all[pr_all.pid.map(lambda p: (A / "raw" / g / f"{p}.png").exists())].reset_index(drop=True)
        fmt(g, pr.pid)
        y = pr.country.map({c: i for i, c in enumerate(COUNTRIES)}).values
        variants = [(g, [A / "images" / g / f"{p}.jpg" for p in pr.pid])]
        if any(Image.open(A / "raw" / g / f"{p}.png").size != (512, 512) for p in pr.pid[:3]):
            fmt(g, pr.pid, native_crop=True)
            variants.append((f"{g}_native512", [A / "images" / f"{g}_native512" / f"{p}.jpg" for p in pr.pid]))
        # Paired baseline: SDXL-Turbo easy fakes for the same rows (country, scene, style, seed). For GPT-Image the
        # prompt wording differs (photographic rewrite), and SDXL-Turbo is the detectors' training generator.
        variants.append((f"sdxl_turbo_matched_rows_{g}", [P2 / "images" / f"{e}.jpg" for e in pr.easy_id]))
        for name, paths in variants:
            sc = det.score_paths(paths, external=True)
            sc.assign(pid=pr.pid.values).to_csv(ROOT / f"results/analysis/e9_scores_{name}.csv", index=False)
            sc["cluster"] = pr.pid.values
            res = {"n": len(pr), "n_per_country_min": int(pr.country.value_counts().min())}
            res.update({d: evaluate(te_real, sc, val_real, d, n=1000) for d in dets})
            for style in ["dashcam", "streetview"]:
                m = (pr["style"] == style).values
                res[f"by_style_{style}"] = {d: {k: evaluate(te_real, sc[m], val_real, d, n=300)[k] for k in ["auc", "tpr@0.05", "tpr@0.01"]} for d in dets}
            lp = log_probs(cls, dev, [VIEW(Image.open(p).convert("RGB")) for p in paths])
            ok = lp.argmax(1) == y
            res["country_accuracy"] = float(ok.mean())
            res["country_accuracy_by_style"] = {s: float(ok[(pr["style"] == s).values].mean()) for s in ["dashcam", "streetview"]}
            res["claimed_country_logprob_mean"] = float(lp[np.arange(len(y)), y].mean())
            out["sets"][name] = res
            print(name, len(pr), {d: (round(res[d]["auc"], 4), round(res[d]["tpr@0.01"], 3)) for d in dets},
                  "country acc", round(res["country_accuracy"], 3), flush=True)
    ok_real = log_probs(cls, dev, [VIEW(Image.open(P2 / p).convert("RGB")) for p in te_real.path]).argmax(1) == te_real.country.map({c: i for i, c in enumerate(COUNTRIES)}).values
    out["p2_test_real_country_accuracy"] = float(ok_real.mean())
    n = "_".join(f"{g}{out['sets'][g]['n']}" for g in present)
    (ROOT / f"results/analysis/e9_strong_generators_{n}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
