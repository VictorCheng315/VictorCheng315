"""E9: generate test-only fakes with stronger open-weight generators, run with the separate mflux (MLX) environment:
    ~/.venvs/mflux/bin/python scripts/x09_generate_strong.py --gen flux2_klein4b|z_image_turbo [--limit N]

Prompts and seeds are frozen in analysis/e9_prompts_250.csv (5 per country, subset of e9_prompts.csv) (no cherry-picking: every prompt is generated once with its
original seed; blank outputs are logged, never replaced). 512x512 output (1024 took ~7 min/image on the shared M5; see PROGRESS), 8-bit quantised weights, each
model's default distilled step count. Raw PNGs: data/p2/analysis/raw/<gen>/<pid>.png ; log: <gen>_log.csv
Formatting to the shared real/fake chain (the fake chain) happens in x09_eval.py.
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "p2" / "analysis" / "raw"
STEPS = {"flux2_klein4b": 4, "z_image_turbo": 9}


def load(gen):
    if gen == "flux2_klein4b":
        from mflux.models.common.config.model_config import ModelConfig
        from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein
        return Flux2Klein(model_config=ModelConfig.flux2_klein_4b(), quantize=8)
    from mflux.models.z_image.variants.z_image import ZImage
    return ZImage(quantize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True, choices=list(STEPS))
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(ROOT / "analysis" / "e9_prompts_250.csv")))
    # Interleave so any prefix is balanced: rank r of each (country, style), countries in turn, styles alternating.
    # --limit 100 therefore gives 1 dashcam + 1 template prompt per country.
    seen = {}
    for r in rows:
        k = (r["country"], r["style"]); r["_rank"] = seen.get(k, 0); seen[k] = r["_rank"] + 1
    rows = sorted(rows, key=lambda r: r["_rank"])[: a.limit]
    out = RAW / a.gen
    out.mkdir(parents=True, exist_ok=True)
    model = load(a.gen)
    log = open(RAW / f"{a.gen}_log.csv", "a")
    t0 = time.time()
    for k, r in enumerate(rows):
        dst = out / f"{r['pid']}.png"
        if dst.exists():
            continue
        t = time.time()
        img = model.generate_image(seed=int(r["seed"]), prompt=r["prompt"], num_inference_steps=STEPS[a.gen],
                                   height=512, width=512)
        pil = img.image
        blank = float(np.asarray(pil).std()) < 2
        pil.save(dst)
        log.write(f"{r['pid']},{time.time() - t:.1f},{int(blank)}\n"); log.flush()
        if k % 10 == 0:
            print(f"{a.gen} {k + 1}/{len(rows)} last {time.time() - t:.1f}s total {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
