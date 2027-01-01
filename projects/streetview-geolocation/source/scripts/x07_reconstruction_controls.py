"""E7: reconstruction controls and a denoising-strength sweep for the Problem-2 detectors (analysis/DESIGN.md E7,
pre-registered in analysis/PREREG.md).

Sources: 500 TEST hard-fake sources (10 per country, seed 0); originals re-fetched by byte range (as p2_15) and cut
to the same central 512x512 square the hard fakes were generated from.
Variants (raw PNG in data/p2/analysis/raw/<variant>/<source_id>.png):
  identity    the 512 square itself
  sdxl_vae    explicit encode -> decode with madebyollin/sdxl-vae-fp16-fix (the VAE used for the fakes); no noise,
              no denoiser (diffusers' strength=0 is not a round trip)
  movq        encode -> quantise -> decode with Kandinsky 2.2's MoVQ (a different decoder family)
  blur        Gaussian blur, sigma chosen so the median final file size matches sdxl_vae (non-generative detail loss)
  s025/s050/s075  SDXL-Turbo img2img, 4 scheduler steps, strength 0.25/0.5/0.75, same prompts and seeds as the
              original hard-fake jobs (s025 also re-checks that the M5 reproduces the training fakes' behaviour)
All variants then go through the IDENTICAL fake chain (p2_30_format: q75 -> DCT halve -> q90 -> centre 256 -> random
q75-95). Scored by the three detectors; evaluated against the test reals with frozen validation thresholds.
Stages: --stage fetch | recon | sweep | format | score  (each resumable).
Output: results/analysis/e7_reconstruction.json
"""
import argparse
import hashlib
import importlib
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from device import get_device

ROOT = Path(__file__).resolve().parents[1]
P2 = ROOT / "data" / "p2"
A = P2 / "analysis"
RAW, FMT = A / "raw", A / "images"
RECON = ["identity", "sdxl_vae", "movq", "blur"]
SWEEP = {"s025": 0.25, "s050": 0.5, "s075": 0.75}


def sources():
    jobs = pd.read_csv(P2 / "meta" / "jobs.csv", dtype={"source_id": str})
    h = jobs[(jobs.kind == "hard") & (jobs.split == "test")]
    return h.groupby("country", group_keys=False).sample(10, random_state=0).reset_index(drop=True)


def square512(sid):
    im = Image.open(P2 / "originals" / f"{sid}.jpg").convert("RGB")
    s = min(im.size)
    l, t = (im.width - s) // 2, (im.height - s) // 2
    im = im.crop((l, t, l + s, t + s))
    return im if im.size == (512, 512) else im.resize((512, 512), Image.BICUBIC)


def stage_fetch(src):
    dl = importlib.import_module("03_download")
    si = pd.read_csv(ROOT / "data/osv50/meta/shard_index.csv", dtype={"id": str}).set_index("id").loc[src.source_id]
    (P2 / "originals").mkdir(parents=True, exist_ok=True)

    def get(r):
        out = P2 / "originals" / f"{r.Index}.jpg"
        if not out.exists():
            out.write_bytes(dl.fetch_member(r.shard, r.header_offset, len(r.member.encode()), r.size, r.compress_type))
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(get, si.itertuples()))
    sizes = {min(Image.open(P2 / "originals" / f"{i}.jpg").size) for i in src.source_id}
    print(f"originals: {len(src)} fetched, short sides {sorted(sizes)}")


def to_tensor(im):
    return torch.from_numpy(np.asarray(im, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1)[None]


def to_pil(x):
    return Image.fromarray(((x[0].permute(1, 2, 0).clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy())


@torch.no_grad()
def stage_recon(src):
    from diffusers import AutoencoderKL, VQModel
    dev = get_device()
    for v in RECON:
        (RAW / v).mkdir(parents=True, exist_ok=True)
    vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix").to(dev).eval()
    movq = VQModel.from_pretrained("kandinsky-community/kandinsky-2-2-decoder", subfolder="movq").to(dev).eval()
    for sid in src.source_id:
        im = square512(sid)
        im.save(RAW / "identity" / f"{sid}.png")
        x = to_tensor(im).to(dev)
        if not (RAW / "sdxl_vae" / f"{sid}.png").exists():
            to_pil(vae.decode(vae.encode(x).latent_dist.mode()).sample).save(RAW / "sdxl_vae" / f"{sid}.png")
        if not (RAW / "movq" / f"{sid}.png").exists():
            to_pil(movq.decode(movq.encode(x).latents).sample).save(RAW / "movq" / f"{sid}.png")
    print("recon done")


def stage_blur(src):
    """Pick sigma so the median FINAL file size of blurred images matches sdxl_vae's (needs sdxl_vae formatted)."""
    target = np.median([(FMT / "sdxl_vae" / f"{s}.jpg").stat().st_size for s in src.source_id])
    best = None
    for sigma in [0.4, 0.6, 0.8, 1.0, 1.2, 1.5]:
        sizes = []
        for sid in src.source_id[:100]:
            b = io.BytesIO()
            final_image(osv_chain(square512(sid).filter(ImageFilter.GaussianBlur(sigma))), sid).save(b, "JPEG", quality=final_q(sid))
            sizes.append(len(b.getvalue()))
        gap = abs(np.median(sizes) - target)
        print(f"  blur sigma {sigma}: median size {np.median(sizes):.0f} vs target {target:.0f}")
        if best is None or gap < best[1]:
            best = (sigma, gap)
    (RAW / "blur").mkdir(parents=True, exist_ok=True)
    for sid in src.source_id:
        square512(sid).filter(ImageFilter.GaussianBlur(best[0])).save(RAW / "blur" / f"{sid}.png")
    return best[0], float(target)


def stage_sweep(src):
    from diffusers import AutoencoderKL, AutoPipelineForImage2Image
    dev = get_device()
    vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16)
    pipe = AutoPipelineForImage2Image.from_pretrained("stabilityai/sdxl-turbo", vae=vae, torch_dtype=torch.float16,
                                                      variant="fp16").to(dev)
    pipe.set_progress_bar_config(disable=True)
    log = {}
    for v, st in SWEEP.items():
        (RAW / v).mkdir(parents=True, exist_ok=True)
        for r in src.itertuples():
            out = RAW / v / f"{r.source_id}.png"
            if out.exists():
                continue
            g = torch.Generator("cpu").manual_seed(int(r.seed))
            im = pipe(prompt=r.prompt, image=square512(r.source_id), strength=st, num_inference_steps=4,
                      guidance_scale=0.0, generator=g).images[0]
            assert np.asarray(im).std() > 2, f"blank output {v} {r.source_id}"
            im.save(out)
        pipe.scheduler.set_timesteps(4)
        log[v] = {"strength": st, "denoising_steps_run": int(4 * st),
                  "timesteps_all": [int(t) for t in pipe.scheduler.timesteps]}
        print(v, "done", log[v], flush=True)
    (A / "sweep_schedule.json").write_text(json.dumps(log, indent=2))


def osv_chain(im512):
    fmt = importlib.import_module("p2_30_format")
    return fmt.osv_chain(im512)


def final_q(key):
    return 75 + int(hashlib.md5(key.encode()).hexdigest(), 16) % 21


def final_image(im, _key):
    im = im.convert("RGB")
    s = min(im.size)
    l, t = (im.width - s) // 2, (im.height - s) // 2
    im = im.crop((l, t, l + s, t + s))
    return im if im.size == (256, 256) else im.resize((256, 256), Image.LANCZOS)


def stage_format(src, variants):
    for v in variants:
        (FMT / v).mkdir(parents=True, exist_ok=True)
        for sid in src.source_id:
            out = FMT / v / f"{sid}.jpg"
            if not out.exists():
                final_image(osv_chain(Image.open(RAW / v / f"{sid}.png")), sid).save(out, "JPEG", quality=final_q(f"{v}_{sid}"))


def stage_score(src, blur_info):
    from p2_eval import DETECTORS, evaluate, p2_table
    from p2_score import Detectors
    from stats import cluster_bootstrap_mean, holm
    ds = p2_table()
    val_real = ds[(ds.split == "val") & (ds.kind == "real")]
    te_real = ds[(ds.split == "test") & (ds.kind == "real")]
    idx = pd.read_csv(ROOT / "data/osv50/meta/index.csv", dtype={"id": str, "creator_id": str}).set_index("id")
    det = Detectors()
    variants = RECON + list(SWEEP)
    scores = {}
    for v in variants:
        s = det.score_paths([FMT / v / f"{sid}.jpg" for sid in src.source_id])
        s["source_id"], s["cluster"] = src.source_id.values, idx.loc[src.source_id, "creator_id"].values
        scores[v] = s
        s.to_csv(A / f"scores_{v}.csv", index=False)
    stored_hard = ds[ds.id.isin(src.id)].set_index("source_id").loc[src.source_id]
    out = {"n_sources": len(src), "blur_sigma": blur_info[0], "target_median_bytes": blur_info[1],
           "variants": {}, "contrasts": {}}
    for v in variants:
        out["variants"][v] = {d: evaluate(te_real, scores[v], val_real, d) for d in DETECTORS}
        out["variants"][v]["median_bytes"] = float(np.median([(FMT / v / f"{s}.jpg").stat().st_size for s in src.source_id]))
    out["variants"]["stored_hard_s025"] = {d: evaluate(te_real, stored_hard.reset_index(), val_real, d) for d in DETECTORS}
    pv = {}
    for d in DETECTORS:
        thr = out["variants"]["identity"][d]["thresholds"][0.01]
        flag = {v: (scores[v][d].values >= thr).astype(float) for v in variants}
        cl = scores["identity"].cluster.values
        for a, b in [("sdxl_vae", "identity"), ("movq", "identity"), ("blur", "identity"), ("sdxl_vae", "blur")]:
            pt, lo, hi, p = cluster_bootstrap_mean(flag[a] - flag[b], cl)
            out["contrasts"][f"{d}:{a}-{b}"] = {"diff_flag_rate@1%": pt, "ci": [lo, hi], "p": p}
            pv[f"{d}:{a}-{b}"] = p
    for k, p in holm(pv).items():
        out["contrasts"][k]["p_holm"] = p
    (ROOT / "results/analysis/e7_reconstruction.json").write_text(json.dumps(out, indent=2))
    for v in variants + ["stored_hard_s025"]:
        row = out["variants"][v]
        print(f"{v:16s} " + "  ".join(f"{d.split('_')[0]} flag@1% {row[d]['tpr@0.01']:.3f} AUC {row[d]['auc']:.3f}" for d in DETECTORS))
    for k, c in out["contrasts"].items():
        print(f"  {k:34s} {c['diff_flag_rate@1%']:+.3f} [{c['ci'][0]:+.3f},{c['ci'][1]:+.3f}] p_holm {c['p_holm']:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["fetch", "recon", "sweep", "format_blur_score", "all_but_sweep"])
    a = ap.parse_args()
    src = sources()
    if a.stage == "fetch":
        stage_fetch(src)
    elif a.stage == "recon":
        stage_recon(src)
    elif a.stage == "sweep":
        stage_sweep(src)
    elif a.stage == "format_blur_score":
        stage_format(src, ["identity", "sdxl_vae", "movq"] + list(SWEEP))
        info = stage_blur(src)
        stage_format(src, ["blur"])
        json.dump(info, open(A / "blur_info.json", "w"))
        stage_score(src, info)


if __name__ == "__main__":
    main()
