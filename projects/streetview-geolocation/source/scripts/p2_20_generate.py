"""Problem 2, step 2: generate the fake images listed in data/p2/meta/jobs.csv.

easy     SDXL-Turbo (stabilityai/sdxl-turbo) text-to-image, 1 step, 512x512, guidance 0
hard     SDXL-Turbo image-to-image from the paired real photo (central 512x512 square of the ORIGINAL photo),
         strength 0.25 of 4 steps (= the last 1 step is re-generated), guidance 0, neutral prompt
heldout  Kandinsky 2.2 (kandinsky-community/kandinsky-2-2-decoder + prior) text-to-image, 512x512

Raw outputs are saved losslessly as PNG in data/p2/raw/<kind>/<id>.png; the real-vs-fake
format matching happens later (p2_30_format.py). Resumable: existing files are skipped.
SDXL uses the fp16-safe VAE (madebyollin/sdxl-vae-fp16-fix): the stock SDXL VAE can overflow in fp16
and return black images. Every output is checked for being (near) blank.

Usage: python scripts/p2_20_generate.py --kind easy|hard|heldout [--limit N]
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import torch
from PIL import Image

from p1_common import DATA, PROJECT

P2 = PROJECT / "data" / "p2"
BATCH = {"easy": 2, "hard": 2, "heldout": 1}   # Kandinsky at batch 2 peaked at 10.4 of 12 GB and once crashed (CUDA unknown error)   # measured: batch 2 = 6.6 img/s; batch 8 = 1.0 img/s (GPU memory overflow)


def to_square_512(source_id):
    """Central 512x512 square of the ORIGINAL 512-px photo (data/p2/originals, fetched by p2_15).
    Not our 256-px copy: upscaling that made the hard fakes much blurrier than real photos."""
    im = Image.open(P2 / "originals" / f"{source_id}.jpg").convert("RGB")
    s = min(im.size)
    l, t = (im.width - s) // 2, (im.height - s) // 2
    im = im.crop((l, t, l + s, t + s))
    return im if im.size == (512, 512) else im.resize((512, 512), Image.BICUBIC)


def load_pipe(kind):
    from diffusers import AutoencoderKL, AutoPipelineForImage2Image, AutoPipelineForText2Image
    if kind in ("easy", "hard"):
        vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16)
        pipe = AutoPipelineForText2Image.from_pretrained("stabilityai/sdxl-turbo", vae=vae,
                                                         torch_dtype=torch.float16, variant="fp16")
        if kind == "hard":
            pipe = AutoPipelineForImage2Image.from_pipe(pipe)
        return pipe.to("cuda")
    pipe = AutoPipelineForText2Image.from_pretrained("kandinsky-community/kandinsky-2-2-decoder",
                                                     torch_dtype=torch.float16)
    return pipe.to("cuda")                   # fits on the GPU: measured peak 10.4 GB at batch 2 (0.43 img/s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["easy", "hard", "heldout"])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    jobs = pd.read_csv(P2 / "meta" / "jobs.csv", dtype={"source_id": str})
    jobs = jobs[jobs.kind == args.kind]
    if args.limit:
        jobs = jobs.groupby("country").head(max(1, args.limit // 50)).head(args.limit)
    out = P2 / "raw" / args.kind
    out.mkdir(parents=True, exist_ok=True)
    todo = jobs[[not (out / f"{i}.png").exists() for i in jobs.id]]
    print(f"{args.kind}: {len(jobs)} jobs, {len(todo)} to do", flush=True)
    if todo.empty:
        return

    pipe = load_pipe(args.kind)
    pipe.set_progress_bar_config(disable=True)
    t, done, blanks = time.time(), 0, []
    b = BATCH[args.kind]
    for s in range(0, len(todo), b):
        chunk = todo.iloc[s:s + b]
        gens = [torch.Generator("cuda").manual_seed(int(x)) for x in chunk.seed]
        with torch.inference_mode():
            if args.kind == "easy":
                imgs = pipe(prompt=list(chunk.prompt), num_inference_steps=1, guidance_scale=0.0,
                            height=512, width=512, generator=gens).images
            elif args.kind == "hard":
                imgs = []
                for st in sorted(chunk.strength.unique()):      # strength must be one value per call
                    sub = chunk[chunk.strength == st]
                    g = [gens[list(chunk.id).index(i)] for i in sub.id]
                    res = pipe(prompt=list(sub.prompt), image=[to_square_512(x) for x in sub.source_id],
                               strength=float(st), num_inference_steps=4, guidance_scale=0.0, generator=g).images
                    imgs += list(zip(sub.id, res))
                order = {i: k for k, i in enumerate(chunk.id)}
                imgs = [im for _, im in sorted(imgs, key=lambda p: order[p[0]])]
            else:
                imgs = pipe(prompt=list(chunk.prompt), height=512, width=512, num_inference_steps=25,
                            prior_num_inference_steps=25, generator=gens).images
        for jid, im in zip(chunk.id, imgs):
            a = np.asarray(im)
            if a.std() < 2:                                       # blank / black output
                blanks.append(jid)
            im.save(out / f"{jid}.png")
        done += len(chunk)
        if (s // b) % 25 == 0:
            r = done / (time.time() - t)
            print(f"  {done}/{len(todo)}  {r:.2f} img/s  eta {(len(todo) - done) / r / 60:.1f} min  blank {len(blanks)}",
                  flush=True)
    if blanks:
        pd.Series(blanks).to_csv(P2 / "meta" / f"blank_{args.kind}.csv", index=False)
    print(f"DONE {args.kind}: {done} images in {(time.time() - t) / 60:.1f} min, {len(blanks)} blank", flush=True)


if __name__ == "__main__":
    main()
