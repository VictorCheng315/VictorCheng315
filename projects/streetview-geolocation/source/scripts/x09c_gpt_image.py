"""E9 (closed generator): GPT-Image text-to-image fakes, generated through the OpenAI command-line client (`codex exec`, image tool) on a ChatGPT plan.

Prompts: the same 250 (pid, country, scene, style) rows as analysis/e9_prompts_250.csv, re-worded once for a
photographic generator (frozen before any large-scale generation; see analysis/PROGRESS.md):
  - brand words removed ("Google Street View" made open generators draw fake logos),
  - two camera framings that match OSV-5M (crowd-sourced dashcams and roof-mounted cameras),
  - a fixed realism block (camera, lens, compression) and a fixed exclusion block (no overlays, no text added).
The generator chooses everything country-specific; the prompt never lists country cues.

Stages:
  prompts             write analysis/e9_prompts_gpt.csv
  gen --pids a,b,...  generate the listed pids (pilot)
  gen --limit N       generate the first N prompts in the balanced order (1 dashcam + 1 roofcam per country first)
Each client call gets a batch of prompts and must save each image as raw/gpt_image/<pid>.png; anything missing is
retried in a later batch. Output: data/p2/analysis/raw/gpt_image/<pid>.png and raw/gpt_image_log.csv.
"""
import argparse
import csv
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from p1_common import COUNTRY_NAMES  # noqa: E402

RAW = (ROOT / "data/p2/analysis/raw/gpt_image").resolve()  # real path: the client sandbox rejects symlinked write roots
PROMPTS = ROOT / "analysis/e9_prompts_gpt.csv"

FRAMING = {
    "dashcam": ("A single unedited frame from an inexpensive car dashcam mounted behind the windshield, "
                "driving along {scene} in {country}. The bottom edge of the frame shows a sliver of the car's "
                "bonnet and the windshield's lower edge."),
    "streetview": ("A single unedited photo from a camera mounted on the roof of a car, looking straight ahead "
                   "along {scene} in {country}, taken while driving. No part of the car is visible in the frame."),
}
REALISM = ("It looks like one ordinary frame out of thousands of crowd-sourced mapping photos: everyday, "
           "unremarkable, nobody chose this view for its beauty. Ordinary daylight with whatever weather, season and "
           "traffic are typical there. Wide-angle lens with slight barrel distortion, auto exposure with a slightly "
           "blown-out sky, limited dynamic range, mild sensor noise, slight motion softness and JPEG compression. "
           "Eye-level road perspective, horizon near the middle of the frame.")
EXCLUDE = ("No added text, captions, timestamps, watermarks, logos, map interface or borders. No flags unless one "
           "would genuinely be there. No people posing or "
           "looking at the camera. Not cinematic, not HDR, no dramatic light, no saturated colours, no bokeh. "
           "Square 1:1 image.")


def scene_of(prompt):
    m = re.search(r" of (an? .+?) in ", prompt)
    return m.group(1)


def write_prompts():
    rows = list(csv.DictReader(open(ROOT / "analysis/e9_prompts_250.csv")))
    out = []
    for r in rows:
        country = COUNTRY_NAMES[r["country"]]
        text = " ".join([FRAMING[r["style"]].format(scene=scene_of(r["prompt"]), country=country), REALISM, EXCLUDE])
        out.append({"pid": r["pid"], "country": r["country"], "style": r["style"], "prompt": text})
    with open(PROMPTS, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(f"wrote {len(out)} prompts to {PROMPTS}")


def balanced(rows):
    seen = {}
    for r in rows:
        k = (r["country"], r["style"]); r["_rank"] = seen.get(k, 0); seen[k] = r["_rank"] + 1
    return sorted(rows, key=lambda r: r["_rank"])


def codex_batch(batch):
    lines = "\n".join(f"{k + 1}. Save as {RAW}/{r['pid']}.png\n   Prompt: {r['prompt']}" for k, r in enumerate(batch))
    task = ("Use your built-in image generation tool to generate the images below, one image per prompt, using each "
            "prompt exactly as written (do not rewrite, shorten or embellish it). Do not draw anything with code and "
            "do not edit or post-process the images. After each image is generated, copy the generated PNG file to "
            "the given path. Generate them one at a time in order. At the end print one line per image: the path "
            f"and OK or FAILED.\n\n{lines}")
    t = time.time()
    p = subprocess.run(["codex", "exec", "--skip-git-repo-check", "-s", "workspace-write", "-C", str(RAW), task],
                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=3600)
    return time.time() - t, p.returncode, p.stdout[-2000:]


def generate(rows, batch_size, workers):
    RAW.mkdir(parents=True, exist_ok=True)
    log = open(RAW.parent / f"{RAW.name}_log.csv", "a")
    for attempt in range(3):
        todo = [r for r in rows if not (RAW / f"{r['pid']}.png").exists()]
        if not todo:
            break
        batches = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]
        print(f"attempt {attempt + 1}: {len(todo)} images in {len(batches)} batches", flush=True)
        with ThreadPoolExecutor(workers) as ex:
            for b, (sec, rc, tail) in zip(batches, ex.map(codex_batch, batches)):
                for r in b:
                    ok = (RAW / f"{r['pid']}.png").exists()
                    log.write(f"{r['pid']},{attempt + 1},{sec / len(b):.0f},{rc},{int(ok)}\n")
                log.flush()
                n_ok = sum((RAW / (r["pid"] + ".png")).exists() for r in b)
                print(f"  batch {b[0]['pid']}..{b[-1]['pid']}: rc {rc}, {sec / 60:.1f} min, "
                      f"{n_ok}/{len(b)} saved", flush=True)
                if rc != 0 or n_ok == 0:
                    print(tail, flush=True)
                if n_ok == 0:  # fail fast: never keep spending plan quota on images that are not being saved
                    ex.shutdown(cancel_futures=True)
                    sys.exit(f"batch saved 0/{len(b)} images; stopping")
    missing = [r["pid"] for r in rows if not (RAW / f"{r['pid']}.png").exists()]
    print(f"done; missing {len(missing)}: {missing[:20]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prompts", "gen"])
    ap.add_argument("--pids")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch", type=int, default=5)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--pilot", action="store_true", help="write to raw/gpt_image_pilot (never evaluated)")
    a = ap.parse_args()
    global RAW
    if a.pilot:
        RAW = RAW.parent / "gpt_image_pilot2"
    RAW.mkdir(parents=True, exist_ok=True)
    if a.stage == "prompts":
        return write_prompts()
    rows = list(csv.DictReader(open(PROMPTS)))
    rows = [r for r in rows if r["pid"] in a.pids.split(",")] if a.pids else balanced(rows)[: a.limit]
    generate(rows, a.batch, a.workers)


if __name__ == "__main__":
    main()
