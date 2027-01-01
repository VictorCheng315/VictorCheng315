"""Problem 2, step 3: put real and fake images through the SAME processing chain, so a detector
cannot tell them apart by file format.

Real photos already went through:  OSV-5M original, JPEG quality 75, 4:2:0 subsampling (512 px)
                                    -> halved during JPEG decoding (draft mode) -> JPEG quality 90  [our copy]
Fakes get exactly that chain:       PNG 512 -> JPEG quality 75, 4:2:0 -> halved during decoding -> JPEG quality 90
  (quality 75 / 4:2:0 was confirmed: the originals' quantisation tables are identical to PIL's quality 75).
Then BOTH classes:                  central 256x256 square -> JPEG at a random quality 75-95 (per image,
                                    seeded), no EXIF/ICC metadata.

Output: data/p2/images/<id>.jpg and data/p2/meta/dataset.csv
"""
import hashlib
import io
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from PIL import Image

from p1_common import DATA, PROJECT

P2 = PROJECT / "data" / "p2"
OUT = P2 / "images"


def osv_chain(im512):
    """Replicates OSV-5M's quality-75 JPEG + our download step (03_download.py: draft-halve, quality 90)."""
    b = io.BytesIO()
    im512.convert("RGB").save(b, "JPEG", quality=75)          # PIL default subsampling = 4:2:0, like the originals
    im = Image.open(io.BytesIO(b.getvalue()))
    im.draft("RGB", (im.width // 2, im.height // 2))          # same DCT-domain halving as 03_download.py
    im = im.convert("RGB")
    s = 256 / min(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=90)
    return Image.open(io.BytesIO(b.getvalue()))


def final_step(im, jid):
    """Shared by both classes: central 256x256 square, then JPEG at a per-image random quality 75-95."""
    im = im.convert("RGB")
    s = min(im.size)
    l, t = (im.width - s) // 2, (im.height - s) // 2
    im = im.crop((l, t, l + s, t + s))
    if im.size != (256, 256):
        im = im.resize((256, 256), Image.LANCZOS)
    q = 75 + int(hashlib.md5(jid.encode()).hexdigest(), 16) % 21          # deterministic per image
    im.save(OUT / f"{jid}.jpg", "JPEG", quality=q)                        # PIL writes no EXIF/ICC here
    return q


def process(row):
    if row.kind == "real":
        im = Image.open(DATA / row.src_path)                              # our stored copy (already q75 -> q90)
    else:
        im = osv_chain(Image.open(P2 / "raw" / row.kind / f"{row.id}.png"))
    return final_step(im, row.id)


def main():
    jobs = pd.read_csv(P2 / "meta" / "jobs.csv", dtype={"source_id": str})
    idx = pd.read_csv(DATA / "meta" / "index.csv", dtype={"id": str}).set_index("id")
    jobs["src_path"] = jobs.source_id.map(idx.path)
    missing = [i for i, k in zip(jobs.id, jobs.kind) if k != "real" and not (P2 / "raw" / k / f"{i}.png").exists()]
    assert not missing, f"{len(missing)} generated images missing, e.g. {missing[:3]}"
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(12) as ex:
        jobs["final_quality"] = list(ex.map(process, jobs.itertuples(index=False)))
    jobs["label"] = (jobs.kind != "real").astype(int)
    jobs["path"] = "images/" + jobs.id + ".jpg"
    jobs["file_bytes"] = [(P2 / p).stat().st_size for p in jobs.path]
    jobs.drop(columns="src_path").to_csv(P2 / "meta" / "dataset.csv", index=False)
    print(jobs.groupby(["kind", "split"]).size().unstack())
    print("final quality by class:", jobs.groupby("label").final_quality.agg(["mean", "min", "max"]).round(1).to_dict())


if __name__ == "__main__":
    main()
