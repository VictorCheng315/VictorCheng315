"""Problem 2: fetch the ORIGINAL 512-px photos of the 5,000 img2img sources (byte ranges, as in 03_download.py).

Why: the first hard fakes were made from our 256-px copies upscaled to 512. One re-generated diffusion step
does not restore the lost detail, so those fakes came out much blurrier than real photos (median sharpness
220 vs 664; sharpness alone separated them with AUC 0.83). Real photos come from 512-px originals, so the
hard fakes must too.

Saves the untouched original bytes to data/p2/originals/<id>.jpg and checks that re-running our download step
(draft-halve + JPEG quality 90) on each original reproduces the stored copy.
"""
import io
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib

import numpy as np
import pandas as pd
from PIL import Image

from p1_common import DATA, PROJECT

dl = importlib.import_module("03_download")
P2 = PROJECT / "data" / "p2"
OUT = P2 / "originals"


def fetch(row):
    out = OUT / f"{row.id}.jpg"
    if not out.exists():
        data = dl.fetch_member(row.shard, row.header_offset, len(row.member.encode()), row.size, row.compress_type)
        out.write_bytes(data)
    return row.id


def stored_copy_from(original_bytes):
    im = Image.open(io.BytesIO(original_bytes))
    im.draft("RGB", (im.width // 2, im.height // 2))
    im = im.convert("RGB")
    s = 256 / min(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    b = io.BytesIO(); im.save(b, "JPEG", quality=90)
    return np.asarray(Image.open(io.BytesIO(b.getvalue())), dtype=np.float32)


def main():
    jobs = pd.read_csv(P2 / "meta" / "jobs.csv", dtype={"source_id": str})
    src = jobs[jobs.kind == "hard"].source_id.unique()
    si = pd.read_csv(DATA / "meta" / "shard_index.csv", dtype={"id": str})
    todo = si[si.id.isin(src)]
    assert len(todo) == len(src) == 5000, (len(todo), len(src))
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(32) as ex:
        list(ex.map(fetch, todo.itertuples(index=False)))
    # Check: originals reproduce our stored copies; all are 512 px on the short side.
    idx = pd.read_csv(DATA / "meta" / "index.csv", dtype={"id": str}).set_index("id")
    diffs, short = [], []
    for i in np.random.default_rng(0).choice(src, 200, replace=False):
        b = (OUT / f"{i}.jpg").read_bytes()
        short.append(min(Image.open(io.BytesIO(b)).size))
        mine = np.asarray(Image.open(DATA / idx.loc[i, "path"]).convert("RGB"), dtype=np.float32)
        again = stored_copy_from(b)
        diffs.append(np.abs(mine - again).mean() if mine.shape == again.shape else np.inf)
    print(f"{len(list(OUT.glob('*.jpg')))} originals on disk | short side values: {sorted(set(short))} | "
          f"re-processed vs stored copy: mean abs pixel diff max {max(diffs):.3f}")


if __name__ == "__main__":
    main()
