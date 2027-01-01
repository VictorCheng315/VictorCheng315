"""Step 3: fetch only the selected photos from the remote zips (HTTP byte ranges),
shrink them to 256 px on the short side, and save as JPEG.

The 246 GB of zips are never downloaded; each photo costs ~57 KB of traffic.
Resumable: photos already on disk are skipped.

Output: data/osv50/images/<country>/<id>.jpg and data/osv50/meta/index.csv
High-resolution copy for the strong-backbone fine-tune (same photos, same ids):
  python scripts/03_download.py --short-side 512 --out images512   (index written to meta/index_images512.csv)
"""
import argparse
import io
import struct
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

SHORT_SIDE = 256
QUALITY = 90
WORKERS = 64
BASE = "https://huggingface.co/datasets/osv5m/osv5m/resolve/main/images/train/{:02d}.zip"

ROOT = Path(__file__).resolve().parents[1] / "data" / "osv50"
META, IMG = ROOT / "meta", ROOT / "images"

_local = threading.local()
_urls, _url_lock = {}, threading.Lock()


def session():
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
    return _local.s


def cdn_url(shard, refresh=False):
    """Resolve the HF URL once per shard to its signed CDN URL (avoids hub rate limits)."""
    with _url_lock:
        if refresh or shard not in _urls:
            r = requests.head(BASE.format(shard), allow_redirects=True, timeout=30)
            r.raise_for_status()
            _urls[shard] = r.url
        return _urls[shard]


def get_range(shard, start, end):
    for attempt in range(6):
        try:
            r = session().get(cdn_url(shard, refresh=attempt > 0),
                              headers={"Range": f"bytes={start}-{end - 1}"}, timeout=60)
            if r.status_code == 206:
                return r.content
            raise IOError(f"HTTP {r.status_code}")
        except Exception:
            if attempt == 5:
                raise
            time.sleep(min(30, 2 ** attempt))


def fetch_member(shard, offset, name_len, size, ctype):
    # Local file header is 30 bytes + name + extra; ask for a little slack for the extra field.
    buf = get_range(shard, offset, offset + 30 + name_len + size + 256)
    assert buf[:4] == b"PK\x03\x04", "bad local header"
    n, m = struct.unpack("<HH", buf[26:30])
    start = 30 + n + m
    if start + size > len(buf):  # unusually large extra field: fetch the exact range
        buf = get_range(shard, offset, offset + start + size)
    data = buf[start:start + size]
    if ctype == 8:
        data = zlib.decompress(data, -15)
    return data


def process(row):
    out = IMG / row.country / f"{row.id}.jpg"  # IMG / SHORT_SIDE may be overridden in main()
    if out.exists():
        return row.id, "skip", None
    data = fetch_member(row.shard, row.header_offset, len(row.member.encode()), row.size, row.compress_type)
    im = Image.open(io.BytesIO(data))
    orig = im.size
    if min(orig) // 2 >= SHORT_SIDE:
        im.draft("RGB", (orig[0] // 2, orig[1] // 2))  # fast DCT-domain downscale for JPEGs
    im = im.convert("RGB")
    s = SHORT_SIDE / min(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    im.save(tmp, "JPEG", quality=QUALITY)
    tmp.replace(out)
    return row.id, "ok", (orig, im.size)


def main():
    global SHORT_SIDE, IMG
    ap = argparse.ArgumentParser()
    ap.add_argument("--short-side", type=int, default=SHORT_SIDE)
    ap.add_argument("--out", default="images")
    a = ap.parse_args()
    SHORT_SIDE, IMG = a.short_side, ROOT / a.out
    sel = pd.read_csv(META / "selected.csv", dtype={"id": str})
    idx = pd.read_csv(META / "shard_index.csv", dtype={"id": str})
    jobs = sel[["id", "country"]].merge(idx, on="id", how="left")
    missing = jobs["shard"].isna().sum()
    print(f"{len(jobs):,} photos to fetch; {missing} not found in any zip")
    jobs = jobs.dropna(subset=["shard"]).astype({"shard": int, "header_offset": int, "size": int,
                                                  "compress_type": int})
    t, done, fails, sizes = time.time(), 0, [], {}
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(process, r): r.id for r in jobs.itertuples(index=False)}
        for f in as_completed(futs):
            try:
                pid, status, info = f.result()
                if info:
                    sizes[pid] = info
            except Exception as e:
                fails.append((futs[f], repr(e)))
            done += 1
            if done % 2000 == 0:
                rate = done / (time.time() - t)
                print(f"  {done:,}/{len(jobs):,}  {rate:.0f}/s  eta {(len(jobs) - done) / rate / 60:.1f} min"
                      f"  fails {len(fails)}", flush=True)
    if fails:
        pd.DataFrame(fails, columns=["id", "error"]).to_csv(META / "download_failures.csv", index=False)

    # Manifest of what is actually on disk.
    sel["path"] = a.out + "/" + sel["country"] + "/" + sel["id"] + ".jpg"
    sel = sel[[(ROOT / p).exists() for p in sel["path"]]]
    sel.to_csv(META / ("index.csv" if a.out == "images" else f"index_{a.out}.csv"), index=False)
    print(f"Done in {(time.time() - t) / 60:.1f} min: {len(sel):,} photos on disk, {len(fails)} failures")


if __name__ == "__main__":
    main()
