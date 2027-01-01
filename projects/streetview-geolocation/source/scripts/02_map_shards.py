"""Step 2: read only the table of contents (central directory) of each of the 98 remote
train zips, so we know which zip holds each photo and at which byte offset.
No image data is downloaded here (~3-4 MB per zip).

Output: data/osv50/meta/shard_index.csv  (id, shard, member, header_offset, size, compress_type)
"""
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from huggingface_hub import HfFileSystem

N_SHARDS = 98
OUT = Path(__file__).resolve().parents[1] / "data" / "osv50" / "meta"


def list_shard(i):
    fs = HfFileSystem()
    path = f"datasets/osv5m/osv5m/images/train/{i:02d}.zip"
    for attempt in range(5):
        try:
            with fs.open(path, "rb", block_size=4 << 20) as f:
                z = zipfile.ZipFile(f)
                rows = [(Path(zi.filename).stem, i, zi.filename, zi.header_offset,
                         zi.compress_size, zi.compress_type)
                        for zi in z.infolist() if zi.filename.endswith(".jpg")]
            return rows
        except Exception as e:  # network hiccup: retry with backoff
            print(f"shard {i:02d} attempt {attempt + 1} failed: {e}", flush=True)
            time.sleep(2 ** attempt)
    raise RuntimeError(f"shard {i:02d} failed")


t = time.time()
rows = []
with ThreadPoolExecutor(8) as ex:
    for k, r in enumerate(ex.map(list_shard, range(N_SHARDS)), 1):
        rows.extend(r)
        if k % 10 == 0:
            print(f"  {k}/{N_SHARDS} shards listed ({time.time() - t:.0f}s)", flush=True)

idx = pd.DataFrame(rows, columns=["id", "shard", "member", "header_offset", "size", "compress_type"])
idx.to_csv(OUT / "shard_index.csv", index=False)
print(f"{len(idx):,} images indexed in {time.time() - t:.0f}s; "
      f"compress types: {idx['compress_type'].value_counts().to_dict()}")
