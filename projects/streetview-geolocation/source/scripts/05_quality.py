"""Step 5: simple per-photo quality numbers for EDA.

brightness   mean gray level 0-255 (very low -> night / tunnel)
contrast     std of gray level
blur         variance of the Laplacian (low -> blurry)
saturation   mean HSV saturation
colorfulness Hasler-Suesstrunk colorfulness
dhash        64-bit difference hash (identical hash -> near-duplicate photo)

Output: data/osv50/meta/quality.csv
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "data" / "osv50"
META = ROOT / "meta"


def dhash(gray):
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


def measure(rel):
    img = cv2.imread(str(ROOT / rel), cv2.IMREAD_COLOR)
    if img is None:
        return dict(brightness=np.nan)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    b, g, r = [c.astype(np.float32) for c in cv2.split(img)]
    rg, yb = r - g, 0.5 * (r + g) - b
    return dict(
        brightness=float(gray.mean()),
        contrast=float(gray.std()),
        blur=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        saturation=float(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1].mean()),
        colorfulness=float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean())),
        dhash=dhash(gray),
        height=img.shape[0], width=img.shape[1],
    )


df = pd.read_csv(META / "index.csv", dtype={"id": str})
with ThreadPoolExecutor(16) as ex:
    q = pd.DataFrame(list(ex.map(measure, df["path"], chunksize=256)))
q.insert(0, "id", df["id"].values)

# Rough flags; thresholds are first guesses to be checked by eye in the EDA notebook.
q["flag_dark"] = q["brightness"] < 40
q["flag_blurry"] = q["blur"] < q["blur"].quantile(0.02)
q["dup_group_size"] = q.groupby("dhash")["id"].transform("size")
q.to_csv(META / "quality.csv", index=False)

print(q[["brightness", "contrast", "blur", "saturation", "colorfulness"]].describe().round(1).to_string())
print(f"dark: {q.flag_dark.sum():,}  blurry: {q.flag_blurry.sum():,}  "
      f"in duplicate-hash groups: {(q.dup_group_size > 1).sum():,}")
