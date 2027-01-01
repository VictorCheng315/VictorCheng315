"""Step 1: read OSV-5M train.csv straight from Hugging Face, choose 50 countries, and sample
3,000 photos per country with a CAP PER PHOTOGRAPHER.

Why the cap: OSV-5M is crowd-sourced and very concentrated. In some countries one person took
most of the photos. Without a cap, a photographer-grouped split leaves such countries with a
single training photographer (Morocco, Moldova in our first version), so the model learns one car
and camera instead of the country. With the cap, no photographer contributes more than
MAX_PER_PHOTOGRAPHER photos (10%) to any country.

Country rule: go down the countries by photo count; a country qualifies if it can still fill
PER_COUNTRY photos under the cap; stop at N_COUNTRIES. (This replaces the earlier hand-made
"drop Pakistan" decision with one rule applied to every country.)

Outputs (data/osv50/meta/):
  train_country_counts.csv      photos per country in the full 4.9M train set
  full_photographer_stats.csv   per country, full dataset: photos, photographers, top photographer share
  selection_log.csv             every country considered: qualified or not, and why
  selected.csv                  metadata for the sampled photos
"""
import time
from pathlib import Path

import pandas as pd

PER_COUNTRY = 3000
MAX_PER_PHOTOGRAPHER = 300        # 10% of PER_COUNTRY
N_COUNTRIES = 50
SEED = 42
URL = "https://huggingface.co/datasets/osv5m/osv5m/resolve/main/train.csv"

OUT = Path(__file__).resolve().parents[1] / "data" / "osv50" / "meta"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = OUT / "_train_slim.parquet"   # local copy of the needed columns, so re-runs skip the 4-min download

COLS = ["id", "latitude", "longitude", "country", "region", "sub-region", "city",
        "climate", "land_cover", "drive_side", "road_index", "soil", "dist_sea",
        "sequence", "captured_at", "creator_id", "creator_username"]
DTYPES = {"id": str, "sequence": str, "creator_id": str, "creator_username": str,
          "captured_at": str, "country": str, "region": str, "sub-region": str, "city": str}

t = time.time()
if CACHE.exists():
    df = pd.read_parquet(CACHE)
else:
    chunks = []
    for ch in pd.read_csv(URL, usecols=COLS, dtype=DTYPES, chunksize=500_000):
        chunks.append(ch)
        print(f"  read {sum(len(c) for c in chunks):,} rows  ({time.time() - t:.0f}s)", flush=True)
    df = pd.concat(chunks, ignore_index=True)
    del chunks
    try:
        df.to_parquet(CACHE, index=False)
    except Exception as e:  # pyarrow missing: just skip the cache
        print("  (no parquet cache:", e, ")")
print(f"train.csv: {len(df):,} rows ({time.time() - t:.0f}s)")
assert df["id"].is_unique

# Photographer = creator_id; a photo without one is grouped by its drive (sequence).
df["owner"] = df["creator_id"].fillna("seq_" + df["sequence"].fillna(df["id"]))

counts = df["country"].value_counts()
counts.rename_axis("country").reset_index(name="n_train").to_csv(OUT / "train_country_counts.csv", index=False)

stats = df.groupby("country").agg(n_photos=("id", "size"), n_photographers=("owner", "nunique"))
stats["top1_share"] = df.groupby("country")["owner"].agg(lambda s: s.value_counts(normalize=True).iloc[0])
stats.sort_values("n_photos", ascending=False).to_csv(OUT / "full_photographer_stats.csv")

picked, log = [], []
for country in counts.index:
    if len(picked) == N_COUNTRIES:
        break
    g = df[df["country"] == country].sample(frac=1, random_state=SEED)       # shuffle
    pool = g.groupby("owner", sort=False).head(MAX_PER_PHOTOGRAPHER)          # cap each photographer
    ok = len(pool) >= PER_COUNTRY
    log.append({"country": country, "n_photos": len(g), "capped_pool": len(pool), "qualified": ok,
                "rank_by_count": int(counts.index.get_loc(country)) + 1})
    if ok:
        picked.append(pool.sample(n=PER_COUNTRY, random_state=SEED))
    else:
        print(f"  skip {country}: only {len(pool):,} photos left after the per-photographer cap")

pd.DataFrame(log).to_csv(OUT / "selection_log.csv", index=False)
sel = pd.concat(picked).drop(columns="owner").sort_values(["country", "id"]).reset_index(drop=True)
sel.to_csv(OUT / "selected.csv", index=False)

# Checks.
own = sel["creator_id"].fillna("seq_" + sel["sequence"].fillna(sel["id"]))
worst = sel.assign(owner=own).groupby(["country", "owner"]).size().max()
assert worst <= MAX_PER_PHOTOGRAPHER, worst
assert (sel["country"].value_counts() == PER_COUNTRY).all() and sel["country"].nunique() == N_COUNTRIES
print(f"Selected {len(sel):,} photos, {sel['country'].nunique()} countries, {own.nunique():,} photographers; "
      f"largest photographer-in-country = {worst} photos")
print("Countries (by count rank):", ", ".join(sorted(sel["country"].unique())))
