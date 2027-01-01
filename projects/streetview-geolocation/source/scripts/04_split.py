"""Step 4: train/val/test split (target 70/15/15 within every country).

split          grouped by photographer *within a country* (creator_id + country): all of one
               photographer's photos from one country are on the same side. This is the
               split everyone uses.
split_random   plain random split with the same ratios. Use it only for the "is the model
               cheating?" check (random vs grouped accuracy gap).

Why photographer + country and not photographer alone: a few photographers are huge
(the largest has 13k of our photos across 14 countries), so grouping by photographer alone
makes balanced splits impossible. The leak we care about is the same photographer's
car/camera in the same country on both sides; a photographer seen in Japan during
training does not help the model guess Germany at test time.

Method: per country, shuffle the groups, sort biggest first, and put each group into the
split that is furthest below its target. Big photographers end up in train.

Output: data/osv50/meta/splits.csv (id, country, creator_id, group, split, split_random)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
TARGET = {"train": 0.70, "val": 0.15, "test": 0.15}
META = Path(__file__).resolve().parents[1] / "data" / "osv50" / "meta"

df = pd.read_csv(META / "index.csv", dtype={"id": str, "creator_id": str, "sequence": str})
# A photo with no photographer ID is grouped by its drive (sequence) instead.
owner = df["creator_id"].fillna("seq_" + df["sequence"].fillna(df["id"]))
df["group"] = owner + "|" + df["country"]

rng = np.random.default_rng(SEED)
assign = {}
for country, cdf in df.groupby("country"):
    sizes = cdf["group"].value_counts()
    sizes = sizes.sample(frac=1, random_state=int(rng.integers(1 << 31)))  # random tie-breaks
    sizes = sizes.sort_values(ascending=False, kind="stable")
    total, filled = len(cdf), dict.fromkeys(TARGET, 0)
    for g, n in sizes.items():
        # Split with the largest shortfall vs its target count gets this group.
        s = max(TARGET, key=lambda k: TARGET[k] * total - filled[k])
        assign[g] = s
        filled[s] += n
df["split"] = df["group"].map(assign)

tr, rest = train_test_split(df.index, test_size=0.30, stratify=df["country"], random_state=SEED)
va, te = train_test_split(rest, test_size=0.50, stratify=df.loc[rest, "country"], random_state=SEED)
df["split_random"] = "train"
df.loc[va, "split_random"] = "val"
df.loc[te, "split_random"] = "test"

# Sanity checks.
assert df.groupby("group")["split"].nunique().max() == 1
share = pd.crosstab(df["country"], df["split"], normalize="index")[["train", "val", "test"]]
print("Overall:", df["split"].value_counts(normalize=True).round(3).to_dict())
print("Per-country share, min / max:")
print(share.agg(["min", "max"]).round(3).to_string())
off = share[(share["test"] < 0.12) | (share["val"] < 0.12)]
print(f"Countries with val or test below 12%: {len(off)}")
if len(off):
    print(off.round(3).to_string())
# How many photographers per country end up in test (more = more varied test set).
n_groups = df[df["split"] == "test"].groupby("country")["group"].nunique()
print(f"Test photographers per country: min {n_groups.min()}, median {int(n_groups.median())}")
pd.crosstab(df["country"], df["split"]).to_csv(META / "split_counts_by_country.csv")

df[["id", "country", "creator_id", "group", "split", "split_random"]].to_csv(META / "splits.csv", index=False)
print(f"Saved {len(df):,} rows -> {META / 'splits.csv'}")
