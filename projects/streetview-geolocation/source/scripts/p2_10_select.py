"""Problem 2, step 1: choose the real photos and write the generation jobs.

Per country (50 countries):
  200 REAL photos, sampled from the Problem 1 splits: 140 train / 30 val / 30 test.
      Half of them (70/15/15) are also used as img2img sources ("paired").
  100 EASY fakes: SDXL-Turbo text-to-image from a country prompt; split 70/15/15 at random.
  100 HARD fakes: SDXL-Turbo img2img (1 of 4 steps re-generated) from a paired real photo. Each hard fake inherits its source
      photo's split, so a test-set fake never has its source photo in training.
   20 HELD-OUT fakes: Kandinsky 2.2 text-to-image (a different model family), TEST ONLY.
Totals: 10,000 real + 10,000 fakes for train/val/test, plus 1,000 held-out fakes.

Prompts combine 4 views x 6 scenes x 6 conditions, so the detector cannot learn one prompt style.

Output: data/p2/meta/jobs.csv (one row per image: id, kind, country, split, prompt, seed, source_id, strength)
"""
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from p1_common import COUNTRY_NAMES, COUNTRIES, PROJECT, load_meta

P2 = PROJECT / "data" / "p2"
SEED = 7
N_REAL = {"train": 140, "val": 30, "test": 30}      # per country
N_EASY, N_HARD, N_HELDOUT = 100, 100, 20             # per country
SPLIT_OF_EASY = ["train"] * 70 + ["val"] * 15 + ["test"] * 15

VIEWS = ["a dashcam photo", "a Google Street View photo", "a street-level photo",
         "a photo taken from a car"]
# ("a smartphone photo ..." was dropped: the generators drew a phone into the scene.)
SCENES = ["of a rural road", "of a residential street", "of a highway", "of a small town main street",
          "of a road through farmland", "of a city street"]
CONDITIONS = ["on a sunny day", "on an overcast day", "in the late afternoon", "after rain", "in summer",
              "in autumn"]
COMBOS = list(itertools.product(VIEWS, SCENES, CONDITIONS))        # 144 prompt variants
I2I_STRENGTHS = [0.25]   # = 1 of 4 SDXL-Turbo steps. Measured on 16 photos: CLIP cosine to the source 0.885
# (min 0.809), i.e. the same scene re-rendered. 2 of 4 steps drifted (mean 0.794, min 0.583, below the
# 0.668 of two unrelated real photos), so it no longer counts as "almost the same scene".


def prompt_for(country, combo):
    v, s, c = combo
    return f"{v} {s} in {COUNTRY_NAMES[country]}, {c}, realistic photograph"


def main():
    rng = np.random.default_rng(SEED)
    df = load_meta()
    rows = []
    for country in COUNTRIES:
        # ---- real photos (and which of them are img2img sources) ------------------
        paired = []
        for split, n in N_REAL.items():
            pool = df[(df.country == country) & (df.split == split)]
            pick = pool.sample(n, random_state=int(rng.integers(1 << 31)))
            for k, r in enumerate(pick.itertuples()):
                is_src = k < n // 2
                rows.append(dict(id=f"real_{r.id}", kind="real", country=country, split=split, prompt="",
                                 seed=-1, source_id=r.id, strength=np.nan, paired=is_src))
                if is_src:
                    paired.append((r.id, split))
        # ---- easy fakes: text-to-image ------------------------------------------
        combos = rng.permutation(len(COMBOS))
        splits = rng.permutation(SPLIT_OF_EASY)
        for k in range(N_EASY):
            rows.append(dict(id=f"easy_{country}_{k:03d}", kind="easy", country=country, split=splits[k],
                             prompt=prompt_for(country, COMBOS[combos[k % len(COMBOS)]]),
                             seed=int(rng.integers(1 << 31)), source_id="", strength=np.nan, paired=False))
        # ---- hard fakes: img2img from the paired real photos ---------------------
        assert len(paired) == N_HARD
        for k, (src, split) in enumerate(paired):
            rows.append(dict(id=f"hard_{country}_{k:03d}", kind="hard", country=country, split=split,
                             prompt=f"a street view photo in {COUNTRY_NAMES[country]}, realistic photograph",
                             seed=int(rng.integers(1 << 31)), source_id=src,
                             strength=float(rng.choice(I2I_STRENGTHS)), paired=False))
        # ---- held-out generator, test only ---------------------------------------
        combos = rng.permutation(len(COMBOS))
        for k in range(N_HELDOUT):
            rows.append(dict(id=f"heldout_{country}_{k:03d}", kind="heldout", country=country, split="test",
                             prompt=prompt_for(country, COMBOS[combos[k]]), seed=int(rng.integers(1 << 31)),
                             source_id="", strength=np.nan, paired=False))

    jobs = pd.DataFrame(rows)
    (P2 / "meta").mkdir(parents=True, exist_ok=True)
    jobs.to_csv(P2 / "meta" / "jobs.csv", index=False)

    # Checks.
    assert jobs.id.is_unique
    real = jobs[jobs.kind == "real"]
    hard = jobs[jobs.kind == "hard"]
    src_split = real.set_index("source_id").split
    assert (hard.source_id.map(src_split) == hard.split).all(), "hard fake split != source split"
    assert real.source_id.isin(df.id).all() and real.source_id.is_unique
    assert (real.split.values == df.set_index("id").loc[real.source_id, "split"].values).all()
    print(pd.crosstab(jobs.kind, jobs.split))
    print("per-country counts identical:", jobs.groupby(["kind", "country"]).size().groupby("kind").nunique().eq(1).all())
    print("example prompts:", *jobs[jobs.kind == "easy"].prompt.sample(3, random_state=0), sep="\n  ")


if __name__ == "__main__":
    main()
