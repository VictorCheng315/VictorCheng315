"""Problem 2, step 7: how well do image generators picture each country?

Runs the best Problem 1 model (fine-tuned CLIP ViT-B/16, checkpoints/clip_b16_finetune.pt) on
  * the text-to-image fakes: SDXL-Turbo "easy" (5,000; 100 per country) and Kandinsky "heldout" (1,000; 20 per country)
  * the real photos of the Problem 2 set (10,000), as the baseline under the SAME processing (256x256 JPEG)
and records the predicted country. A fake "looks like" its country if the model predicts the prompted country.
(The hard img2img fakes are left out: they keep the real photo's scene, so they say nothing about how the
generator imagines a country.)

Note: Problem 2 real photos were sampled from all three Problem 1 splits, so 70% of them were seen when the
country model was trained. For a clean baseline the notebook uses only the real photos from the TEST split.

Output: data/p2/meta/country_of_images.csv (id, kind, split, country, pred, p_true, top3)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from p1_common import CKPT, CLIP_MEAN, CLIP_STD, COUNTRIES, PROJECT, PhotoDataset, eval_transform
from p1_30_finetune import ClipClassifier, predict

P2 = PROJECT / "data" / "p2"


def main():
    ds = pd.read_csv(P2 / "meta" / "dataset.csv")
    ds = ds[ds.kind.isin(["real", "easy", "heldout"])].reset_index(drop=True)
    ds["label_c"] = ds.country.map({c: i for i, c in enumerate(COUNTRIES)})
    model = ClipClassifier()
    model.load_state_dict(torch.load(CKPT / "clip_b16_finetune.pt", map_location="cpu"))
    model = model.cuda()
    # PhotoDataset reads paths relative to data/osv50, so pass paths relative to it.
    rel = ["../p2/" + p for p in ds.path]
    dl = DataLoader(PhotoDataset(rel, ds.label_c, eval_transform(CLIP_MEAN, CLIP_STD)), batch_size=128, num_workers=8)
    probs, y, _ = predict(model, dl)
    assert (y == ds.label_c.values).all()
    ds["pred"] = [COUNTRIES[i] for i in probs.argmax(1)]
    ds["p_true"] = probs[np.arange(len(ds)), ds.label_c.values]
    ds["top3"] = [",".join(COUNTRIES[j] for j in np.argsort(-p)[:3]) for p in probs]
    ds[["id", "kind", "split", "country", "pred", "p_true", "top3"]].to_csv(P2 / "meta" / "country_of_images.csv", index=False)
    for k, g in ds.groupby("kind"):
        sub = g if k != "real" else g[g.split == "test"]
        print(f"{k:8s} (n={len(sub)}): predicted as the intended country {np.mean(sub.pred == sub.country):.1%}")


if __name__ == "__main__":
    main()
