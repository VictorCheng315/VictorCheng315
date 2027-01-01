"""SEG: cache Mapillary-Vistas semantic segmentation (Mask2Former Swin-L) of the exact 224x224 view each model sees.

Sets:
  p1   E3 sample (20 unseen-creator test photos per country, seed 0) + E4 strata (all left-driving test photos and an
       equal-size random sample of right-driving test photos, seed 0)
  p2   Problem-2 test images (reals and fakes), centre 224 crop as the detectors see them
The segmenter sees the 224 view upsampled to 384 (its native size); labels are resized back to 224 (nearest).
Output: data/osv50/seg/<id>.npy (uint8 224x224 label map) and data/p2/seg/<id>.npy. Resumable.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from device import get_device
from p1_model import VIEW224 as VIEW  # masks always live on the 224 grid
from x01_unseen_photographer import ROOT, load_meta

HF = "facebook/mask2former-swin-large-mapillary-vistas-semantic"
GROUPS = {  # Mapillary Vistas v1.2 ids (config id2label)
    "traffic_signs": [46, 49, 50], "poles": [44, 45, 47], "lane_markings": [8, 23, 24],
    "road": [7, 10, 13, 14], "vegetation": [29, 30], "sky": [27], "buildings": [6, 17],
    "vehicles": [52, 54, 55, 56, 57, 59, 60, 61, 62], "ego_vehicle": [63, 64],
}


def p1_sets():
    _, test, _ = load_meta()
    from p1_common import LEFT_HAND
    e3 = test[test.subset == "unseen"].groupby("country", group_keys=False).sample(20, random_state=0)
    lh = test[test.country.isin(LEFT_HAND)]
    rh = test[~test.country.isin(LEFT_HAND)].sample(len(lh), random_state=0)
    return test, e3.index.tolist(), lh.index.tolist(), rh.index.tolist()


@torch.no_grad()
def segment(views, model, proc, dev):
    inp = proc(images=views, return_tensors="pt", size={"height": 384, "width": 384})
    out = model(pixel_values=inp.pixel_values.to(dev))
    cls = out.class_queries_logits.softmax(-1)[..., :-1]
    masks = out.masks_queries_logits.sigmoid()
    seg = torch.einsum("bqc,bqhw->bchw", cls, masks)
    seg = F.interpolate(seg, size=(224, 224), mode="bilinear", align_corners=False)
    return seg.argmax(1).byte().cpu().numpy()


def main(which):
    from transformers import Mask2FormerForUniversalSegmentation, Mask2FormerImageProcessor
    dev = get_device()
    proc = Mask2FormerImageProcessor.from_pretrained(HF)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(HF).to(dev).eval()
    if which == "p1":
        test, e3, lh, rh = p1_sets()
        ids = list(dict.fromkeys(e3 + lh + rh))
        paths = [ROOT / "data/osv50" / test.loc[i, "path"] for i in ids]
        out_dir = ROOT / "data/osv50/seg"
        view = VIEW
    else:
        ds = pd.read_csv(ROOT / "data/p2/meta/dataset.csv")
        ds = ds[ds.split == "test"]
        ids, paths = ds.id.tolist(), [ROOT / "data/p2" / p for p in ds.path]
        out_dir = ROOT / "data/p2/seg"
        import torchvision.transforms as T
        view = T.CenterCrop(224)
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [(i, p) for i, p in zip(ids, paths) if not (out_dir / f"{i}.npy").exists()]
    print(f"{which}: {len(ids)} images, {len(todo)} to segment", flush=True)
    import time
    t = time.time()
    for s in range(0, len(todo), 8):
        chunk = todo[s:s + 8]
        labs = segment([view(Image.open(p).convert("RGB")) for _, p in chunk], model, proc, dev)
        for (i, _), lab in zip(chunk, labs):
            np.save(out_dir / f"{i}.npy", lab)
        if s % 400 == 0:
            print(f"  {s + len(chunk)}/{len(todo)} {(s + len(chunk)) / (time.time() - t):.2f} img/s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
