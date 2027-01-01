"""Load the fine-tuned (or zero-shot) CLIP country classifier and run it on PIL images of the exact view the model
sees (p1_common.eval_transform: resize short side to SIZE, centre crop SIZE). Used by the analysis scripts.

The model is chosen with the environment variable P1_MODEL (default clip_b16, the original behaviour):
  clip_b16    fine-tuned CLIP ViT-B/16, 224 px view of the 256 px photos (images/)
  streetclip  fine-tuned StreetCLIP ViT-L/14, 336 px view of the 512 px photos (images512/)
Both views cover the same field of view (short side resized, centre square crop), so the segmentation masks cached
on the 224 view (x00_segment) are mapped onto the model view with to_view() (nearest-neighbour resize).
Analysis outputs get the suffix out_suffix() ("" for clip_b16, "_streetclip" for StreetCLIP), so results of the two
models never overwrite each other. Example: P1_MODEL=streetclip python scripts/x03b_occlusion_random_ctrl.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parent))
from device import get_device
from p1_common import CKPT, CLIP_MEAN, CLIP_STD, COUNTRIES, DATA, LEFT_HAND
from p1_30_finetune import STREETCLIP_ID, ClipClassifier

SPECS = {"clip_b16": {"hub": None, "ckpt": "clip_b16_finetune.pt", "size": 224, "images": "images", "suffix": ""},
         "streetclip": {"hub": STREETCLIP_ID, "ckpt": "streetclip_finetune_336.pt", "size": 336, "images": "images512",
                        "suffix": "_streetclip"}}
P1_MODEL = os.environ.get("P1_MODEL", "clip_b16")
if P1_MODEL not in SPECS:
    sys.exit(f"P1_MODEL must be one of {sorted(SPECS)}, got {P1_MODEL!r}")
SPEC = SPECS[P1_MODEL]
SIZE = SPEC["size"]
VIEW224 = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224)])  # segmentation grid
VIEW = T.Compose([T.Resize(SIZE, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(SIZE)])  # model view
NORM = T.Compose([T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD)])
LEFT_IDX = np.array([COUNTRIES.index(c) for c in sorted(LEFT_HAND)])


def image_path(rel):
    """Index path (images/<CC>/<id>.jpg) -> file of the selected model's image copy."""
    return DATA / rel.replace("images/", SPEC["images"] + "/", 1)


def to_view(mask):
    """Boolean mask on the 224 segmentation grid -> mask on the model view (identity for clip_b16)."""
    if mask.shape[0] == SIZE:
        return mask
    from PIL import Image
    return np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((SIZE, SIZE), Image.NEAREST)) > 0


def out_suffix():
    return SPEC["suffix"]


def load_classifier(finetuned=True):
    m = ClipClassifier() if SPEC["hub"] is None else ClipClassifier(SPEC["hub"])
    if finetuned:
        m.load_state_dict(torch.load(CKPT / SPEC["ckpt"], map_location="cpu"))
    dev = get_device()
    return m.to(dev).eval(), dev


@torch.no_grad()
def log_probs(model, dev, views, batch=64):
    """views: list of PIL SIZExSIZE images (or uint8 HxWx3 arrays). Returns (n, 50) log-probabilities."""
    out = []
    for s in range(0, len(views), batch):
        x = torch.stack([NORM(v) for v in views[s:s + batch]]).to(dev)
        out.append(torch.log_softmax(model(x).float(), -1).cpu().numpy())
    return np.concatenate(out)
