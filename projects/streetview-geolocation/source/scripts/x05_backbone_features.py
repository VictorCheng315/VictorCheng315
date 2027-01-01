"""E5: frozen image features from additional backbones for linear-probe contrasts (see analysis/DESIGN.md E5).

Contrast 1 (geo-specialised pretraining): CLIP ViT-L/14-336 vs StreetCLIP, both at 336 px.
Contrast 2 (no text supervision): CLIP ViT-L/14 vs DINOv2 ViT-L/14, both at 224 px.
Pre-processing mirrors the original pipeline (resize short side, centre crop) at each model's resolution, with each
model's own normalisation. Feature = pooled output (CLIP: post-layernorm CLS before projection; DINOv2: CLS).
Rows follow data/osv50/meta/index.csv. Output: data/osv50/features/<name>.npy (float16). Resumable per model.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from device import get_device

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "osv50"
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
DINO_MEAN, DINO_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
MODELS = [  # name, hf id, size, mean, std, kind
    ("clip_l14_224", "openai/clip-vit-large-patch14", 224, CLIP_MEAN, CLIP_STD, "clip"),
    ("dinov2_l14_224", "facebook/dinov2-large", 224, DINO_MEAN, DINO_STD, "dino"),
    ("clip_l14_336", "openai/clip-vit-large-patch14-336", 336, CLIP_MEAN, CLIP_STD, "clip"),
    ("streetclip_336", "geolocal/StreetCLIP", 336, CLIP_MEAN, CLIP_STD, "clip"),
]


class Images(Dataset):
    def __init__(self, paths, tf):
        self.paths, self.tf = list(paths), tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(DATA / self.paths[i]).convert("RGB"))


def main(only=None):
    dev = get_device()
    paths = pd.read_csv(DATA / "meta" / "index.csv").path.tolist()
    for name, hf, size, mean, std, kind in MODELS:
        out = DATA / "features" / f"{name}.npy"
        if out.exists() or (only and name not in only):
            continue
        from transformers import AutoModel, CLIPVisionModel
        model = (CLIPVisionModel if kind == "clip" else AutoModel).from_pretrained(hf).to(dev).half().eval()
        tf = T.Compose([T.Resize(size, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(size),
                        T.ToTensor(), T.Normalize(mean, std)])
        # Chunked and resumable: 10k-image parts in data/osv50/features/_parts/<name>_<k>.npy
        parts = DATA / "features" / "_parts"
        parts.mkdir(parents=True, exist_ok=True)
        t0, step = time.time(), 10_000
        with torch.no_grad():
            for k, s in enumerate(range(0, len(paths), step)):
                part = parts / f"{name}_{k:02d}.npy"
                if part.exists():
                    continue
                dl = DataLoader(Images(paths[s:s + step], tf), batch_size=64, num_workers=4)
                chunk = [model(pixel_values=x.to(dev).half()).pooler_output.float().cpu().numpy() for x in dl]
                np.save(part, np.concatenate(chunk).astype(np.float16))
                print(f"{name}: {min(s + step, len(paths))}/{len(paths)} ({time.time() - t0:.0f}s)", flush=True)
        f = np.concatenate([np.load(parts / f"{name}_{k:02d}.npy") for k in range(-(-len(paths) // step))])
        assert f.shape[0] == len(paths) and np.isfinite(f).all(), "bad feature matrix"
        np.save(out, f)
        print(f"{name}: saved {f.shape} in {(time.time() - t0) / 60:.1f} min", flush=True)
        del model
        torch.mps.empty_cache() if dev.type == "mps" else None


if __name__ == "__main__":
    main(sys.argv[1:] or None)
