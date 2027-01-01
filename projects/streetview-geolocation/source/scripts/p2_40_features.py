"""Problem 2, step 4: frozen features for every image in data/p2/meta/dataset.csv (same row order).

clip_b16_pre   CLIP ViT-B/16 pooled image features (768-d) for the UnivFD-style detector
fft_radial     azimuthally averaged log power spectrum (128 bins) of the grey image: our own code,
               after Durall et al. (CVPR 2020), who showed up-sampling layers leave spectral traces

Detection relies on pixel-level traces, so images are CENTER-CROPPED to 224 WITHOUT RESIZING
(resizing would smooth those traces away). The FFT uses the full 256x256 image.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from p1_common import CLIP_MEAN, CLIP_STD, PROJECT

P2 = PROJECT / "data" / "p2"
FEATS = P2 / "features"


class P2Images(Dataset):
    def __init__(self, paths, tf):
        self.paths, self.tf = list(paths), tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(P2 / self.paths[i]).convert("RGB")), 0


def radial_spectrum(path, n_bins=128):
    g = np.asarray(Image.open(P2 / path).convert("L"), dtype=np.float64)
    g = g - g.mean()
    f = np.fft.fftshift(np.fft.fft2(g))
    p = np.log1p(np.abs(f) ** 2)
    h, w = p.shape
    y, x = np.indices(p.shape)
    r = np.hypot(y - h / 2, x - w / 2)
    bins = np.minimum((r / r.max() * n_bins).astype(int), n_bins - 1)
    return np.bincount(bins.ravel(), weights=p.ravel(), minlength=n_bins) / np.bincount(bins.ravel(), minlength=n_bins)


def main():
    FEATS.mkdir(parents=True, exist_ok=True)
    ds = pd.read_csv(P2 / "meta" / "dataset.csv")
    with ThreadPoolExecutor(12) as ex:
        fft = np.stack(list(ex.map(radial_spectrum, ds.path)))
    np.save(FEATS / "fft_radial.npy", fft.astype(np.float32))
    print("fft", fft.shape)

    from transformers import CLIPModel
    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch16").cuda().eval()
    tf = T.Compose([T.CenterCrop(224), T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD)])
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, _ in DataLoader(P2Images(ds.path, tf), batch_size=256, num_workers=8):
            out.append(clip.vision_model(pixel_values=x.cuda()).pooler_output.float().cpu().numpy())
    pre = np.concatenate(out)
    np.save(FEATS / "clip_b16_pre.npy", pre.astype(np.float16))
    print("clip", pre.shape, "NaN:", np.isnan(pre).any())


if __name__ == "__main__":
    main()
