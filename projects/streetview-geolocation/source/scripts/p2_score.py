"""Score arbitrary 256x256 JPEGs with the three Problem-2 detectors, exactly as in training/evaluation.

CLIP + LR : CLIP ViT-B/16 vision tower, centre 224 crop, pooler output -> saved scaler + logistic regression
ResNet-50 : fine-tuned checkpoint (single logit), centre 224 crop, ImageNet normalisation
FFT + LR  : radial log-power spectrum of the grey image (128 bins) -> saved scaler + logistic regression
CommFor   : external reference, Community Forensics ViT-S/16-384 (Park & Owens, CVPR 2025; OwensLab/commfor-model-384,
            MIT), zero-shot, their test transform: resize 440, centre crop 384, ImageNet normalisation, sigmoid.
            Re-implemented here (timm ViT + 1-logit head) instead of importing their repository.
Usage: `score_paths(list_of_paths) -> DataFrame[path, clip_linear, resnet50_finetune, fft_linear]`.
`python scripts/p2_score.py --parity` re-scores 600 stored test images and compares with the saved predictions.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parent))
from device import get_device

ROOT = Path(__file__).resolve().parents[1]
P2 = ROOT / "data" / "p2"
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def radial_spectrum(path, n_bins=128):  # identical to p2_40_features.radial_spectrum, for an absolute path
    g = np.asarray(Image.open(path).convert("L"), dtype=np.float64)
    g = g - g.mean()
    p = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(g))) ** 2)
    h, w = p.shape
    y, x = np.indices(p.shape)
    r = np.hypot(y - h / 2, x - w / 2)
    bins = np.minimum((r / r.max() * n_bins).astype(int), n_bins - 1)
    return np.bincount(bins.ravel(), weights=p.ravel(), minlength=n_bins) / np.bincount(bins.ravel(), minlength=n_bins)


class Paths(Dataset):
    def __init__(self, paths, tf):
        self.paths, self.tf = list(paths), tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB"))


class Detectors:
    def __init__(self):
        from transformers import CLIPVisionModel
        self.dev = get_device()
        self.clip = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch16").to(self.dev).eval()
        rn = torchvision.models.resnet50()
        rn.fc = nn.Linear(rn.fc.in_features, 1)
        rn.load_state_dict(torch.load(ROOT / "checkpoints" / "p2_resnet50.pt", map_location="cpu"))
        self.rn = rn.to(self.dev).eval()
        self.lr = {k: joblib.load(ROOT / "checkpoints" / f"p2_{k}.joblib") for k in ["clip_linear", "fft_linear"]}
        self.tf_clip = T.Compose([T.CenterCrop(224), T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD)])
        self.tf_rn = T.Compose([T.CenterCrop(224), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    @torch.no_grad()
    def clip_features(self, paths):
        out = [self.clip(pixel_values=x.to(self.dev)).pooler_output.float().cpu().numpy()
               for x in DataLoader(Paths(paths, self.tf_clip), batch_size=64, num_workers=4)]
        return np.concatenate(out)

    @torch.no_grad()
    def resnet(self, paths):
        out = [torch.sigmoid(self.rn(x.to(self.dev))).squeeze(1).float().cpu().numpy()
               for x in DataLoader(Paths(paths, self.tf_rn), batch_size=64, num_workers=4)]
        return np.concatenate(out)

    @torch.no_grad()
    def commfor(self, paths):
        if not hasattr(self, "cf"):
            import timm
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file
            vit = timm.create_model("vit_small_patch16_384.augreg_in21k_ft_in1k", pretrained=False, num_classes=1)
            sd = {k.removeprefix("vit."): v for k, v in load_file(hf_hub_download("OwensLab/commfor-model-384", "model.safetensors")).items()}
            vit.load_state_dict(sd)
            self.cf = vit.to(self.dev).eval()
            self.tf_cf = T.Compose([T.Resize(440), T.CenterCrop(384), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
        out = [torch.sigmoid(self.cf(x.to(self.dev))).squeeze(1).float().cpu().numpy()
               for x in DataLoader(Paths(paths, self.tf_cf), batch_size=32, num_workers=4)]
        return np.concatenate(out)

    def lr_score(self, name, X):
        d = self.lr[name]
        return d["model"].predict_proba(d["scaler"].transform(X.astype(np.float64)))[:, 1]

    def score_paths(self, paths, external=False):
        paths = [str(p) for p in paths]
        clipf = self.clip_features(paths).astype(np.float16).astype(np.float64)  # stored features were float16
        fft = np.stack([radial_spectrum(p) for p in paths]).astype(np.float32)
        return pd.DataFrame({"path": paths, "clip_linear": self.lr_score("clip_linear", clipf),
                             "resnet50_finetune": self.resnet(paths), "fft_linear": self.lr_score("fft_linear", fft),
                             **({"commfor": self.commfor(paths)} if external else {})})


def parity():
    from sklearn.metrics import roc_auc_score
    ds = pd.read_csv(P2 / "meta" / "dataset.csv")
    te = ds[ds.split == "test"].groupby("kind").sample(150, random_state=0)
    sc = Detectors().score_paths([P2 / p for p in te.path])
    for det in ["clip_linear", "resnet50_finetune", "fft_linear"]:
        st = pd.read_csv(P2 / "meta" / f"preds_{det}.csv").set_index("id").p_fake.loc[te.id].values
        new = sc[det].values
        logit = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
        r = np.corrcoef(logit(st), logit(new))[0, 1]
        print(f"{det}: max |dp| {np.abs(st - new).max():.4f}, logit corr {r:.5f}, "
              f"AUC stored {roc_auc_score(te.label, st):.4f} vs new {roc_auc_score(te.label, new):.4f}")


if __name__ == "__main__":
    if "--parity" in sys.argv:
        parity()
