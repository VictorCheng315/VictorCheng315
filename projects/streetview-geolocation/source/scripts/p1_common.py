"""Shared code for Problem 1 (country classification): data, transforms, metrics.

Design rules that come from the EDA:
* every image is resized and CENTER-CROPPED TO A SQUARE, so the 16:9 vs 4:3 aspect ratio
  (a camera fingerprint) is never visible to a model;
* NO horizontal flips anywhere: flipping swaps the driving side and mirrors sign text,
  which would destroy a real clue and invalidate the mirror test.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data" / "osv50"
FEATS = DATA / "features"
RESULTS = PROJECT / "results" / "problem1"
CKPT = PROJECT / "checkpoints"

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)

COUNTRY_NAMES = {
    'AR': 'Argentina', 'AT': 'Austria', 'AU': 'Australia', 'BE': 'Belgium', 'BG': 'Bulgaria',
    'BO': 'Bolivia', 'BR': 'Brazil', 'BY': 'Belarus', 'CA': 'Canada', 'CH': 'Switzerland', 'CL': 'Chile',
    'CO': 'Colombia', 'CY': 'Cyprus', 'CZ': 'Czechia', 'DE': 'Germany', 'DK': 'Denmark', 'EE': 'Estonia',
    'ES': 'Spain', 'FI': 'Finland', 'FR': 'France', 'GB': 'the United Kingdom', 'GR': 'Greece', 'HR': 'Croatia',
    'HU': 'Hungary', 'ID': 'Indonesia', 'IE': 'Ireland', 'IN': 'India', 'IT': 'Italy', 'JP': 'Japan',
    'LT': 'Lithuania', 'LV': 'Latvia', 'MA': 'Morocco', 'MX': 'Mexico', 'NL': 'the Netherlands', 'NO': 'Norway',
    'NZ': 'New Zealand', 'PE': 'Peru', 'PL': 'Poland', 'PT': 'Portugal', 'RO': 'Romania', 'RS': 'Serbia',
    'RU': 'Russia', 'SE': 'Sweden', 'SK': 'Slovakia', 'TH': 'Thailand', 'TN': 'Tunisia', 'TR': 'Turkey',
    'TW': 'Taiwan', 'US': 'the United States', 'ZA': 'South Africa'}
COUNTRIES = sorted(COUNTRY_NAMES)           # label index = position in this list
LEFT_HAND = {'AU', 'CY', 'GB', 'ID', 'IE', 'IN', 'JP', 'NZ', 'TH', 'ZA'}


def load_meta():
    """One row per photo, in a fixed order shared by every feature file and prediction file."""
    idx = pd.read_csv(DATA / "meta" / "index.csv", dtype={"id": str, "creator_id": str, "sequence": str})
    spl = pd.read_csv(DATA / "meta" / "splits.csv", dtype={"id": str})[["id", "group", "split", "split_random"]]
    df = idx.merge(spl, on="id").sort_values("id").reset_index(drop=True)
    assert sorted(df["country"].unique()) == COUNTRIES, "COUNTRY_NAMES does not match the countries in the data"
    df["label"] = df["country"].map({c: i for i, c in enumerate(COUNTRIES)})
    assert df["label"].notna().all() and len(df) == 150_000
    return df


def eval_transform(mean, std, size=224):
    return T.Compose([T.Resize(size, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(size),
                      T.ToTensor(), T.Normalize(mean, std)])


def train_transform(mean, std, size=224):
    # Square crops of 50-100% of the (square-cropped) area; mild colour jitter because the EDA
    # showed colour statistics follow cameras. No flips (see module docstring).
    # Photos are stored at 256 px short side: take the central 256x256 square, then a random square
    # sub-crop resized to 224 (never upsampling a 224 crop).
    big = round(size * 256 / 224)  # 256 for the original 224 recipe; same ratio at higher resolution
    return T.Compose([T.Resize(big, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(big),
                      T.RandomResizedCrop(size, scale=(0.4, 1.0), ratio=(1.0, 1.0),
                                          interpolation=T.InterpolationMode.BICUBIC),
                      T.ColorJitter(0.3, 0.3, 0.3, 0.03), T.ToTensor(), T.Normalize(mean, std)])


class PhotoDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths, self.labels, self.transform = list(paths), np.asarray(labels), transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(DATA / self.paths[i]).convert("RGB")
        return self.transform(img), int(self.labels[i])


# ---------------------------------------------------------------- geography / metrics
def country_centroids(df, split_col="split"):
    """Spherical mean of each country's TRAINING photo locations -> (50, 2) lat/lon in degrees.
    split_col must be the split being evaluated, so no test location leaks into the centroids."""
    tr = df[df[split_col] == "train"]
    lat, lon = np.radians(tr["latitude"].values), np.radians(tr["longitude"].values)
    xyz = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], 1)
    out = np.zeros((len(COUNTRIES), 2))
    for k in range(len(COUNTRIES)):
        v = xyz[tr["label"].values == k].mean(0)
        v /= np.linalg.norm(v)
        out[k] = np.degrees([np.arcsin(v[2]), np.arctan2(v[1], v[0])])
    return out


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def evaluate(probs, y, lat=None, lon=None, centroids=None):
    """Headline metrics for one model on one split. probs: (n, 50)."""
    from sklearn.metrics import f1_score, roc_auc_score
    probs = np.asarray(probs, dtype=np.float64)
    pred = probs.argmax(1)
    top5 = np.argsort(-probs, 1)[:, :5]
    out = {
        "accuracy": float((pred == y).mean()),
        "top5_accuracy": float((top5 == y[:, None]).any(1).mean()),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "macro_auc_ovr": float(roc_auc_score(y, probs / probs.sum(1, keepdims=True), multi_class="ovr",
                                             average="macro", labels=np.arange(len(COUNTRIES)))),
    }
    if centroids is not None:
        d = haversine_km(centroids[pred, 0], centroids[pred, 1], lat, lon)
        out.update(median_km=float(np.median(d)), mean_km=float(d.mean()),
                   within_500km=float((d <= 500).mean()), within_2500km=float((d <= 2500).mean()))
    return out


def save_predictions(name, split_name, ids, probs, y):
    """Every model writes the same format: results/problem1/preds/<name>__<split>.npz"""
    out = RESULTS / "preds"
    out.mkdir(parents=True, exist_ok=True)
    # ids as a fixed-width unicode array (not object dtype) so np.load works without pickle.
    np.savez_compressed(out / f"{name}__{split_name}.npz", ids=np.asarray(ids).astype(str),
                        probs=probs.astype(np.float32), y=np.asarray(y).astype(np.int64))
