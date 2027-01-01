"""Problem 2, step 6: fine-tune ResNet-50 as a real-vs-fake detector (the Wang et al., CVPR 2020 recipe).

ImageNet ResNet-50 (torchvision V2 weights), single-logit head, binary cross-entropy.
Train: random 224 crop (no resizing, to keep pixel-level traces) + horizontal flip. Eval: centre 224 crop.
AdamW, backbone lr 1e-4 / head 1e-3, weight decay 0.05, 6 epochs, cosine decay after 1 warm-up epoch.
The best epoch is chosen by VAL ROC-AUC; the threshold by VAL balanced accuracy.

Output: data/p2/meta/preds_resnet50_finetune.csv, results/problem2/history_resnet50_finetune.csv,
        results/problem2/metrics_resnet50_finetune.json, checkpoints/p2_resnet50.pt
"""
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from p1_common import CKPT, IMAGENET_MEAN, IMAGENET_STD, PROJECT
from p2_50_detectors import val_threshold

P2 = PROJECT / "data" / "p2"
RES = PROJECT / "results" / "problem2"
EPOCHS, BS = 6, 64


class P2Set(Dataset):
    def __init__(self, df, tf):
        self.paths, self.y, self.tf = list(df.path), df.label.values.astype(np.float32), tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(P2 / self.paths[i]).convert("RGB")), self.y[i]


@torch.no_grad()
def predict(model, dl):
    model.eval()
    out = []
    for x, _ in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(torch.sigmoid(model(x.cuda(non_blocking=True).to(memory_format=torch.channels_last)).float()).squeeze(1).cpu().numpy())
    return np.concatenate(out)


def main():
    torch.manual_seed(0); np.random.seed(0)
    torch.backends.cudnn.benchmark = True
    ds = pd.read_csv(P2 / "meta" / "dataset.csv")
    tr, va = ds[ds.split == "train"], ds[ds.split == "val"]
    ev = ds[ds.split.isin(["val", "test"])]
    norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    tf_tr = T.Compose([T.RandomCrop(224), T.RandomHorizontalFlip(), T.ToTensor(), norm])
    tf_ev = T.Compose([T.CenterCrop(224), T.ToTensor(), norm])
    dl_tr = DataLoader(P2Set(tr, tf_tr), batch_size=BS, shuffle=True, num_workers=8, pin_memory=True,
                       drop_last=True, persistent_workers=True)
    dl_va = DataLoader(P2Set(va, tf_ev), batch_size=128, num_workers=8, persistent_workers=True)

    m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
    m.fc = nn.Linear(2048, 1)
    m = m.cuda().to(memory_format=torch.channels_last)
    head = list(m.fc.parameters()); hid = {id(p) for p in head}
    groups = [{"params": [p for p in m.parameters() if id(p) not in hid], "lr": 1e-4, "base_lr": 1e-4},
              {"params": head, "lr": 1e-3, "base_lr": 1e-3}]
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    total, warm = EPOCHS * len(dl_tr), len(dl_tr)
    lr_at = lambda s: s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (total - warm)))

    CKPT.mkdir(exist_ok=True); RES.mkdir(parents=True, exist_ok=True)
    hist, best, step = [], -1, 0
    for ep in range(1, EPOCHS + 1):
        m.train(); t = time.time(); tl = tc = n = 0
        for x, y in dl_tr:
            x, y = x.cuda(non_blocking=True).to(memory_format=torch.channels_last), y.cuda(non_blocking=True)
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * lr_at(step)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = m(x).float().squeeze(1)
            loss = F.binary_cross_entropy_with_logits(logit, y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1
            tl += loss.item() * len(y); tc += ((logit > 0).float() == y).sum().item(); n += len(y)
        pv = predict(m, dl_va)
        auc = roc_auc_score(va.label, pv)
        acc = ((pv >= 0.5) == va.label.values).mean()
        hist.append({"epoch": ep, "train_loss": tl / n, "train_acc": tc / n, "val_auc": auc, "val_acc": acc,
                     "minutes": (time.time() - t) / 60})
        print(f"EPOCH {ep}: train loss {tl / n:.4f} acc {tc / n:.4f} | val AUC {auc:.4f} acc {acc:.4f} | "
              f"{(time.time() - t) / 60:.1f} min", flush=True)
        pd.DataFrame(hist).to_csv(RES / "history_resnet50_finetune.csv", index=False)
        if auc > best:
            best = auc
            torch.save(m.state_dict(), CKPT / "p2_resnet50.pt")

    m.load_state_dict(torch.load(CKPT / "p2_resnet50.pt", map_location="cuda"))
    p = predict(m, DataLoader(P2Set(ev, tf_ev), batch_size=128, num_workers=8))
    out = ev[["id", "kind", "split", "label", "country"]].assign(p_fake=p)
    out.to_csv(P2 / "meta" / "preds_resnet50_finetune.csv", index=False)
    v = out[out.split == "val"]
    thr = val_threshold(v.label.values, v.p_fake.values)
    best_ep = int(np.argmax([h["val_auc"] for h in hist])) + 1
    (RES / "metrics_resnet50_finetune.json").write_text(json.dumps(
        {"resnet50_finetune": {"best_epoch": best_ep, "val_auc": best, "threshold": thr}}, indent=2))
    print(f"DONE resnet50_finetune: best epoch {best_ep}, val AUC {best:.4f}, threshold {thr:.3f}", flush=True)


if __name__ == "__main__":
    main()
