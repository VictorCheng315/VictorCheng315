"""Problem 1, stage 3: fine-tune the whole network.

resnet50   torchvision ResNet-50 (ImageNet V2 weights), new 50-way head.
           AdamW, backbone lr 2e-4 / head lr 2e-3, weight decay 0.05.
clip_b16   CLIP ViT-B/16 image tower. The 50-way head is INITIALISED FROM THE ZERO-SHOT TEXT
           EMBEDDINGS (cosine classifier, scale 100), so training starts from zero-shot accuracy
           instead of from random. Layer-wise lr decay 0.7 (top block 3e-5, patch embedding ~4e-7)
           keeps the pretrained early layers nearly fixed.

Both: bf16 autocast, label smoothing 0.1, 1 warm-up epoch then cosine decay, no flips.
The best epoch by val accuracy is kept; test is predicted once with it.

streetclip (added 2026-11-30, winner of the frozen screen in x05c_strong_backbones.py): geolocal/StreetCLIP
           (CLIP ViT-L/14-336 trained further on street-level geolocation). Same recipe as clip_b16 (zero-shot text
           head from the same 8 prompt templates, encoded with StreetCLIP's own text tower), layer-wise lr decay 0.8
           over 24 blocks, gradient checkpointing; native 336 px, meant for --images images512 --size 336.

dinov3_l16 / siglip2_so400m (added 2026-11-30, chosen by the frozen screen in x05c_strong_backbones.py):
           timm backbone + new linear head, layer-wise lr decay 0.8 (top block 5e-5, head 5e-3), drop-path 0.1,
           bf16, gradient checkpointing; meant for --images images512 --size 448 (dinov3) / 384 (siglip2).

Usage: python scripts/p1_30_finetune.py --model resnet50|clip_b16|streetclip|dinov3_l16|siglip2_so400m [--epochs N]
           [--split split|split_random] [--images images512] [--size 448] [--batch 32 --accum 2]
"""
import argparse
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
from torch.utils.data import DataLoader

from p1_common import (CKPT, CLIP_MEAN, CLIP_STD, FEATS, IMAGENET_MEAN, IMAGENET_STD, RESULTS, PhotoDataset,
                       country_centroids, eval_transform, evaluate, load_meta, save_predictions, train_transform)

CLIP_ID = "openai/clip-vit-base-patch16"


STREETCLIP_ID = "geolocal/StreetCLIP"


def streetclip_text(clip):
    """Zero-shot head for StreetCLIP: the clip_b16 prompt templates, encoded by StreetCLIP's text tower (cached)."""
    out = FEATS / "streetclip_text.npy"
    if not out.exists():
        from transformers import CLIPTokenizer
        from p1_common import COUNTRIES, COUNTRY_NAMES
        tok = CLIPTokenizer.from_pretrained(STREETCLIP_ID)
        txt = []
        with torch.no_grad():
            for tpl in (FEATS / "clip_b16_templates.txt").read_text().splitlines():
                inp = tok([tpl.format(COUNTRY_NAMES[c]) for c in COUNTRIES], padding=True, return_tensors="pt")
                txt.append(F.normalize(clip.text_projection(clip.text_model(**inp).pooler_output), dim=-1).numpy())
        np.save(out, np.stack(txt).astype(np.float32))
    return np.load(out)


class ClipClassifier(nn.Module):
    def __init__(self, clip_id=CLIP_ID):
        super().__init__()
        from transformers import CLIPModel
        clip = CLIPModel.from_pretrained(clip_id)
        if clip_id == STREETCLIP_ID:
            text = streetclip_text(clip).mean(0)
            clip.gradient_checkpointing_enable()
        else:
            text = np.load(FEATS / "clip_b16_text.npy").mean(0)           # zero-shot prompt ensemble
        self.vision, self.proj = clip.vision_model, clip.visual_projection
        self.head = nn.Parameter(F.normalize(torch.as_tensor(text, dtype=torch.float32), dim=-1))
        self.scale = 100.0

    def forward(self, x):
        f = F.normalize(self.proj(self.vision(pixel_values=x).pooler_output), dim=-1)
        return self.scale * f @ F.normalize(self.head, dim=-1).T

    def param_groups(self, top_lr=3e-5, decay=0.7, wd=0.05):
        n = len(self.vision.encoder.layers)
        groups = [{"params": [self.head], "lr": 10 * top_lr, "weight_decay": 0.0},
                  {"params": list(self.proj.parameters()) + list(self.vision.post_layernorm.parameters()),
                   "lr": top_lr, "weight_decay": wd}]
        for i, layer in enumerate(self.vision.encoder.layers):
            groups.append({"params": list(layer.parameters()), "lr": top_lr * decay ** (n - i), "weight_decay": wd})
        groups.append({"params": list(self.vision.embeddings.parameters()) + list(self.vision.pre_layrnorm.parameters()),
                       "lr": top_lr * decay ** (n + 1), "weight_decay": wd})
        return groups


TIMM = {"dinov3_l16": ("vit_large_patch16_dinov3.lvd1689m", IMAGENET_MEAN, IMAGENET_STD),
        "siglip2_so400m": ("vit_so400m_patch16_siglip_384.v2_webli", (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))}


def build_timm(model_name, size, top_lr=5e-5, decay=0.8, wd=0.05):
    import timm
    hub, mean, std = TIMM[model_name]
    m = timm.create_model(hub, pretrained=True, num_classes=50, img_size=size, drop_path_rate=0.1)
    m.set_grad_checkpointing(True)
    n = len(m.blocks)
    head = list(m.get_classifier().parameters()); hid = {id(p) for p in head}
    groups = [{"params": head, "lr": 100 * top_lr, "weight_decay": 0.0}]
    for i, b in enumerate(m.blocks):
        groups.append({"params": list(b.parameters()), "lr": top_lr * decay ** (n - 1 - i), "weight_decay": wd})
    in_blocks = {id(p) for b in m.blocks for p in b.parameters()}
    rest = [p for p in m.parameters() if id(p) not in in_blocks and id(p) not in hid]
    groups.append({"params": rest, "lr": top_lr * decay ** n, "weight_decay": wd})
    return m, groups, mean, std


def build(model_name):
    if model_name == "resnet50":
        m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Linear(2048, 50)
        head = list(m.fc.parameters()); head_ids = {id(p) for p in head}
        body = [p for p in m.parameters() if id(p) not in head_ids]
        groups = [{"params": body, "lr": 2e-4}, {"params": head, "lr": 2e-3}]
        return m.to(memory_format=torch.channels_last), groups, IMAGENET_MEAN, IMAGENET_STD, 128
    if model_name == "streetclip":
        m = ClipClassifier(STREETCLIP_ID)
        return m, m.param_groups(decay=0.8), CLIP_MEAN, CLIP_STD, 16
    m = ClipClassifier()
    return m, m.param_groups(), CLIP_MEAN, CLIP_STD, 64


@torch.no_grad()
def predict(model, dl):
    model.eval()
    probs, ys, loss = [], [], 0.0
    for x, y in dl:
        x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x).float()
        loss += F.cross_entropy(logits, y, reduction="sum").item()
        probs.append(F.softmax(logits, 1).cpu().numpy()); ys.append(y.cpu().numpy())
    probs, ys = np.concatenate(probs), np.concatenate(ys)
    return probs, ys, loss / len(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["resnet50", "clip_b16", "streetclip", "dinov3_l16", "siglip2_so400m"])
    ap.add_argument("--images", default="images", help="images folder under data/osv50 (images512 for high-res)")
    ap.add_argument("--size", type=int, default=None, help="default 336 for streetclip (fixed position grid), else 224")
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--split", default="split", choices=["split", "split_random"])
    args = ap.parse_args()
    args.size = args.size or (336 if args.model == "streetclip" else 224)
    if args.model == "streetclip" and args.size != 336:
        sys.exit("streetclip has a fixed 336 px position grid; use --size 336")
    epochs = args.epochs or (8 if args.model == "resnet50" else 6 if args.model == "clip_b16" else 5)
    name = f"{args.model}_finetune" + (f"_{args.size}" if args.model in TIMM or args.model == "streetclip" else "") + ("" if args.split == "split" else "__randomsplit")
    torch.manual_seed(0); np.random.seed(0)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    df = load_meta()
    if args.images != "images":
        df["path"] = df["path"].str.replace("images/", args.images + "/", n=1, regex=False)
    cent = country_centroids(df, args.split)
    sets = {s: df[df[args.split] == s] for s in ["train", "val", "test"]}
    if args.model in TIMM:
        model, groups, mean, std = build_timm(args.model, args.size); bs = args.batch or 32
    else:
        model, groups, mean, std, bs = build(args.model)
        bs = args.batch or bs
    model = model.cuda()
    channels_last = args.model == "resnet50"

    mk = lambda d, tf, shuffle: DataLoader(PhotoDataset(d["path"], d["label"], tf), batch_size=bs, shuffle=shuffle,
                                           num_workers=10, pin_memory=True, persistent_workers=True,
                                           drop_last=shuffle)
    dl_tr = mk(sets["train"], train_transform(mean, std, args.size), True)
    dl_va = mk(sets["val"], eval_transform(mean, std, args.size), False)

    for g in groups:
        g.setdefault("weight_decay", 0.05)
        g["base_lr"] = g["lr"]
    opt = torch.optim.AdamW(groups)
    total, warm = epochs * len(dl_tr) // args.accum, len(dl_tr) // args.accum
    lr_at = lambda step: step / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / (total - warm)))

    CKPT.mkdir(exist_ok=True); RESULTS.mkdir(parents=True, exist_ok=True)
    history, best_acc, step, micro = [], -1.0, 0, 0
    for ep in range(1, epochs + 1):
        model.train(); t = time.time(); run_loss = run_correct = seen = 0
        for x, y in dl_tr:
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            if channels_last:
                x = x.to(memory_format=torch.channels_last)
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * lr_at(step)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = F.cross_entropy(logits.float(), y, label_smoothing=0.1)
            (loss / args.accum).backward(); micro += 1
            if micro % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); opt.zero_grad(set_to_none=True); step += 1
            run_loss += loss.item() * len(y); run_correct += (logits.argmax(1) == y).sum().item(); seen += len(y)
            if step % 200 == 0:
                print(f"  ep {ep} step {step}/{total}  loss {run_loss / seen:.3f}  acc {run_correct / seen:.3f}  "
                      f"{seen / (time.time() - t):.0f} img/s", flush=True)
        pv, yv, vloss = predict(model, dl_va)
        vacc = float((pv.argmax(1) == yv).mean())
        history.append({"epoch": ep, "train_loss": run_loss / seen, "train_acc": run_correct / seen,
                        "val_loss": vloss, "val_acc": vacc, "minutes": (time.time() - t) / 60})
        print(f"EPOCH {ep}: train loss {run_loss / seen:.3f} acc {run_correct / seen:.3f} | val loss {vloss:.3f} "
              f"acc {vacc:.3f} | {(time.time() - t) / 60:.1f} min", flush=True)
        pd.DataFrame(history).to_csv(RESULTS / f"history_{name}.csv", index=False)
        if vacc > best_acc:
            best_acc = vacc
            torch.save(model.state_dict(), CKPT / f"{name}.pt")

    # Final: best epoch on val and test.
    model.load_state_dict(torch.load(CKPT / f"{name}.pt", map_location="cuda"))
    res = {"chosen": f"best epoch {int(np.argmax([h['val_acc'] for h in history])) + 1}/{epochs}"}
    for s, dl in [("val", dl_va), ("test", mk(sets["test"], eval_transform(mean, std, args.size), False))]:
        p, yy, _ = predict(model, dl)
        save_predictions(name, s, sets[s]["id"].values, p, yy)
        res[s] = evaluate(p, yy, sets[s]["latitude"].values, sets[s]["longitude"].values, cent)
    (RESULTS / f"metrics_{name}.json").write_text(json.dumps({name: res}, indent=2))
    print(f"DONE {name}: test acc {res['test']['accuracy']:.3f} top5 {res['test']['top5_accuracy']:.3f} "
          f"median km {res['test']['median_km']:.0f}", flush=True)


if __name__ == "__main__":
    main()
