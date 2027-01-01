"""Problem 1, step 1: frozen features for all 150k photos (run once, reused by every stage-1/2 model).

clip_b16        CLIP ViT-B/16 (openai) image embedding, 512-d, L2-normalised (zero-shot / kNN space)
clip_b16_pre    CLIP ViT-B/16 pooled output before the projection, 768-d (linear probe input)
resnet50        ResNet-50 ImageNet (torchvision IMAGENET1K_V2) global-average-pooled, 2048-d
clip_b16_text   text embeddings of the zero-shot prompts, (n_templates, 50, 512)

Row order = p1_common.load_meta() order. Saved as float16 .npy in data/osv50/features/.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader

from p1_common import (CLIP_MEAN, CLIP_STD, COUNTRIES, COUNTRY_NAMES, FEATS, IMAGENET_MEAN, IMAGENET_STD,
                       PhotoDataset, eval_transform, load_meta)

CLIP_ID = "openai/clip-vit-base-patch16"
TEMPLATES = [
    "a street view photo taken in {}.",
    "a photo of a road in {}.",
    "a dashcam photo from {}.",
    "a photo of a street in {}.",
    "Google Street View imagery from {}.",
    "a landscape photo taken in {}.",
    "a photo of a town in {}.",
    "a photo of a highway in {}.",
]


def run(model_fn, mean, std, df, bs=256):
    dl = DataLoader(PhotoDataset(df["path"], df["label"], eval_transform(mean, std)), batch_size=bs,
                    num_workers=10, pin_memory=True, persistent_workers=False)
    outs, t = [], time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for k, (x, _) in enumerate(dl):
            outs.append([o.float().cpu().numpy() for o in model_fn(x.cuda(non_blocking=True))])
            if k % 100 == 0:
                print(f"    batch {k}/{len(dl)}  {(k + 1) * bs / (time.time() - t):.0f} img/s", flush=True)
    return [np.concatenate(o) for o in zip(*outs)]


def main():
    FEATS.mkdir(parents=True, exist_ok=True)
    df = load_meta()
    torch.backends.cudnn.benchmark = True

    # ---- CLIP -----------------------------------------------------------------------
    from transformers import CLIPModel, CLIPTokenizer
    clip = CLIPModel.from_pretrained(CLIP_ID).cuda().eval()
    tok = CLIPTokenizer.from_pretrained(CLIP_ID)

    def clip_fn(x):
        pooled = clip.vision_model(pixel_values=x).pooler_output          # 768, after post-layernorm
        emb = torch.nn.functional.normalize(clip.visual_projection(pooled), dim=-1)
        return pooled, emb

    if not (FEATS / "clip_b16.npy").exists():
        print("CLIP ViT-B/16 image features"); t = time.time()
        pre, emb = run(clip_fn, CLIP_MEAN, CLIP_STD, df)
        np.save(FEATS / "clip_b16_pre.npy", pre.astype(np.float16))
        np.save(FEATS / "clip_b16.npy", emb.astype(np.float16))
        print(f"  done in {(time.time() - t) / 60:.1f} min, shapes {pre.shape} {emb.shape}")

    with torch.no_grad():
        txt = []
        for tpl in TEMPLATES:
            inp = tok([tpl.format(COUNTRY_NAMES[c]) for c in COUNTRIES], padding=True, return_tensors="pt").to("cuda")
            t_emb = clip.text_projection(clip.text_model(**inp).pooler_output)
            txt.append(torch.nn.functional.normalize(t_emb, dim=-1).cpu().numpy())
    np.save(FEATS / "clip_b16_text.npy", np.stack(txt).astype(np.float32))
    (FEATS / "clip_b16_templates.txt").write_text("\n".join(TEMPLATES))
    del clip; torch.cuda.empty_cache()

    # ---- ResNet-50 ------------------------------------------------------------------
    if not (FEATS / "resnet50.npy").exists():
        print("ResNet-50 features"); t = time.time()
        rn = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        rn.fc = torch.nn.Identity()
        rn = rn.cuda().eval().to(memory_format=torch.channels_last)
        (feat,) = run(lambda x: (rn(x.to(memory_format=torch.channels_last)),), IMAGENET_MEAN, IMAGENET_STD, df)
        np.save(FEATS / "resnet50.npy", feat.astype(np.float16))
        print(f"  done in {(time.time() - t) / 60:.1f} min, shape {feat.shape}")
    print("All features saved to", FEATS)


if __name__ == "__main__":
    main()
