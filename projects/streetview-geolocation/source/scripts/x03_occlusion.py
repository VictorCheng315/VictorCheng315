"""E3: occlusion sensitivity by semantic class (analysis/DESIGN.md E3, pre-registered in analysis/PREREG.md).

Images: 20 unseen-creator test photos per country (seed 0; same list as x00_segment p1 set). Model view = the 224 crop.
For each class group covering >= 0.5% of the view (eligible):
  target  = fill the class mask (mean colour of the image; secondary: Gaussian-blurred image, sigma 8)
  control = the same mask SHAPE translated so its centroid sits on a random pixel of the same class in another photo
            of the same country (position/context matched); rejected if it covers this image's target class by >10%
            or loses >10% of its area at the frame edge; 10 controls per target.
  effect  = [log p_true(orig) - log p_true(target-masked)] - mean over controls of the same drop.
Confirmatory: pooled per-class mean effect (fine-tuned CLIP, mean fill), photographer-cluster bootstrap, Holm over the
8 classes (ego vehicle reported separately as E2b). Secondary: blur fill; zero-shot CLIP on images it gets right;
per-country top class (descriptive); Plonkit check: poles in JP's top 3.
Output: results/analysis/e3_occlusion.json, results/analysis/e3_rows.csv, figures/analysis/e3_mask_audit.png
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_model import VIEW, load_classifier, log_probs, to_view
from stats import cluster_bootstrap_mean, holm
from x00_segment import GROUPS, p1_sets
from x01_unseen_photographer import ROOT

CONFIRM = ["traffic_signs", "poles", "lane_markings", "road", "vegetation", "sky", "buildings", "vehicles"]
MIN_AREA, N_CTRL, MAX_OVERLAP = 0.005 * 224 * 224, 10, 0.10
SEG = ROOT / "data/osv50/seg"


def group_mask(lab, g):
    return np.isin(lab, GROUPS[g])


def controls(mask, own_class, donors, rng):
    """Translate `mask` so its centroid lands on random pixels of donor class masks."""
    ys, xs = np.nonzero(mask)
    cy, cx, area = ys.mean(), xs.mean(), len(ys)
    pool = [np.argwhere(d) for d in donors if d.any()]
    out = []
    for _ in range(400):
        if len(out) == N_CTRL or not pool:
            break
        p = pool[rng.integers(len(pool))]
        ty, tx = p[rng.integers(len(p))]
        ny, nx = (ys + round(ty - cy)), (xs + round(tx - cx))
        keep = (ny >= 0) & (ny < 224) & (nx >= 0) & (nx < 224)
        if keep.sum() < 0.9 * area:
            continue
        m = np.zeros((224, 224), bool); m[ny[keep], nx[keep]] = True
        if (m & own_class).sum() > MAX_OVERLAP * m.sum():
            continue
        out.append(m)
    return out


def fill(view, mask, mode, blurred):
    a = np.asarray(view).copy()
    mask = to_view(mask)  # 224 mask -> model view
    a[mask] = a.reshape(-1, 3).mean(0).astype(np.uint8) if mode == "mean" else blurred[mask]
    return a


def run(model, dev, items, mode):
    """items: list of (view, blurred, [(class, target_mask, [control masks])]). Returns per (image, class) effects."""
    rows = []
    for k, (iid, label, view, blurred, tasks) in enumerate(items):
        batch = [np.asarray(view)] + [fill(view, m, mode, blurred) for _, t, cs in tasks for m in [t] + cs]
        lp = log_probs(model, dev, batch)[:, label]
        base, j = lp[0], 1
        for g, t, cs in tasks:
            drop_t = base - lp[j]; drop_c = base - lp[j + 1:j + 1 + len(cs)]
            rows.append({"id": iid, "class": g, "area": float(t.mean()), "n_ctrl": len(cs),
                         "drop_target": float(drop_t), "drop_ctrl": float(drop_c.mean()),
                         "effect": float(drop_t - drop_c.mean()), "base_logp": float(base)})
            j += 1 + len(cs)
        if k % 200 == 0:
            print(f"  {mode}: {k}/{len(items)}", flush=True)
    return pd.DataFrame(rows)


def summarise(rows, meta, classes):
    rows = rows.merge(meta[["country", "creator_id"]], left_on="id", right_index=True)
    res, pv = {}, {}
    for g in classes:
        r = rows[rows["class"] == g]
        if len(r) < 10:
            continue
        pt, lo, hi, p = cluster_bootstrap_mean(r.effect.values, r.creator_id.values)
        res[g] = {"n_images": len(r), "mean_area": float(r.area.mean()), "effect": pt, "ci": [lo, hi], "p": p,
                  "effect_per_10pct_area": float((r.effect / r.area).mean() * 0.1),
                  "mean_drop_target": float(r.drop_target.mean()), "mean_drop_ctrl": float(r.drop_ctrl.mean())}
        pv[g] = p
    for g, p in holm(pv).items():
        res[g]["p_holm"] = p
    return res, rows


def audit_figure(items, n=100):
    tiles = []
    colors = {g: c for g, c in zip(GROUPS, [(255, 0, 0), (255, 200, 0), (255, 255, 255), (120, 120, 120), (0, 200, 0),
                                          (80, 160, 255), (180, 90, 40), (255, 0, 255), (0, 0, 0)])}
    for iid, _, view, _, _ in items[:n]:
        lab = np.load(SEG / f"{iid}.npy")
        over = np.asarray(view).astype(float).copy()
        for g, c in colors.items():
            m = group_mask(lab, g); over[m] = 0.45 * over[m] + 0.55 * np.array(c)
        tiles.append(np.concatenate([np.asarray(view), over.astype(np.uint8)], 1))
    rows = [np.concatenate(tiles[i:i + 5], 1) for i in range(0, len(tiles), 5)]
    out = ROOT / "figures/analysis"; out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(rows, 0)).resize((5 * 224, len(rows) * 112)).save(out / "e3_mask_audit.png")


def main():
    test, e3, _, _ = p1_sets()
    meta = test
    rng = np.random.default_rng(0)
    views, labs = {}, {}
    for i in e3:
        views[i] = VIEW(Image.open(ROOT / "data/osv50" / test.loc[i, "path"]).convert("RGB"))
        labs[i] = np.load(SEG / f"{i}.npy")
    by_country = test.loc[e3].groupby("country").groups
    items, eligible = [], {g: 0 for g in GROUPS}
    for i in e3:
        lab = labs[i]
        donors_ids = [j for j in by_country[test.loc[i, "country"]] if j != i]
        tasks = []
        for g in CONFIRM:
            t = group_mask(lab, g)
            if t.sum() < MIN_AREA:
                continue
            eligible[g] += 1
            cs = controls(t, t, [group_mask(labs[j], g) for j in donors_ids], rng)
            if len(cs) >= 3:
                tasks.append((g, t, cs))
        blurred = np.asarray(views[i].filter(ImageFilter.GaussianBlur(8)))
        items.append((i, int(test.loc[i, "label"]), views[i], blurred, tasks))
    audit_figure(items)
    out = {"n_images": len(e3), "eligible_counts": eligible}
    model, dev = load_classifier(True)
    rows_mean = run(model, dev, items, "mean")
    out["finetuned_mean_fill"], rows_mean = summarise(rows_mean, meta, CONFIRM)
    rows_blur = run(model, dev, items, "blur")
    out["finetuned_blur_fill"], _ = summarise(rows_blur, meta, CONFIRM)
    rows_mean.to_csv(ROOT / "results/analysis/e3_rows.csv", index=False)
    top = (rows_mean.groupby(["country", "class"]).effect.mean().reset_index()
           .sort_values(["country", "effect"], ascending=[True, False]).groupby("country").head(3))
    out["per_country_top3_descriptive"] = top.groupby("country")["class"].apply(list).to_dict()
    out["plonkit_check_JP_poles_in_top3"] = "poles" in out["per_country_top3_descriptive"].get("JP", [])
    zs, dev = load_classifier(False)
    right = [it for it in items if log_probs(zs, dev, [np.asarray(it[2])])[0].argmax() == it[1]]
    out["zeroshot_n_correct"] = len(right)
    out["zeroshot_mean_fill"], _ = summarise(run(zs, dev, right, "mean"), meta, CONFIRM)
    (ROOT / "results/analysis/e3_occlusion.json").write_text(json.dumps(out, indent=2))
    for g, r in out["finetuned_mean_fill"].items():
        print(f"{g:14s} n={r['n_images']:4d} area {r['mean_area']:.3f} effect {r['effect']:+.3f} "
              f"[{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}] p_holm {r['p_holm']:.4f}  per10%area {r['effect_per_10pct_area']:+.3f}")


if __name__ == "__main__":
    main()
