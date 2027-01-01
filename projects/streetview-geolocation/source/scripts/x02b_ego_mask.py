"""E2b: ego-vehicle masking (analysis/DESIGN.md E2, pre-registered as descriptive in analysis/PREREG.md).

Images: every segmented P1 test photo (x00_segment p1 set) whose ego-vehicle segment (Vistas 63 car mount, 64 ego
vehicle) covers >= 0.5% of the 224 view. Target: mean-fill the ego segment. Control: the same mask shape translated
straight up by its bounding-box height (k = 1, 1.5, 2 tried in order), kept only if >= 90% of the area stays in frame
and <= 10% overlaps the ego segment. Deviation from PREREG ("equal-area control from the same rows"): the ego segment
usually spans the full image width, so a same-row control does not exist; the nearest rows above are used instead.
Endpoint: accuracy(ego masked) - accuracy(control masked), overall and by seen/unseen creator; photographer-cluster
bootstrap. Prediction: |change| < 1 pt overall.
Output: results/analysis/e2b_ego_mask<suffix>.json, e2b_rows<suffix>.csv (suffix from P1_MODEL, see p1_model;
masks are found on the 224 segmentation grid and mapped onto the model view with to_view)
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_model import VIEW, image_path, load_classifier, log_probs, out_suffix, to_view
from stats import cluster_bootstrap_mean
from x00_segment import GROUPS, p1_sets
from x01_unseen_photographer import ROOT

SEG = ROOT / "data/osv50/seg"
MIN_AREA = 0.005 * 224 * 224


def control(mask):
    ys, xs = np.nonzero(mask)
    h = ys.max() - ys.min() + 1
    for k in (1.0, 1.5, 2.0):
        ny = ys - int(round(k * h))
        keep = ny >= 0
        if keep.sum() < 0.9 * len(ys):
            continue
        m = np.zeros_like(mask); m[ny[keep], xs[keep]] = True
        if (m & mask).sum() <= 0.10 * m.sum():
            return m
    return None


def main():
    test, e3, lh, rh = p1_sets()
    ids = sorted(set(e3) | set(lh) | set(rh))
    model, dev = load_classifier(True)
    rows = []
    for s in range(0, len(ids), 256):
        batch, meta = [], []
        for i in ids[s:s + 256]:
            lab = np.load(SEG / f"{i}.npy")
            ego = np.isin(lab, GROUPS["ego_vehicle"])
            if ego.sum() < MIN_AREA:
                continue
            c = control(ego)
            if c is None:
                continue
            v = np.asarray(VIEW(Image.open(image_path(test.loc[i, "path"])).convert("RGB")))
            mean = v.reshape(-1, 3).mean(0).astype(np.uint8)
            a, b = v.copy(), v.copy(); a[to_view(ego)] = mean; b[to_view(c)] = mean
            batch += [v, a, b]; meta.append((i, float(ego.mean())))
        if not batch:
            continue
        pred = log_probs(model, dev, batch).argmax(1).reshape(-1, 3)
        for (i, area), p in zip(meta, pred):
            y = int(test.loc[i, "label"])
            rows.append({"id": i, "area": area, "ok_orig": p[0] == y, "ok_ego": p[1] == y, "ok_ctrl": p[2] == y,
                         "changed_ego": p[1] != p[0], "changed_ctrl": p[2] != p[0]})
        print(f"{s + 256}/{len(ids)} eligible {len(rows)}", flush=True)
    import pandas as pd
    r = pd.DataFrame(rows).set_index("id").join(test[["country", "creator_id", "subset"]])
    out = {"n_segmented": len(ids), "n_eligible": len(r), "mean_ego_area": float(r.area.mean())}
    r.to_csv(ROOT / f"results/analysis/e2b_rows{out_suffix()}.csv")
    for name, d in [("all", r)] + [(k, g) for k, g in r.groupby("subset")]:
        de = d.ok_ego.astype(float).values - d.ok_orig.astype(float).values
        pe, le, he, ppe = cluster_bootstrap_mean(de, d.creator_id.values)
        out[f"{name}_ego_minus_orig"] = {"diff": pe, "ci": [le, he], "p": ppe}
        diff = d.ok_ego.astype(float).values - d.ok_ctrl.astype(float).values
        pt, lo, hi, p = cluster_bootstrap_mean(diff, d.creator_id.values)
        out[name] = {"n": len(d), "acc_orig": float(d.ok_orig.mean()), "acc_ego_masked": float(d.ok_ego.mean()),
                     "acc_ctrl_masked": float(d.ok_ctrl.mean()), "ego_minus_ctrl": pt, "ci": [lo, hi], "p": p,
                     "pred_changed_ego": float(d.changed_ego.mean()), "pred_changed_ctrl": float(d.changed_ctrl.mean())}
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[name].items()}, flush=True)
    out["note"] = "segmented set over-represents left-driving countries (all LH test photos + equal RH sample + E3 set)"
    (ROOT / f"results/analysis/e2b_ego_mask{out_suffix()}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
