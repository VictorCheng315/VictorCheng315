"""E3 row-matched control (added 2026-11-30 after review_E2b_E3_E4_E8_E11.md): the E3 controls for large classes
land in other image bands (sky controls fall 51% on vegetation; vegetation controls 47% on sky), so large-class
effects partly measure vertical position. Here each control is the target mask cyclically shifted HORIZONTALLY in the
same image (same rows, same area, same vertical position), kept only if <= 10% of it overlaps the target class.
Full-width bands (most sky / road masks) then have no valid control and are reported as not measurable.
Fine-tuned CLIP, mean fill, same images; >= 3 controls required (as in E3).
Output: results/analysis/e3b_occlusion_rowmatched<suffix>.json (suffix from P1_MODEL, see p1_model)
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_model import VIEW, image_path, load_classifier, out_suffix
from x00_segment import p1_sets
from x01_unseen_photographer import ROOT
from x03_occlusion import CONFIRM, MAX_OVERLAP, MIN_AREA, N_CTRL, SEG, group_mask, run, summarise


def random_controls(mask, rng):
    out = []
    for dx in rng.permutation(np.arange(20, 205)):
        if len(out) == N_CTRL:
            break
        m = np.roll(mask, int(dx), axis=1)
        if (m & mask).sum() > MAX_OVERLAP * m.sum():
            continue
        out.append(m)
    return out


def main():
    test, e3, _, _ = p1_sets()
    rng = np.random.default_rng(0)
    items = []
    for i in e3:
        view = VIEW(Image.open(image_path(test.loc[i, "path"])).convert("RGB"))
        lab = np.load(SEG / f"{i}.npy")
        tasks = []
        for g in CONFIRM:
            t = group_mask(lab, g)
            if t.sum() < MIN_AREA:
                continue
            cs = random_controls(t, rng)
            if len(cs) >= 3:
                tasks.append((g, t, cs))
        items.append((i, int(test.loc[i, "label"]), view, None, tasks))
    model, dev = load_classifier(True)
    res, _ = summarise(run(model, dev, items, "mean"), test, CONFIRM)
    res["n_measurable_images"] = {g: int(sum(any(t[0] == g for t in it[4]) for it in items)) for g in CONFIRM}
    (ROOT / f"results/analysis/e3b_occlusion_rowmatched{out_suffix()}.json").write_text(json.dumps(res, indent=2))
    for g, r in res.items():
        if g == "n_measurable_images":
            continue
        print(f"{g:14s} n={r['n_images']:4d} effect {r['effect']:+.3f} [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}] "
              f"p_holm {r['p_holm']:.4f} drop_target {r['mean_drop_target']:+.3f} drop_ctrl {r['mean_drop_ctrl']:+.3f}")


if __name__ == "__main__":
    main()
