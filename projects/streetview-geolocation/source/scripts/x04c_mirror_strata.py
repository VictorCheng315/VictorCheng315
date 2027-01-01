"""E4 secondary strata on the 9,000 stratum photos (all left-driving test photos + equal random right-driving sample):
  text_free  no EasyOCR text box (x04b) AND Mapillary traffic-sign area < 0.1% of the view (decided before results)
  ego_masked orig / flip / control re-run with the ego-vehicle segment mean-filled in every version
D computed exactly as in x04_mirror (left-group mass change net of the matched control; photographer-cluster CI).
Output: results/analysis/e4_mirror_strata.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_common import LEFT_HAND
from x00_segment import GROUPS, p1_sets
from x01_unseen_photographer import ROOT
from x04_mirror import group_diff, left_mass, run
from p1_model import load_classifier, out_suffix


def main():
    test, _, lh, rh = p1_sets()
    ids = lh + rh
    pil = json.loads((ROOT / f"results/analysis/e4_mirror_pilot{out_suffix()}.json").read_text())["chosen"]
    z = np.load(ROOT / f"results/analysis/e4_mirror_scores{out_suffix()}.npz", allow_pickle=True)
    pos = {i: k for k, i in enumerate(z["ids"])}
    sel = np.array([pos[i] for i in ids])
    m = {k: z[f"m_{k}"][sel] for k in ["orig", "flip", "ctrl"]}
    sub = test.loc[ids]
    is_left = sub.country.isin(LEFT_HAND).values
    seg = {i: np.load(ROOT / "data/osv50/seg" / f"{i}.npy") for i in ids}
    sign_area = np.array([np.isin(seg[i], GROUPS["traffic_signs"]).mean() for i in ids])
    txt = pd.read_csv(ROOT / "results/analysis/e4_text_boxes.csv", dtype={"id": str}).drop_duplicates("id").set_index("id").n_boxes
    have_txt = np.array([i in txt.index for i in ids])
    text_free = have_txt & np.array([txt.get(i, 1) == 0 for i in ids]) & (sign_area < 0.001)
    net = (m["flip"] - m["orig"]) - (m["ctrl"] - m["orig"])
    out = {"n_strata": len(ids), "n_with_ocr": int(have_txt.sum()), "n_text_free": int(text_free.sum()),
           "n_text_free_left": int((text_free & is_left).sum()),
           "D_strata_all": group_diff(net, is_left, sub.creator_id.values),
           "D_text_free": group_diff(net[text_free], is_left[text_free], sub.creator_id.values[text_free]),
           "D_with_text_or_signs": group_diff(net[have_txt & ~text_free], is_left[have_txt & ~text_free], sub.creator_id.values[have_txt & ~text_free])}
    ego = {i: np.isin(seg[i], GROUPS["ego_vehicle"]) for i in ids}
    model, dev = load_classifier()
    lp = run(model, dev, sub, pil["angle"], pil["scale"], ego={i: e for i, e in ego.items() if e.mean() > 0.005})
    me = {k: left_mass(v) for k, v in lp.items()}
    net_e = (me["flip"] - me["orig"]) - (me["ctrl"] - me["orig"])
    has_ego = np.array([ego[i].mean() > 0.005 for i in ids])
    out["n_with_ego"] = int(has_ego.sum())
    # Compare like with like (review 2026-11-30): only photos that have an ego segment, unmasked vs masked.
    cr = sub.creator_id.values
    out["D_ego_photos_unmasked"] = group_diff(net[has_ego], is_left[has_ego], cr[has_ego])
    out["D_ego_photos_masked"] = group_diff(net_e[has_ego], is_left[has_ego], cr[has_ego])
    out["D_no_ego_photos"] = group_diff(net[~has_ego], is_left[~has_ego], cr[~has_ego])
    tf_e = has_ego & text_free
    out["D_ego_masked_and_text_free"] = group_diff(net_e[tf_e], is_left[tf_e], cr[tf_e])
    y = sub.label.values
    out["ego_masked_acc"] = {k: float((v.argmax(1) == y).mean()) for k, v in lp.items()}
    (ROOT / f"results/analysis/e4_mirror_strata{out_suffix()}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
