"""E4 stratum: scene-text presence for the mirror-test strata (all left-driving test photos + the equal-size random
right-driving sample from x00_segment.p1_sets), using EasyOCR's CRAFT text DETECTOR only (no recognition), on CPU,
on the exact 224 view the country model sees (upsampled x2 for the detector).
A photo is "text-free" if no text box with min side >= 4 px (in 224-px units) is detected.
Output: results/analysis/e4_text_boxes.csv (id, n_boxes)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_model import VIEW224 as VIEW  # text boxes on the 224 grid
from x00_segment import p1_sets
from x01_unseen_photographer import ROOT


def main():
    import easyocr
    test, _, lh, rh = p1_sets()
    out = ROOT / "results/analysis/e4_text_boxes.csv"
    done = set(pd.read_csv(out).id.astype(str)) if out.exists() else set()
    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    with open(out, "a") as f:
        if not done:
            f.write("id,n_boxes\n")
        for k, i in enumerate(lh + rh):
            if i in done:
                continue
            v = np.asarray(VIEW(Image.open(ROOT / "data/osv50" / test.loc[i, "path"]).convert("RGB")).resize((448, 448)))
            boxes, _ = reader.detect(v, min_size=8)
            n = sum(1 for b in boxes[0] if min(b[1] - b[0], b[3] - b[2]) >= 8)
            f.write(f"{i},{n}\n")
            if k % 500 == 0:
                f.flush(); print(k, flush=True)


if __name__ == "__main__":
    main()
