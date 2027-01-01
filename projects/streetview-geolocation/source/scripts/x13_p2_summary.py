"""Problem 2 deployment summary (added 2026-11-30 after the macro review; descriptive).

One row per detector, all at the frozen validation 1%-FPR threshold:
  TPR on each unseen generator (Kandinsky now; E9 generators when results/analysis/e9_strong_generators_n*.json exists)
  FPR on reals from another camera pipeline (E8, Street View) and on OSV reals after JPEG q50 (E11)
  precision at a realistic prevalence: precision = p*TPR / (p*TPR + (1-p)*FPR), p = 1% and 10%,
  using the worst real-photo FPR among {OSV test, Street View, JPEG q50} (a viral photo can be any of these).
Output: results/analysis/p2_summary.json, figures/analysis/p2_two_axis.png
"""
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results/analysis"
DETS = ["clip_linear", "resnet50_finetune", "fft_linear", "commfor"]


def prec(p, tpr, fpr):
    return p * tpr / (p * tpr + (1 - p) * fpr) if tpr > 0 else 0.0


def main():
    e10, e8, e11 = (json.load(open(R / f)) for f in ["e10_detectors.json", "e8_camera_source.json", "e11_robustness.json"])
    e9s = sorted(glob.glob(str(R / "e9_strong_generators_*.json")), key=lambda f: Path(f).stat().st_mtime)
    e9 = json.load(open(e9s[-1])) if e9s else None
    out = {}
    for d in DETS:
        row = {"tpr_unseen": {}, "fpr": {}}
        if d == "commfor" and (R / "e12_external_detector.json").exists():
            e12 = json.load(open(R / "e12_external_detector.json"))
            row["tpr_unseen"]["kandinsky"] = e12["sets"]["heldout"]["tpr@0.01"]
            row["fpr"]["osv_test"] = e12["sets"]["heldout"]["fpr@0.01"]
            if "gsv_fpr" in e12:
                row["fpr"]["street_view"] = e12["gsv_fpr"]["fpr@0.01"]
        if d in e10:
            row["tpr_unseen"]["kandinsky"] = e10[d]["heldout"]["tpr@0.01"]
            row["fpr"]["osv_test"] = e10[d]["heldout"]["fpr@0.01"]
        if d in e8["detectors"]:
            row["fpr"]["street_view"] = e8["detectors"][d]["fpr@0.01"]
        if d in e11.get("jpeg50", {}):
            row["fpr"]["osv_jpeg50"] = e11["jpeg50"][d]["easy"]["fpr@0.01"]
        if e9:
            for g, res in e9["sets"].items():
                if d in res and not g.startswith("sdxl"):  # SDXL-Turbo is the training generator, not unseen
                    row["tpr_unseen"][g] = res[d]["tpr@0.01"]
        if not row["tpr_unseen"]:
            continue
        worst = max(row["fpr"].values()) if row["fpr"] else None
        row["worst_real_fpr"] = worst
        if worst is not None:
            row["precision"] = {g: {"p1%": prec(0.01, t, worst), "p10%": prec(0.10, t, worst)} for g, t in row["tpr_unseen"].items()}
        out[d] = row
    (R / "p2_summary.json").write_text(json.dumps(out, indent=2))
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for d, row in out.items():
        if row.get("worst_real_fpr") is None:
            continue
        for g, t in row["tpr_unseen"].items():
            ax.scatter(row["worst_real_fpr"] * 100, t * 100, s=40)
            ax.annotate(f"{d}\n{g}", (row["worst_real_fpr"] * 100, t * 100), fontsize=7)
    ax.set_xlabel("worst false-positive rate on real photos (%)  [OSV test / Street View / JPEG q50]")
    ax.set_ylabel("true-positive rate on unseen generator (%)")
    ax.set_title("Threshold frozen at validation 1% FPR")
    (ROOT / "figures/analysis").mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(ROOT / "figures/analysis/p2_two_axis.png", dpi=150)
    for d, row in out.items():
        print(d, row)


if __name__ == "__main__":
    main()
