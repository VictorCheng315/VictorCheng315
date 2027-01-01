"""Report: confusion matrices, ROC curves and in-distribution metrics that the rubric asks for, for the CHAMPION models.

Problem 1 (country, champion = fine-tuned StreetCLIP 336 px; CLIP B/16 shown for comparison):
  F9  confusion matrix of StreetCLIP on the full test set (row-normalised, countries grouped by continent)
  F10 (a) per-country test accuracy, StreetCLIP vs CLIP B/16; (b) one-vs-rest ROC (macro average + 3 countries)
Problem 2 (real vs SDXL-Turbo fakes, the generator the detectors were trained on):
  F11 confusion matrices of the three detectors on the test set at the frozen 1%-FPR threshold (p2_eval protocol)
Numbers: results/analysis/e19_report_metrics.json (accuracy, F1, ROC-AUC, recall, FPR, top confusions).

Inputs: results/problem1/preds/{streetclip_finetune_336,clip_b16_finetune}__test.npz (team Drive; git ignores .npz)
        and data/p2/meta/preds_*.csv + dataset.csv (in git). Thresholds use p2_eval.thresholds (validation reals only).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, confusion_matrix, f1_score, roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p1_common import COUNTRIES
from p2_eval import DETECTORS, p2_table, thresholds
from x01_unseen_photographer import ROOT

OUT, PREDS = ROOT / "figures/report", ROOT / "results/problem1/preds"
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.titlesize": 10, "axes.titlelocation": "left", "axes.titlecolor": INK})
SEQ = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f0f5fc", "#9ec5f4", "#3987e5", "#184f95", "#0d366b"])
CONT = {**{c: "Europe" for c in "AT BE BG BY CH CY CZ DE DK EE ES FI FR GB GR HR HU IE IT LT LV NL NO PL PT RO RS RU SE SK".split()},
        **{c: "Asia" for c in "ID IN JP TH TR TW".split()}, **{c: "Africa" for c in "MA TN ZA".split()},
        **{c: "N. America" for c in "CA MX US".split()}, **{c: "S. America" for c in "AR BO BR CL CO PE".split()},
        **{c: "Oceania" for c in "AU NZ".split()}}
CONT_ORDER = ["Europe", "Asia", "Africa", "N. America", "S. America", "Oceania"]
ORDER = sorted(COUNTRIES, key=lambda c: (CONT_ORDER.index(CONT[c]), c))
NAME = {"streetclip_finetune_336": "StreetCLIP (fine-tuned, 336 px)", "clip_b16_finetune": "CLIP ViT-B/16 (fine-tuned)"}
DET_NAME = {"clip_linear": "CLIP + LR", "resnet50_finetune": "ResNet-50 fine-tuned", "fft_linear": "FFT + LR"}


def load_p1(m):
    z = np.load(PREDS / f"{m}__test.npz")
    return z["probs"].astype(np.float64), z["y"], z["ids"].astype(str)


def p1(metrics):
    ps, ys, ids_s = load_p1("streetclip_finetune_336")
    pb, yb, ids_b = load_p1("clip_b16_finetune")
    assert (ids_s == ids_b).all() and (ys == yb).all(), "the two prediction files must cover the same test rows"
    pred = ps.argmax(1)
    cm = confusion_matrix(ys, pred, labels=range(50), normalize="true")
    # ---- F9: confusion matrix ------------------------------------------------------------------
    o = [COUNTRIES.index(c) for c in ORDER]
    fig, ax = plt.subplots(figsize=(9.5, 8.6))
    im = ax.imshow(cm[np.ix_(o, o)], cmap=SEQ, vmin=0, vmax=1)
    ax.set_xticks(range(50), ORDER, fontsize=6.5, rotation=90); ax.set_yticks(range(50), ORDER, fontsize=6.5)
    for b in np.cumsum([sum(CONT[c] == k for c in ORDER) for k in CONT_ORDER])[:-1]:
        ax.axvline(b - 0.5, color=SURF, lw=2); ax.axhline(b - 0.5, color=SURF, lw=2)
    ax.set_xlabel("predicted country"); ax.set_ylabel("true country"); ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("StreetCLIP confusion matrix, full test set (rows sum to 100%; grouped by continent)")
    cb = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.01, format=matplotlib.ticker.PercentFormatter(1)); cb.outline.set_visible(False)
    fig.tight_layout(); OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "F9_p1_confusion_streetclip.png", dpi=200); plt.close(fig); print("wrote F9")

    # ---- F10: per-country accuracy + ROC -------------------------------------------------------
    acc_s = pd.Series({COUNTRIES[k]: (pred[ys == k] == k).mean() for k in range(50)})
    acc_b = pd.Series({COUNTRIES[k]: (pb.argmax(1)[yb == k] == k).mean() for k in range(50)})
    order = acc_s.sort_values().index
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [2.2, 1]})
    x = np.arange(50)
    a1.bar(x - 0.2, acc_b[order], 0.4, color=C[1], label=NAME["clip_b16_finetune"])
    a1.bar(x + 0.2, acc_s[order], 0.4, color=C[0], label=NAME["streetclip_finetune_336"])
    a1.set_xticks(x, order, rotation=90, fontsize=7); a1.set_ylim(0, 1)
    a1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1)); a1.grid(axis="y", color=GRID, lw=0.6); a1.set_axisbelow(True)
    a1.set_title("(a) Test accuracy per country (sorted by StreetCLIP)"); a1.legend(loc="upper left", frameon=False)
    yb1 = np.eye(50)[ys]
    grid = np.linspace(0, 1, 501)
    for m, p, col in [("clip_b16_finetune", pb, C[1]), ("streetclip_finetune_336", ps, C[0])]:
        tprs = [np.interp(grid, *roc_curve(yb1[:, k], p[:, k])[:2]) for k in range(50)]
        mauc = roc_auc_score(ys, p / p.sum(1, keepdims=True), multi_class="ovr", average="macro", labels=range(50))
        a2.plot(grid, np.mean(tprs, 0), color=col, lw=2, label=f"{NAME[m].split(' (')[0]} macro (AUC {mauc:.3f})")
        metrics["p1"][m] = {"macro_auc_ovr": float(mauc)}
    for c, ls in [("JP", ":"), ("SK", "--")]:
        k = COUNTRIES.index(c); fpr, tpr, _ = roc_curve(yb1[:, k], ps[:, k])
        a2.plot(fpr, tpr, color=C[0], lw=1.2, ls=ls, label=f"StreetCLIP {c} (AUC {auc(fpr, tpr):.3f})")
    a2.plot([0, 1], [0, 1], color=GRID, lw=1); a2.set_xlabel("false positive rate"); a2.set_ylabel("true positive rate")
    a2.set_title("(b) One-vs-rest ROC curves"); a2.legend(loc="lower right", fontsize=7.5, frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "F10_p1_per_country_roc.png", dpi=200); plt.close(fig); print("wrote F10")

    off = [(COUNTRIES[i], COUNTRIES[j], float(cm[i, j])) for i in range(50) for j in range(50) if i != j]
    wrong = pred != ys
    metrics["p1"]["streetclip_finetune_336"].update({
        "test_accuracy": float((pred == ys).mean()), "macro_f1": float(f1_score(ys, pred, average="macro")),
        "top_confusions": sorted(off, key=lambda t: -t[2])[:10],
        "errors_same_continent": float(np.mean([CONT[COUNTRIES[t]] == CONT[COUNTRIES[q]] for t, q in zip(ys[wrong], pred[wrong])])),
        "worst_countries": {c: float(v) for c, v in acc_s.sort_values().head(6).items()},
        "best_countries": {c: float(v) for c, v in acc_s.sort_values().tail(6).items()},
        "countries_better_than_b16": int((acc_s > acc_b).sum())})
    metrics["p1"]["clip_b16_finetune"].update({"test_accuracy": float((pb.argmax(1) == yb).mean())})


def p2(metrics):
    ds = p2_table()
    val_real = ds[(ds.split == "val") & (ds.kind == "real")]
    te = ds[(ds.split == "test") & ds.kind.isin(["real", "easy", "hard"])]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))
    for ax, d in zip(axes, DETECTORS):
        t = thresholds(val_real[d].values)[0.01]
        pred = (te[d].values >= t).astype(int); y = te.label.values
        cm = confusion_matrix(y, pred, labels=[0, 1])
        metrics["p2"][d] = {
            "threshold_1pct_fpr": t, "auc": float(roc_auc_score(y, te[d].values)),
            "accuracy": float((pred == y).mean()), "f1_fake": float(f1_score(y, pred)),
            "fpr_test_reals": float(pred[y == 0].mean()),
            "recall_easy": float((te[te.kind == "easy"][d] >= t).mean()), "recall_hard": float((te[te.kind == "hard"][d] >= t).mean()),
            "recall_kandinsky_heldout": float((ds[(ds.split == "test") & (ds.kind == "heldout")][d] >= t).mean()),
            "confusion": cm.tolist()}
        ax.imshow(cm, cmap=SEQ)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=12,
                        color=INK if cm[i, j] < cm.max() * 0.6 else "white")
        ax.set_xticks([0, 1], ["predicted real", "predicted fake"]); ax.set_yticks([0, 1], ["real", "fake"])
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        r = metrics["p2"][d]
        ax.set_title(f"{DET_NAME[d]}: acc {r['accuracy']:.1%}, F1 {r['f1_fake']:.3f}", fontsize=9.5)
    fig.suptitle("Test set, real vs SDXL-Turbo (easy + hard), threshold frozen at 1% FPR on validation reals",
                 x=0.01, ha="left", fontsize=10, fontweight="bold", color=INK)
    fig.tight_layout(); fig.savefig(OUT / "F11_p2_confusion_1pct.png", dpi=200); plt.close(fig); print("wrote F11")


def main():
    metrics = {"p1": {"streetclip_finetune_336": {}, "clip_b16_finetune": {}}, "p2": {}}
    p1(metrics)
    p2(metrics)
    out = ROOT / "results/analysis/e19_report_metrics.json"
    out.write_text(json.dumps(metrics, indent=2))
    # Table T10 for the report, written from the metrics above (no typed numbers).
    rows = ["**Table T10. Detectors on the known generator (SDXL-Turbo, test set: 1,500 real + 750 easy + 750 hard).** "
            "Threshold frozen at 1% FPR on validation real photos; accuracy and F1 over all 3,000 test images.", "",
            "| Detector | ROC-AUC | Accuracy | F1 (fake) | Recall easy | Recall hard | FPR on test reals |",
            "|---|---|---|---|---|---|---|"]
    for d in DETECTORS:
        r = metrics["p2"][d]
        rows.append(f"| {DET_NAME[d]} | {r['auc']:.4f} | {r['accuracy']:.1%} | {r['f1_fake']:.3f} | {r['recall_easy']:.1%} | "
                    f"{r['recall_hard']:.1%} | {r['fpr_test_reals']:.1%} |")
    (ROOT / "docs/report/03b_tables_x19.md").write_text(
        "<!-- Generated by scripts/x19_report_confusion_roc.py from results/analysis/e19_report_metrics.json -->\n\n"
        + "\n".join(rows) + "\n", encoding="utf-8")
    print("wrote docs/report/03b_tables_x19.md")
    print(json.dumps({k: {kk: {x: (round(y, 4) if isinstance(y, float) else y) for x, y in vv.items() if x not in ("top_confusions", "confusion", "worst_countries", "best_countries")}
                          for kk, vv in v.items()} for k, v in metrics.items()}, indent=1))


if __name__ == "__main__":
    main()
