"""Report figures for the analysis experiments (issue #4). Every number is read from results/; nothing is typed in.

Writes figures/report/F1..F8 *.png:
  F1 Problem 1 model ladder (unseen-photographer accuracy, E1)
  F2 Frozen backbone screen (E5c)
  F3 Occlusion effects by segment, StreetCLIP vs CLIP B/16 (E3b)
  F4 Mirror test D by stratum, both models (E4)
  F5 Country model on real and generated images (E14, Q9 / Q7b)
  F6 Detector recall on unseen generators at the 1% FPR threshold (E9-E15)
  F7 False alarms on real photos from different sources (E8-E15)
  F8 Adaptation curve: adding GPT-Image examples to training (E16)
Palette: reference categorical slots in fixed order (blue, orange, aqua, yellow, magenta), validated with the dataviz
palette checker (light surface); values are printed on every mark because three slots are below 3:1 contrast.
"""
import json
import textwrap
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from x01_unseen_photographer import ROOT

R = ROOT / "results/analysis"
OUT = ROOT / "figures/report"
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.titlesize": 10, "axes.titlelocation": "left", "axes.titlecolor": INK})
load = lambda f: json.loads((R / f).read_text())


def finish(fig, ax, name, note=None):
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    if note:
        fig.text(0.01, 0.01, textwrap.fill(note, 135), fontsize=7, color=INK2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.07 if note else 0, 1, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", name)


def hbars(ax, labels, vals, cis, colors, fmt="{:.1f}%", scale=100):
    y = np.arange(len(labels))[::-1]
    v = np.array(vals) * scale
    lo = v - np.array([c[0] for c in cis]) * scale
    hi = np.array([c[1] for c in cis]) * scale - v
    ax.barh(y, v, height=0.62, color=colors, edgecolor=SURF, linewidth=2)
    ax.errorbar(v, y, xerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=1, capsize=2)
    for yy, vv, h in zip(y, v, hi):
        ax.text(vv + h + 1, yy, fmt.format(vv), va="center", fontsize=8, color=INK)
    ax.set_yticks(y, labels)


def f1():
    e = load("e1_unseen_photographer.json")["models"]
    rows = [("StreetCLIP ViT-L/14, fine-tuned (336 px)", "streetclip_finetune_336", 0),
            ("CLIP ViT-B/16, fine-tuned", "clip_b16_finetune", 1), ("CLIP ViT-B/16, linear probe", "clip_linear", 1),
            ("CLIP ViT-B/16, kNN", "clip_knn", 1), ("CLIP ViT-B/16, zero-shot", "clip_zeroshot", 1),
            ("ResNet-50, fine-tuned", "resnet50_finetune", 2), ("ResNet-50, linear probe", "resnet50_linear", 2),
            ("ResNet-50, kNN", "resnet50_knn", 2)]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    hbars(ax, [r[0] for r in rows], [e[r[1]]["unseen_std_acc"] for r in rows], [e[r[1]]["unseen_ci"] for r in rows],
          [C[r[2]] for r in rows])
    ax.axvline(2, color=INK2, linewidth=0.8, linestyle=":")
    ax.text(2.5, 7.45, "chance 2%", fontsize=7, color=INK2)
    ax.set_xlim(0, 85); ax.set_xlabel("Country accuracy on photographers never seen in training (%)")
    ax.set_title("Problem 1: zero-shot to fine-tuning (50 countries)")
    finish(fig, ax, "F1_p1_model_ladder", "16,571 unseen-photographer test photos; country-standardised accuracy; "
           "95% CI, photographer-cluster bootstrap. Source: e1_unseen_photographer.json")


def f2():
    e = load("e5c_backbones.json")
    rows = [("StreetCLIP, 336 px (geolocation-tuned CLIP-L/14)", "streetclip_336", 0),
            ("CLIP-L/14, 336 px", "clip_l14_336", 1), ("CLIP-L/14, 224 px", "clip_l14_224", 1),
            ("SigLIP 2 So400m, 256 px", "siglip2_so400m_256", 2), ("DINOv3 ViT-L/16, 256 px", "dinov3_l16_256", 3),
            ("Reference: CLIP B/16 fine-tuned, all 105k", "clip_b16_finetuned_full_train_same_rows", 4)]
    fig, ax = plt.subplots(figsize=(7, 2.9))
    hbars(ax, [r[0] for r in rows], [e[r[1]]["unseen_std_acc"] for r in rows], [e[r[1]]["ci"] for r in rows],
          [C[r[2]] for r in rows])
    ax.set_xlim(0, 75); ax.set_xlabel("Unseen-photographer accuracy, frozen encoder + LR (%)")
    ax.set_title("Problem 1 backbone screen (frozen, 150 photos/country)")
    finish(fig, ax, "F2_backbone_screen", "Frozen features, converged logistic regression, C chosen on validation; "
           "same 5,000 test photos for all rows. Source: e5c_backbones.json")


def dots(ax, labels, series, names, legend_loc="lower right"):
    """series: list of [(point, lo, hi, significant)]; one row per label, offset per series."""
    y = np.arange(len(labels))[::-1]
    off = np.linspace(-0.16, 0.16, len(series))
    for k, (s, nm) in enumerate(zip(series, names)):
        for yy, (p, lo, hi, sig) in zip(y + off[k], s):
            ax.plot([lo, hi], [yy, yy], color=C[k], linewidth=1.2)
            ax.plot(p, yy, "o", markersize=6, color=C[k] if sig else SURF, markeredgecolor=C[k], markeredgewidth=1.4)
        ax.plot([], [], "o", color=C[k], label=nm)
    ax.axvline(0, color=INK2, linewidth=0.8)
    ax.set_yticks(y, labels)
    ax.legend(frameon=False, loc=legend_loc, fontsize=8)


def f3():
    a, b = load("e3b_occlusion_rowmatched_streetclip.json"), load("e3b_occlusion_rowmatched.json")
    cls = ["lane_markings", "buildings", "poles", "vegetation", "road", "sky", "vehicles", "traffic_signs"]
    lab = [f"{c.replace('_', ' ')} (n={a[c]['n_images']})" for c in cls]
    ser = [[(d[c]["effect"], d[c]["ci"][0], d[c]["ci"][1], d[c]["p_holm"] < 0.05) for c in cls] for d in (a, b)]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    dots(ax, lab, ser, ["StreetCLIP (champion)", "CLIP B/16"])
    ax.set_xlabel("Extra drop in log p(true country) when the segment is masked, vs a same-row control")
    ax.set_title("Problem 1: which parts of the street the model uses")
    finish(fig, ax, "F3_occlusion_cues", "1,000 unseen-photographer test photos (20 per country); mean fill; "
           "95% CI, photographer-cluster bootstrap; filled marker = significant after Holm correction. "
           "Source: e3b_occlusion_rowmatched*.json")


def f4():
    sa, sb = load("e4_mirror_strata_streetclip.json"), load("e4_mirror_strata.json")
    ma, mb = load("e4_mirror_streetclip.json"), load("e4_mirror.json")
    rows = [("All test photos", "D"), ("No text in view", "D_text_free"), ("Ego vehicle masked", "D_ego_photos_masked"),
            ("No ego vehicle in view", "D_no_ego_photos")]
    get = lambda m, s, k: m[k] if k == "D" else s[k]
    ser = [[(100 * get(m, s, k)[0], 100 * get(m, s, k)[1], 100 * get(m, s, k)[2], get(m, s, k)[3] < 0.05) for _, k in rows]
           for m, s in ((ma, sa), (mb, sb))]
    fig, ax = plt.subplots(figsize=(7, 2.8))
    dots(ax, [r[0] for r in rows], ser, ["StreetCLIP (champion)", "CLIP B/16"], legend_loc="upper left")
    ax.set_xlabel("D: probability shift toward the other driving side after mirroring, net of control (pt)")
    ax.set_title("Problem 1: has the model learned which side cars drive on?")
    finish(fig, ax, "F4_mirror_test", "Left-driving minus right-driving photos; control = rotation + crop matched to the "
           "flip's accuracy drop on validation. Filled = p < 0.05. Source: e4_mirror*.json")


def f5():
    a, b = load("e14_country_of_images_streetclip.json")["sets"], load("e14_country_of_images.json")["sets"]
    rows = [("Real photos (our test split)", "real_test"), ("Google Street View real photos", "gsv"),
            ("GPT-Image fakes", "gpt_image"), ("SDXL-Turbo fakes", "sdxl_easy"), ("Kandinsky 2.2 fakes", "kandinsky"),
            ("FLUX.2 fakes (n = 31)", "flux2_klein4b")]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    y = np.arange(len(rows))[::-1]
    for k, (d, nm) in enumerate([(a, "StreetCLIP (champion)"), (b, "CLIP B/16")]):
        v = np.array([d[r]["accuracy"] for _, r in rows]) * 100
        lo = v - np.array([d[r]["ci"][0] for _, r in rows]) * 100
        hi = np.array([d[r]["ci"][1] for _, r in rows]) * 100 - v
        yy = y + (0.19 if k == 0 else -0.19)
        ax.barh(yy, v, height=0.36, color=C[k], edgecolor=SURF, linewidth=2, label=nm)
        ax.errorbar(v, yy, xerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=0.8, capsize=1.5)
        for q, w, h in zip(yy, v, hi):
            ax.text(w + h + 1, q, f"{w:.0f}%", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y, [r[0] for r in rows]); ax.set_xlim(0, 105)
    ax.set_xlabel("Share assigned to the true / prompted country (%)")
    ax.set_title("Do generated streets look like the country they claim?")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    finish(fig, ax, "F5_country_of_generated_images", "All images 256 x 256 (same pipeline); StreetCLIP sees them "
           "upsampled to 336. 95% CI bootstrap. Source: e14_country_of_images*.json")


def f6():
    s, e15 = load("p2_summary.json"), load("e15_streetclip_detector.json")
    dets = [("CLIP + LR (champion)", s["clip_linear"]["tpr_unseen"]), ("Community Forensics (2025, external)", s["commfor"]["tpr_unseen"]),
            ("ResNet-50 fine-tuned", s["resnet50_finetune"]["tpr_unseen"]), ("FFT spectrum + LR", s["fft_linear"]["tpr_unseen"]),
            ("StreetCLIP + LR", e15["tpr"])]
    gens = [("Kandinsky 2.2\n(n=1,000)", "kandinsky"), ("FLUX.2\n(n=31)", "flux2_klein4b"),
            ("GPT-Image\n(n=250)", "gpt_image"), ("GPT-Image, native\ncrop (n=250)", "gpt_image_native512")]
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    x = np.arange(len(gens)); w = 0.16
    for k, (nm, d) in enumerate(dets):
        v = np.array([d[g] for _, g in gens]) * 100
        xx = x + (k - 2) * w
        ax.bar(xx, v, width=w, color=C[k], edgecolor=SURF, linewidth=1.5, label=nm)
        for q, h in zip(xx, v):
            ax.text(q, h + 1.2, f"{h:.0f}", ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(x, [g[0] for g in gens]); ax.set_ylim(0, 100)
    ax.set_ylabel("Fakes caught at 1% FPR on real photos (%)"); ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_title("Problem 2: detectors trained on SDXL-Turbo, tested on generators they never saw")
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper right")
    ax.set_axisbelow(True)
    fig.text(0.01, 0.01, "Threshold frozen on validation real photos. Source: p2_summary.json, e15_streetclip_detector.json",
             fontsize=7, color=INK2, wrap=True)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(OUT / "F6_detectors_unseen_generators.png", dpi=200); plt.close(fig)
    print("wrote F6_detectors_unseen_generators")


def f7():
    s, e15 = load("p2_summary.json"), load("e15_streetclip_detector.json")
    dets = [("CLIP + LR (champion)", s["clip_linear"]["fpr"]), ("Community Forensics", s["commfor"]["fpr"]),
            ("ResNet-50 fine-tuned", s["resnet50_finetune"]["fpr"]), ("FFT spectrum + LR", s["fft_linear"]["fpr"]),
            ("StreetCLIP + LR", e15["fpr"]["0.01"])]
    srcs = [("Our test photos", "osv_test"), ("Google Street View", "street_view"), ("Our photos, JPEG q50", "osv_jpeg50")]
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    x = np.arange(len(srcs)); w = 0.16
    for k, (nm, d) in enumerate(dets):
        v = np.array([d.get(g, np.nan) for _, g in srcs]) * 100
        xx = x + (k - 2) * w
        ax.bar(xx, np.nan_to_num(v), width=w, color=C[k], edgecolor=SURF, linewidth=1.5, label=nm)
        for q, h in zip(xx, v):
            ax.text(q, (0 if np.isnan(h) else h) + 0.6, "n/a" if np.isnan(h) else f"{h:.1f}", ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(x, [g[0] for g in srcs]); ax.set_ylabel("Real photos flagged as fake (%)")
    ax.grid(axis="y", color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    ax.set_title("Problem 2: false alarms on real photos from other sources (target 1%)")
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper left"); ax.set_ylim(0, 32)
    fig.text(0.01, 0.01, "Same frozen thresholds as F6. n/a: not evaluated. Source: p2_summary.json, e15_streetclip_detector.json",
             fontsize=7, color=INK2, wrap=True)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(OUT / "F7_false_alarms_by_source.png", dpi=200); plt.close(fig)
    print("wrote F7_false_alarms_by_source")


def f8():
    r = load("e16_detector_v2.json")["clip"]["R1"]["path|balanced"]
    ks = [0, 10, 25, 50, 100, 150]
    sets = [("GPT-Image test (downscaled)", "gpt", 0), ("GPT-Image test, JPEG q50", "gpt_q50", 1),
            ("GPT-Image test, native crop", "gpt_native", 2), ("Kandinsky (unseen)", "kandinsky_all", 3)]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ends = []
    for nm, key, c in sets:
        per = np.array([[r[f"k{k}_s{s}"][key]["rate@0.01"] for k in ks] for s in range(5)]) * 100
        for row in per:
            ax.plot(ks, row, color=C[c], linewidth=0.6, alpha=0.35)
        m = per.mean(0)
        ax.plot(ks, m, color=C[c], linewidth=2, marker="o", markersize=4, label=nm)
        ends.append([m[-1], m[-1], c])
    ends.sort(key=lambda e: -e[0])
    for i in range(1, len(ends)):
        ends[i][1] = min(ends[i][1], ends[i - 1][1] - 4.5)
    for v, ypos, c in ends:
        ax.text(153, ypos, f"{v:.0f}%", va="center", fontsize=7.5, color=INK)
    ax.set_xlim(-3, 165); ax.set_ylim(0, 100); ax.set_xticks(ks)
    ax.set_xlabel("GPT-Image images added to the training set (k)")
    ax.set_ylabel("Caught at 1% FPR (%)"); ax.grid(axis="y", color=GRID, linewidth=0.6); ax.set_axisbelow(True)
    c = r["contrast_k150_minus_k0"]["gpt"]
    ax.set_title(f"Problem 2: adding examples of a new generator (k = 150 vs 0: +{100 * c['diff']:.0f} pt)")
    ax.legend(frameon=False, fontsize=7.5, loc="center right")
    fig.text(0.01, 0.01, "CLIP + LR, balanced weights, photographer-purged splits; thin lines = 5 acquisition orders, "
             "thick = mean; 100 held-out GPT test images. Source: e16_detector_v2.json", fontsize=7, color=INK2, wrap=True)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(OUT / "F8_adaptation_curve.png", dpi=200); plt.close(fig)
    print("wrote F8_adaptation_curve")


if __name__ == "__main__":
    for f in (f1, f2, f3, f4, f5, f6, f7, f8):
        f()
