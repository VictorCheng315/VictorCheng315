# Where Was This Photo Taken, and Is It Even Real?

**ADSP 32023 Advanced Computer Vision with Deep Learning, final project (University of Chicago, Autumn 2026)**

![Python](https://img.shields.io/badge/python-3.11%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c) ![Data](https://img.shields.io/badge/data-OpenStreetView--5M%20(CC--BY--SA%204.0)-green) ![Due](https://img.shields.io/badge/due-2026--12--09-orange)

A street photo goes viral. Can a model tell **where it was taken** and **whether it is real**? And does it rely on real visual evidence, or on shortcuts left by how the data was collected?

| | Problem | Task | Competing models |
|---|---|---|---|
| **P1** | Country classification | Street photo → one of 50 countries | CLIP ViT-B/16 vs ResNet-50 (zero-shot / kNN → linear probe → full fine-tune), then StreetCLIP ViT-L/14 fine-tuned at 336 px (champion) |
| **P2** | Fake detection | Real street photo vs AI-generated | CLIP features + logistic regression vs fine-tuned ResNet-50 vs frequency-spectrum baseline |

---

## Project status


| Rubric section | Points | Status |
|---|---|---|
| Abstract | 5 | Draft in `docs/report/01_abstract.md` |
| Exploratory data analysis | 15 | Done; write-up in `docs/report/02_eda.md` |
| Model training and evaluation | 40 | Done; tables and figures in `docs/report/03_results_tables.md` |
| Model operations | 10 | Draft in `docs/report/04_model_operations.md` |
| Conclusion and references | 10 | Draft in `docs/report/05_conclusion.md` |
| Presentation (15 min) | 20 | Not started |

## Headline results

All numbers are read from `results/`. Problem 1 is evaluated on 16,571 test photos whose photographer never appears in training (country-standardised accuracy, photographer-cluster bootstrap 95% CI).

| Result | Value |
|---|---|
| P1 fine-tuned StreetCLIP (336 px), unseen photographers | **74.1%** [72.5, 75.7] (chance 2%) |
| P1 fine-tuned CLIP ViT-B/16, unseen photographers | 58.6% [56.5, 60.2] |
| P1 full test set: StreetCLIP vs CLIP B/16 vs ResNet-50 (all fine-tuned) | 72.0% vs 57.1% vs 41.6% |
| P1 frozen StreetCLIP + linear probe (150 photos per country) | 61.0% |
| P2 CLIP + LR, unseen Kandinsky generator (threshold at 1% FPR) | 87% caught |
| P2 best detector on GPT-Image fakes (250 images) | 10% caught (21.6% without the extra downscale) |
| P1 StreetCLIP on GPT-Image fakes: "recognised as claimed country" | 89.2% (real photos: 67.9%) |

The full list of research questions and findings is in [STATUS.md](STATUS.md#2-research-questions-and-findings), and the full experiment log in [analysis/PROGRESS.md](analysis/PROGRESS.md).

---

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # or a conda env, Python 3.11+
pip install torch torchvision                        # pick the build for your GPU: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

Reading the results needs no data at all: open the rendered notebooks in `notebooks/*.html`. To train or evaluate models, download the data in the next section first.

## Data and model weights

Images and checkpoints are **not in git**. They are in the team Google Drive folder:

**[Google Drive: cvdl-final-project-data](https://drive.google.com/drive/folders/1G73SpW7BKxZBueSAzhdegqDSgqP4Pz9v)** (anyone with the link can view and upload; please don't delete or rename shared archives)

Unzip each archive **in the repository root**. The paths then match what the scripts expect.

| Archive | Unzips to | Contents | Size | Needed for |
|---|---|---|---|---|
| `osv50_images.zip` | `data/osv50/images/`, `data/osv50/meta/` | 150,000 real photos (256 px short side), 50 countries | 4.0 GB | Training or evaluating P1 |
| `p2_data.zip` | `data/p2/{images,analysis,features,meta}/` | Real, SDXL-Turbo, Kandinsky 2.2, GPT-Image, FLUX.2 and Google Street View images | 2.7 GB | P2 detectors, E7–E13 |
| `streetclip_handback.zip` | `checkpoints/`, `results/problem1/preds/` | Fine-tuned StreetCLIP weights and its val/test predictions | 1.2 GB | Problem 1 champion, E3/E4 re-runs |
| `checkpoints.zip` | `checkpoints/` | P1 CLIP B/16 and ResNet-50; P2 ResNet-50, CLIP + LR and FFT detectors | 0.5 GB | Inference without retraining |
| `osv50_seg.zip` | `data/osv50/seg/` | Segmentation masks (Mask2Former, 224 grid) for the occlusion and mirror analyses | 0.5 GB | Re-running E3 / E4 |

- **Metadata and splits** (`data/*/meta/`) are also in git, so EDA work only needs the repository.
- **Source dataset:** [OpenStreetView-5M](https://huggingface.co/datasets/osv5m/osv5m). The photos can be re-fetched with `scripts/01_select.py` → `03_download.py` (byte-range download; add `--short-side 512` for the high-resolution copy).
- **Not shared, because they can be regenerated:** cached features (`scripts/p1_10_extract_features.py`, `x05_backbone_features.py`).
- **Never commit images, features or weights.** `.gitignore` already excludes them.

## Repository layout

```
.
├── README.md                 you are here
├── STATUS.md                 rubric checklist, research questions, remaining work
├── CONTRIBUTING.md           how we work: branches, pull requests, commits, results
├── PLAN.md                   original execution plan and data decisions
├── analysis/                 research design, pre-registered predictions, experiment log, reviews
├── scripts/
│   ├── 01–05_*.py            data pipeline: select, map shards, download, split, quality filter
│   ├── p1_*.py               Problem 1: features, frozen models, fine-tuning
│   ├── p2_*.py               Problem 2: fake generation, features, detectors
│   ├── x00–x13_*.py          analysis experiments E1–E13 (one script per experiment)
│   ├── build_*_nb.py         build the result notebooks from results/
│   └── queues/               shell queues used to run the experiments
├── notebooks/                EDA, Problem 1, Problem 2 (.ipynb + rendered .html)
├── figures/                  every figure used in the report and slides
├── results/                  metrics and predictions (JSON / CSV) written by scripts
└── data/*/meta/              sample index, splits, fake-image table (images via Drive)
```

## Reproduce from scratch

```bash
bash scripts/run_p1_all.sh        # Problem 1, about 1.5 h on a 12 GB GPU
bash scripts/run_p2_generate.sh   # generate SDXL-Turbo / Kandinsky fakes, about 1.5 h
bash scripts/run_p2_models.sh     # Problem 2 detectors
python scripts/x01_unseen_photographer.py   # analysis experiments: each x*.py writes results/analysis/<id>.json
```

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) before your first pull request. In short: pick or open an issue, work on a branch, open a pull request into `main`, and get one review. Every number in the report must come from a file in `results/`.

## References

- Astruc et al., *OpenStreetView-5M: The Many Roads to Global Visual Geolocation*, CVPR 2024. [dataset](https://huggingface.co/datasets/osv5m/osv5m)
- Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), ICML 2021.
- Haas et al., *StreetCLIP* ([geolocal/StreetCLIP](https://huggingface.co/geolocal/StreetCLIP)), 2023.
- He et al., *Deep Residual Learning for Image Recognition* (ResNet), CVPR 2016.
- Sauer et al., *Adversarial Diffusion Distillation* (SDXL-Turbo), 2023; Razzhigaev et al., *Kandinsky*, 2023.
- Cheng et al., *Masked-attention Mask Transformer* (Mask2Former), CVPR 2022.

The full reference list is kept in the report.
