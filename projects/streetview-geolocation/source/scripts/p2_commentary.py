# Commentary for notebooks/03_Problem2_FakeDetection.ipynb.
# Every number below was checked against the notebook outputs and separate verification runs (2026-11-26).

C["samples"] = r"""
* **Easy fakes** look like stock photography: clean roads, dramatic light, golden-hour sun, picturesque autumn trees. The real photos look like what they are: dashcam frames with windscreen reflections, bonnets, cluttered roadsides and flat light.
* **Hard fakes** are almost indistinguishable from their source photos by eye: the same scene, re-rendered by one diffusion step.
* **Kandinsky 2.2** produces a different, more cinematic look, with saturated colours and strong vignetting. It sometimes draws a dashboard or car interior when the prompt says "dashcam" or "from a car".
"""

C["shortcuts"] = r"""
These are single numbers per image that a detector could exploit without looking at content. AUC 0.5 means useless; 1.0 means the cue alone separates the classes.
* **JPEG quality cannot separate the classes** (AUC 0.50–0.52). The format-matching pipeline works: every image has the same size, subsampling and quality distribution, and no metadata. We checked all 21,000 files.
* **The image statistics that do differ are properties of the generated images, not of our pipeline:**
  * Easy fakes have **lower contrast** (AUC 0.74, median 50.9 vs 61.8) and are **sharper** (AUC 0.58). Their files are therefore larger (AUC 0.66).
  * Hard fakes are **smoother** than real photos (sharpness AUC 0.66, median 429 vs 738), so their files are smaller (AUC 0.62). We traced this to the generator: putting the original photos through SDXL's image encoder and decoder alone, with no diffusion step, already removes 54% of the sharpness drop, and the one diffusion step removes the rest.
* **A shortcut we created, and removed:** our first hard fakes were generated from our 256-px copies upscaled to 512. Sharpness alone then separated them with AUC 0.84. Regenerating from the 512-px originals, the same source as the real photos, brought this down to 0.66, the generator's own share.
* **Every simple cue stays at or below AUC 0.74.** The detectors below reach 0.99+, so they must use much more than these cues.
"""

C["results"] = r"""
* **On the generator they were trained on (SDXL-Turbo), both deep detectors are almost perfect.** The fine-tuned ResNet-50 reaches test AUC 0.9998 and 99.3% accuracy, flagging only 0.6% of real photos as fake. CLIP + logistic regression reaches AUC 0.997 and 96.7% accuracy, flagging 4.4% of real photos. Both catch essentially every easy fake. Hard fakes are slightly harder: ResNet catches 98.5% and CLIP 95.7%.
* **On a generator neither has seen (Kandinsky 2.2), the ranking flips.** CLIP keeps AUC 0.989 and catches 94.1% of the new fakes with the threshold chosen on SDXL validation data. ResNet-50 drops to AUC 0.940 and **catches only 56.7%**. This is the known weakness of fine-tuned CNN detectors: they learn the training generator's specific pixel fingerprint, which a different model family (Kandinsky uses a different image decoder) does not share. CLIP's features describe the image more generally, which is why the UnivFD paper proposed them.
* **The frequency-spectrum baseline (our own code)** is far weaker on SDXL (AUC 0.81). It struggles most with hard fakes (AUC 0.73), whose spectrum is almost the same as the source photo's. It does better on Kandinsky (AUC 0.87), whose spectrum differs more from real photos. Its high Kandinsky catch rate (88%) comes at a cost: it flags 31% of real photos as fake.
* **Champion-challenger verdict:** ResNet-50 is the champion if the generator is known. CLIP + logistic regression is the better choice for real-world fact-checking, where new generators appear all the time.
"""

C["roc"] = r"""
* The ROC curves show the same picture. On easy fakes both deep detectors sit in the top-left corner. On hard fakes ResNet stays there, and CLIP needs a few percent false positives to catch everything. On the held-out generator only CLIP stays close to the corner.
* The confusion matrices use the threshold chosen on validation. ResNet makes 21 mistakes out of 3,000 test images, CLIP 98, and the frequency baseline 801.
"""

C["training"] = r"""
* ResNet-50 learns the task within one epoch (val AUC 0.9987) and creeps up to 0.9998 by epoch 6, the epoch kept. Training accuracy reaches 99.9%. On SDXL data the task is close to saturated, so the interesting comparisons are the hard fakes and the held-out generator.
* Logistic regression picked moderate regularisation on validation (C = 0.01 for CLIP features, 0.1 for the spectrum). Both values lie inside the searched range.
"""

C["errors"] = r"""
* **ResNet-50's few mistakes** are mostly hard fakes it misses, scenes the generator re-rendered almost perfectly (an apartment block with palm trees, a parked van, mountains, trees), and real photos it flags. Those flagged real photos are close-up, flat scenes such as walls, doors, gates and shopfronts, whose smooth surfaces resemble the generator's smoothing.
* **Its accuracy does not depend on the final JPEG quality** (99.0–99.5% across all quality bins from 75 to 95) **or on the country** (95.0% for the US up to 100% for Tunisia; standard deviation 1.3 points across countries). So it is not using country content as a shortcut.
* **Caveat:** robustness was only tested within JPEG quality 75–95 at 256 px. Photos that are resized, cropped or screenshotted on social media would be harder, especially for ResNet-50, whose pixel-level cues are the most fragile.
"""

C["generators"] = r"""
Here we run the **Problem 1 country model** (fine-tuned CLIP) on the text-to-image fakes. If a fake really looks like the prompted country, the model should recognise it as often as it recognises real photos.
* **Generated images look like their country about half as often as real photos do.** Real test photos (same processing): 56.5% recognised. SDXL-Turbo fakes: 30.6%. Kandinsky fakes: 31.1%.
* **Some countries are rendered convincingly, others not at all.** SDXL-Turbo does best on the UK (78%), India (74%), Australia (73%), Austria (70%), Taiwan (69%) and Morocco (67%). Serbia (0%), Slovakia (1%), Romania (2%), Turkey (3%), Cyprus (4%) and Chile (5%) are almost never recognised.
* **The two generators agree on which countries they can and cannot picture** (Spearman 0.55 between SDXL and Kandinsky, p < 0.001). Recognition of fakes also partly follows recognition of real photos (0.43): countries that are distinctive in reality are easier to fake convincingly.
* **When a fake fails, it falls into a few "default" countries.** Wrong SDXL fakes are most often taken for Sweden (322 times), Denmark (253), Spain (226), Austria and Italy (200 each), and 70% stay on the right continent. The generator seems to fall back on a generic northern- or southern-European look when it does not know a country well. Ireland becomes the UK in 81 of 100 fakes, Finland becomes Sweden (51), Portugal becomes Spain (39) and Japan becomes Taiwan (31).
* In 7 countries the fakes were recognised *more* often than the real test photos (e.g. Austria +17, Czechia +14 points). The real baseline has only 30 photos per country (about ±9 points of noise), so most of these gaps are within noise. A few may reflect fakes that are more "textbook" than real streets.
"""

C["custom"] = r"""
| Component | File | Why it was needed |
|---|---|---|
| JPEG-chain matching | `scripts/p2_30_format.py` | Reproduces the real photos' history exactly: quality 75 (verified: identical quantisation tables), DCT-domain halving, quality 90, then a shared random quality 75–95. Without it, a detector could learn "compressed twice = real" |
| Original-photo fetcher for img2img | `scripts/p2_15_fetch_originals.py` | Byte-range download of the 5,000 source originals. It removed a sharpness shortcut our own pipeline had created (AUC 0.84 → 0.66). Verified: re-processing the originals reproduces our stored copies exactly |
| Radial power-spectrum features | `scripts/p2_40_features.py` | Azimuthally averaged log power spectrum (128 bins), after Durall et al. 2020; no library provides it |
| Shortcut audit | this notebook, section 2 | AUC of every simple cue (quality, file size, brightness, contrast, sharpness, saturation) as a lower bar the detectors must beat |
| Validation-chosen threshold | `scripts/p2_50_detectors.py` | Maximum balanced accuracy on validation, applied unchanged to test and to the unseen generator |
| Generator-vs-country analysis | `scripts/p2_70_country_of_fakes.py` | Runs the Problem 1 model on generated images to measure how well each generator pictures each country |

**Reused models and code (cited):** SDXL-Turbo (`stabilityai/sdxl-turbo`, Sauer et al., 2023) with the fp16-safe VAE (`madebyollin/sdxl-vae-fp16-fix`); Kandinsky 2.2 (`kandinsky-community/kandinsky-2-2-decoder`, Razzhigaev et al., 2023), both via Hugging Face `diffusers`. CLIP ViT-B/16 via `transformers`; ResNet-50 via `torchvision`; logistic regression and metrics from `scikit-learn`. Method references: Ojha et al. 2023 (UnivFD), Wang et al. 2020 (CNN-generated images), Durall et al. 2020 (spectral traces).
"""

C["summary"] = r"""
| Question | Answer |
|---|---|
| Best detector on the known generator | Fine-tuned ResNet-50: AUC 0.9998, 99.3% accuracy, 0.6% false alarms |
| Best detector on an unseen generator | CLIP + logistic regression: AUC 0.989, catches 94.1% of Kandinsky fakes (ResNet-50: 56.7%) |
| Easy vs hard fakes | Text-to-image fakes are caught ~100%; one-step img2img fakes are harder (CLIP 95.7%, ResNet 98.5%, spectrum AUC 0.73) |
| Is it cheating on format? | No: JPEG quality is useless as a cue (AUC ~0.5). Remaining low-level differences (contrast, smoothing) belong to the generators, and every simple cue stays at or below AUC 0.74 |
| How well do generators picture countries? | Half as well as reality (31% vs 56.5% recognised). They fail on Serbia, Slovakia, Romania and Turkey, and fall back on a generic Swedish/Danish/Spanish look |
| Recommendation for fact-checkers | Use the CLIP-based detector, and retrain whenever a new generator appears (see Model Operations) |
"""
