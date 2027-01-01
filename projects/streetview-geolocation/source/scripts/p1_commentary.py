# Commentary for notebooks/02_Problem1_Country.ipynb.
# Every number below was checked against the notebook outputs and the verification scripts
# (capped data, run of 2026-11-21). Re-check them if any model is re-run.

C["results"] = r"""
* **Fine-tuned CLIP is the best model**: 57.1% test accuracy (95% CI 54.9–59.1%), 84.9% top-5, macro-F1 0.567, median error 359 km, and 59.9% of photos placed within 500 km. Chance is 2%, and a perfect country classifier would still have a 190 km median error.
* **Validation and test agree within 1.5 points for every model** (largest gap: ResNet-50 linear probe, 1.4). So the choices made on val (k, weight decay, best epoch) carry over to unseen photographers.
* **The 95% intervals are about ±2 points.** They resample whole photographers, the unit that is really independent. Differences smaller than that should not be called real. In particular, **CLIP with no training at all (39.7%) and fully fine-tuned ResNet-50 (41.6%) are statistically tied**, as their intervals overlap. They even have the same median error (604 vs 606 km).
* All metrics were cross-checked: accuracy, top-5 and macro-F1 match scikit-learn exactly, and the saved predictions cover exactly the val and test photos with matching labels.
"""

C["stages"] = r"""
**What makes the difference?**
* **The starting point matters most.** At every stage CLIP is far ahead of ResNet-50: 40% vs 13% with no training, and 48% vs 19% with only the last layer trained. CLIP was pre-trained on 400 million image-text pairs from the web, where captions often name places, so its features already encode geography. ImageNet features describe objects ("car mirror", "trailer truck", "pole"), not places.
* **Training helps both, but in different places.** CLIP gains evenly: +8.7 points from training the last layer, then +8.7 from fine-tuning. ResNet-50 gains little from the last layer (+5.5) and a lot from fine-tuning (+22.7). Its features have to be re-learned for geography, while CLIP's mostly need re-weighting.
* **Distance error tells the same story.** Fine-tuning brings CLIP from 604 to 359 km median error, and ResNet-50 from 1,991 to 606 km.
"""

C["tuning"] = r"""
* **Prompt wording matters little for zero-shot.** Single prompts range from 37.2% to 39.7% on val. "Google Street View imagery from {country}" is the best single prompt, and the 8-prompt average (39.6%) matches it. We report the average so that no prompt was picked by looking at results.
* **kNN works best with many neighbours** (k = 50 for CLIP, 500 for ResNet-50), with a broad plateau. A single nearest neighbour is clearly worse (30.5% and 8.9%). On the grouped split there are no near-duplicates from the same drive, so the vote has to pool many similar-looking places.
* **The linear probe is insensitive to weight decay** until it becomes very strong. Every chosen value lies inside the searched range, not at its edge.
"""

C["curves"] = r"""
* Both models improve quickly and then level off. ResNet-50 reaches 42.1–42.4% val in epochs 6–8; CLIP reaches 57.3–57.7% in epochs 4–6. The best checkpoint (by val accuracy) is the last epoch in both cases, but the last two or three epochs add under half a point, so longer training would gain little.
* Training accuracy ends near 90% for both models while val stays near 42% and 58%. Some of this gap is normal: the training numbers use augmented crops, and the model has seen those photographers. But val loss stops improving from epoch 4–5, so the models are starting to memorise their training photographers. Stronger regularisation, or more photographers per country, would be the way to push further.
* **The photographer cap shows here.** In epoch 1, training accuracy is *below* or equal to val (ResNet 23.6% vs 28.6%, CLIP 48.9% vs 48.7%). Before the cap, ResNet's training accuracy was already 10 points above val after one epoch, when a few dominant photographers made up much of some countries' training data.
"""

C["errors"] = r"""
* **Most mistakes are between neighbours.** 75% of all errors stay on the correct continent. The most common confusions are Bulgaria → Romania (40% of Bulgarian photos), Estonia → Latvia (38%), Slovakia → Czechia (24%), Latvia → Lithuania (22%), Ireland → UK (20%), Belarus → Russia (20%), Canada → USA (20%) and Peru → Bolivia (19%). These pairs share road signs, markings, vegetation and often language families, so they are hard for humans too.
* **The hardest countries are small Central and Eastern European neighbours:** Bulgaria (14%), Slovakia (19%), Lithuania (20%), Estonia (21%), Czechia (24%) and Latvia (33%). The easiest are visually distinctive: New Zealand and Taiwan (both 88%), Japan (86%), India (84%), Australia (82%) and Tunisia (80%).
* **Left-hand-traffic countries (orange) are much easier:** 75% mean accuracy vs 52.5% for right-hand countries (Mann-Whitney p < 0.0001). This alone does **not** show that the model reads the driving side. Most left-hand countries are also geographically distinctive (island nations, South and Southeast Asia, Oceania). One hint that it does: when the model is wrong on a left-hand photo, 38% of the time it picks another left-hand country, about twice the 18% expected if mistakes were spread evenly over the 49 other countries (9 of them drive on the left). The mirror test will settle this.
* **The photographer cap fixed the worst failure.** Morocco is now at 54%; before the cap, with a single training photographer, it was 0.4% (1 of 237). Accuracy still correlates mildly with how concentrated a country's photographers are (Spearman ≈ −0.3). But zero-shot CLIP, which never sees training photos, shows the same correlation (−0.28), so what remains reflects which countries are hard, not memorised photographers.
"""

C["roc_distance"] = r"""
* **ROC:** macro one-vs-rest AUC is 0.952. Distinctive countries reach nearly perfect curves (Japan 0.986, Brazil 0.977); confusable ones are much lower (Slovakia 0.863).
* **A subtle point: fine-tuning raises accuracy but not AUC.** Fine-tuned CLIP has a slightly *lower* macro AUC than the CLIP linear probe (0.952 vs 0.959), even though it is at least as accurate in 46 of 50 countries. The drop is concentrated in the confusable neighbours: Bulgaria (0.926 → 0.818), Estonia (0.925 → 0.825), Lithuania (0.874 → 0.800) and Latvia (0.949 → 0.889). For most countries AUC is unchanged (median change −0.001). Fine-tuning makes sharper decisions between neighbours. When it confuses Estonia with Latvia, it gives Estonia almost no probability (the true class gets < 0.001 in 2.7% of its mistakes vs 1.3% for the linear probe), which hurts AUC, a ranking measure, for those countries. Overall, fine-tuned CLIP is still the *best calibrated* model: expected calibration error 0.028 (linear probe 0.049, zero-shot 0.076) and a lower log-loss (1.63 vs 1.72 and 1.97).
* **Distance:** fine-tuned CLIP places 60% of photos within 500 km and 88% within 2,500 km. Zero-shot CLIP and fine-tuned ResNet-50 have almost identical curves, matching their tied accuracy. The gap between every model and the "perfect country" curve comes from wrong countries; the floor itself (median 190 km) comes from describing a whole country by one point.
"""

C["fairness"] = r"""
* **A random split would have overstated accuracy by 11–18 points** for every model that learns from training photos: kNN +17 to +18, linear probes +11 to +13. The models recognise the photographer's car, camera and recurring scenes rather than the country.
* **The zero-shot control confirms it:** zero-shot CLIP never sees a training photo, and it scores the same on both splits (39.7% vs 39.0%). So the random test set is not simply easier; the gain comes from memorisation.
* With a random split, kNN picks small k (10) instead of 50–500, matching near-copies from the same drive. This is another sign of memorisation.
* Before the photographer cap, the same check showed +19 to +21 points. Capping each photographer at 10% of a country already removed part of the shortcut, and the grouped split removes the rest.
"""

C["summary"] = r"""
| Question | Answer |
|---|---|
| Best model | Fine-tuned CLIP ViT-B/16: **57.1%** accuracy (54.9–59.1%), 84.9% top-5, 359 km median error, macro AUC 0.952 |
| CLIP vs ResNet-50 | CLIP wins at every stage. CLIP with no training (39.7%) is statistically tied with fully fine-tuned ResNet-50 (41.6%) |
| What makes the difference | Pre-training on image-text pairs, i.e. starting from features that already encode places. Fine-tuning adds +9 points to CLIP and +23 to ResNet-50 |
| Where models fail | Small Central/Eastern European neighbours (Bulgaria 14%, Baltics 20–33%, Czechia/Slovakia ~20%); 75% of errors stay on the right continent |
| Fair testing | A random split inflates accuracy by 11–18 points; the zero-shot control is unchanged, so this is photographer memorisation. The photographer cap fixed Morocco (0.4% → 54%) |
| Open questions for the analyses | Do left-hand countries do well because of driving side (mirror test)? Which objects drive each country's prediction (covering experiments)? |
"""
