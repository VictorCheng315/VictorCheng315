"""E16 step 2: detector regimes R0 / R1 / R2 on frozen embeddings (analysis/DESIGN_P2_detection.md, version 3.1).

Reads the frozen manifest (x16a). Primary encoder CLIP ViT-B/16 (pooled, centre 224 crop); secondary StreetCLIP
(fine-tuned P1 champion, features from x15) for R0/R1 on the main sets only.
Procedure per fitted model: standardise (frozen R0 scaler for R0/R1; fold scaler for R2) -> weighted logistic regression
(C fixed from R0) -> decision scores -> thresholds = 99th / 95th percentile of the purged VAL reals' scores.
Bootstrap (2,000): clusters from the manifest; calibration-inclusive draws resample VAL-real photographers and recompute
each model's threshold; compared models share every draw.
Output: results/analysis/e16_detector_v2.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from x01_unseen_photographer import ROOT

P2 = ROOT / "data/p2"
FEAT = P2 / "features"
KS = [0, 10, 25, 50, 100, 150]
SEEDS = range(5)
NB = 2000
CGRID = [1e-4, 1e-3, 1e-2, 1e-1, 1, 10]
SCENES = ["a highway", "a city street", "a residential street", "a rural road", "a road through farmland",
          "a small town main street"]
VIEWS = ["a dashcam photo taken through a car windshield, with part of the car or a text overlay visible",
         "a clean street-level photo with no car parts or text overlay"]


# ---------------------------------------------------------------- features
class Feats:
    def __init__(self, man, encoder):
        self.enc, self.man = encoder, man
        ds = pd.read_csv(P2 / "meta/dataset.csv")
        self.pos = pd.Series(np.arange(len(ds)), index=ds.id)
        base = "clip_b16_pre" if encoder == "clip" else "streetclip_ft"
        self.base = np.load(FEAT / f"{base}.npy").astype(np.float32)
        self.cache = {}
        self.det = None

    def _extract(self, name, paths):
        f = FEAT / (f"e16_clip_{name}.npy" if self.enc == "clip" else f"streetclip_ft_{name}.npy")
        if not f.exists():
            if self.enc != "clip":
                raise FileNotFoundError(f)
            if self.det is None:
                from p2_score import Detectors
                self.det = Detectors()
            np.save(f, self.det.clip_features(list(paths)).astype(np.float32))
        return np.load(f)

    def get(self, rows, variant="path"):
        """rows: manifest slice; variant: path / path_native / path_arm / path_reenc / path_q50 / path_q50_native / jpeg50."""
        out = np.zeros((len(rows), self.base.shape[1]), np.float32)
        p2 = rows.kind.isin(["real", "easy", "hard", "heldout"]).values
        if variant == "path" and p2.any():
            out[p2] = self.base[self.pos.loc[rows.key[p2]].values]
        for kind, name in [("gpt", "gpt"), ("flux", "flux"), ("gsv_real", "gsv")]:
            m = (rows.kind == kind).values
            if m.any() and variant in ("path", "path_native", "path_q50", "path_q50_native", "path_arm", "path_reenc"):
                full = self.man[self.man.kind == kind]
                tag = {"path": name, "path_native": f"{name}_native", "path_q50": f"{name}_q50",
                       "path_q50_native": f"{name}_q50_native", "path_arm": f"{name}_arm", "path_reenc": f"{name}_reenc"}[variant]
                if variant in ("path_arm", "path_reenc"):
                    full = full[full[variant] != ""]
                if self.enc != "clip" and name == "gpt" and variant == "path_native":
                    tag = "gpt_image_native512"
                if self.enc != "clip" and name == "gpt" and variant == "path":
                    tag = "gpt_image"
                if self.enc != "clip" and name == "flux" and variant == "path":
                    tag = "flux2_klein4b"
                F = self._extract(tag, full[variant] if variant != "path" else full.path)
                idx = pd.Series(np.arange(len(full)), index=full.key)
                out[m] = F[idx.loc[rows.key[m]].values]
        if variant in ("path_arm", "path_reenc") and p2.any():
            full = self.man[(self.man[variant] != "") & self.man.kind.isin(["real", "easy"])]
            F = self._extract(f"p2_{variant[5:]}", full[variant])
            idx = pd.Series(np.arange(len(full)), index=full.key)
            out[p2] = F[idx.loc[rows.key[p2]].values]
        if variant == "jpeg50":
            full = self.man[(self.man.kind == "real") & (self.man.part == "test") & (self.man.purged.fillna("") == "")]
            F = self._extract("p2_jpeg50_real", [str(P2 / "analysis/robust/jpeg50" / f"{k}.jpg") for k in full.key])
            idx = pd.Series(np.arange(len(full)), index=full.key)
            out = F[idx.loc[rows.key].values]
        assert np.isfinite(out).all() and (np.abs(out).sum(1) > 0).all(), f"missing features for {variant}"
        return out


# ---------------------------------------------------------------- fitting
def weights(fam, policy):
    w = np.ones(len(fam))
    if policy == "unit":
        return w
    n_real = (fam == "real").sum()
    fakes = [f for f in np.unique(fam) if f != "real"]
    for f in fakes:
        m = fam == f
        w[m] = n_real / len(fakes) / m.sum()
    return w


def fit(X, y, fam, C, scaler, policy):
    m = LogisticRegression(C=C, max_iter=5000)
    m.fit(scaler.transform(X), y, sample_weight=weights(fam, policy))
    return lambda Z: m.decision_function(scaler.transform(Z))


# ---------------------------------------------------------------- bootstrap machinery
class Boot:
    """Pre-drawn cluster resamples, shared by every model."""

    def __init__(self, val_clusters, rng):
        self.rng, self.val_draws, self.sets = rng, [], {}
        u, inv = np.unique(val_clusters, return_inverse=True)
        self.val_groups = [np.flatnonzero(inv == i) for i in range(len(u))]
        for _ in range(NB):
            self.val_draws.append(np.concatenate([self.val_groups[i] for i in rng.integers(0, len(u), len(u))]))

    def register(self, name, clusters):
        u, inv = np.unique(clusters, return_inverse=True)
        groups = [np.flatnonzero(inv == i) for i in range(len(u))]
        self.sets[name] = [np.concatenate([groups[i] for i in self.rng.integers(0, len(u), len(u))]) for _ in range(NB)]


def rate(scores, thr):
    return float((scores >= thr).mean())


def thr_draws(val_scores, boot, f):
    return np.array([np.quantile(val_scores[v], 1 - f) for v in boot.val_draws])


def summarize(model_scores, val_scores, boot, name, td, fprs=(0.01, 0.05)):
    """model_scores: scores on set `name`; td: {f: per-draw calibrated thresholds}. Point rate and two CI types."""
    out = {}
    for f in fprs:
        thr = np.quantile(val_scores, 1 - f)
        pt = rate(model_scores, thr)
        fixed = [rate(model_scores[d], thr) for d in boot.sets[name]]
        cal = [rate(model_scores[d], t) for d, t in zip(boot.sets[name], td[f])]
        out[f"rate@{f:g}"] = pt
        out[f"rate@{f:g}_ci_fixed"] = list(np.percentile(fixed, [2.5, 97.5]))
        out[f"rate@{f:g}_ci_cal"] = list(np.percentile(cal, [2.5, 97.5]))
    return out


def paired(sa, va, sb, vb, boot, name, tda, tdb, f=0.01):
    """Difference in rate (model b minus model a) at each model's own calibrated threshold, calibration-inclusive:
    the same test-cluster and VAL-photographer draws for both models (tda/tdb: per-draw thresholds)."""
    ta, tb = np.quantile(va, 1 - f), np.quantile(vb, 1 - f)
    pt = rate(sb, tb) - rate(sa, ta)
    ds = [rate(sb[d], b_) - rate(sa[d], a_) for d, a_, b_ in zip(boot.sets[name], tda, tdb)]
    return {"diff": pt, "ci_cal": list(np.percentile(ds, [2.5, 97.5])), "p_two_sided": float(2 * min(np.mean(np.array(ds) <= 0), np.mean(np.array(ds) >= 0)))}


def assert_order_streetclip(man):
    """x15 cached StreetCLIP features for GPT / FLUX / Street View in e9_prompts_250 / gsv_meta order; check that the
    manifest lists them in the same order, since Feats maps rows by manifest position."""
    pr = pd.read_csv(ROOT / "analysis/e9_prompts_250.csv")
    for kind, folder in [("gpt", "gpt_image"), ("flux", "flux2_klein4b")]:
        want = [p for p in pr.pid if (P2 / "analysis/images" / folder / f"{p}.jpg").exists()]
        got = [k.replace("flux_", "") for k in man[man.kind == kind].key]
        assert want == got, f"StreetCLIP cache order differs for {kind}"
    assert list(pd.read_csv(P2 / "analysis/images/gsv_meta.csv").gid) == list(man[man.kind == "gsv_real"].key)


# ---------------------------------------------------------------- main
def acquisition_order(pool, seed):
    """Country-balanced prefixes: shuffle each country's 3 pool images, then take round 1 of all countries in a random
    country order, then round 2, then round 3."""
    rng = np.random.default_rng(seed)
    per = {c: list(g.key.values[rng.permutation(len(g))]) for c, g in pool.groupby("country")}
    order = []
    for r in range(max(len(v) for v in per.values())):
        cs = list(per); rng.shuffle(cs)
        order += [per[c][r] for c in cs if r < len(per[c])]
    return order


def run(encoder, man, out):
    F = Feats(man, encoder)
    live = man[man.purged.fillna("") == ""].copy()
    q = lambda **kw: live[np.logical_and.reduce([(live[k] == v) if not isinstance(v, list) else live[k].isin(v)
                                                  for k, v in kw.items()])]
    tr_r0 = q(part="train", kind=["real", "easy", "hard"])
    val_real = q(part="val", kind="real")
    val_fake = q(part="val", kind=["easy", "hard"])
    X0, y0, fam0 = F.get(tr_r0), (tr_r0.kind != "real").astype(int).values, tr_r0.family.values
    sc0 = StandardScaler().fit(X0)
    Xv, Xvf = F.get(val_real), F.get(val_fake)
    best = None
    for C in CGRID:
        s = fit(X0, y0, fam0, C, sc0, "balanced")
        auc = roc_auc_score(np.r_[np.zeros(len(Xv)), np.ones(len(Xvf))], np.r_[s(Xv), s(Xvf)])
        best = (C, auc) if best is None or auc > best[1] else best
    C = best[0]
    res = {"encoder": encoder, "C": C, "val_auc_r0": best[1], "n": {"train_r0": len(tr_r0), "val_real": len(val_real)}}
    rng = np.random.default_rng(0)
    boot = Boot(val_real.cluster_boot.values, rng)
    gpt_test, pool = q(kind="gpt", part="test"), q(kind="gpt", part="pool")
    K_all, K_test, K_train = q(kind="heldout"), q(kind="heldout", part="test"), q(kind="heldout", part="train")
    evals = {"osv_test_real": (q(part="test", kind="real"), "path"), "sdxl_easy": (q(part="test", kind="easy"), "path"),
             "sdxl_hard": (q(part="test", kind="hard"), "path"), "kandinsky_all": (K_all, "path"),
             "kandinsky_test_half": (K_test, "path"), "gpt": (gpt_test, "path"), "gpt_native": (gpt_test, "path_native"),
             "flux": (q(kind="flux"), "path"), "gsv_real": (q(kind="gsv_real"), "path")}
    if encoder != "clip":
        assert_order_streetclip(man)
    if encoder == "clip":
        evals.update({"gpt_q50": (gpt_test, "path_q50"), "gpt_native_q50": (gpt_test, "path_q50_native"),
                      "osv_jpeg50_real": (q(part="test", kind="real"), "jpeg50"),
                      "arm_gpt": (gpt_test, "path_arm"), "reenc_gpt": (gpt_test, "path_reenc"),
                      "arm_real": (live[(live.path_arm.fillna("") != "") & (live.kind == "real")], "path_arm"),
                      "reenc_real": (live[(live.path_reenc.fillna("") != "") & (live.kind == "real")], "path_reenc"),
                      "arm_easy": (live[(live.path_arm.fillna("") != "") & (live.kind == "easy")], "path_arm"),
                      "reenc_easy": (live[(live.path_reenc.fillna("") != "") & (live.kind == "easy")], "path_reenc")})
    EX = {k: F.get(r, v) for k, (r, v) in evals.items()}
    for k, (r, _) in evals.items():
        boot.register(k, r.cluster_boot.values)
    real_sets = {"osv_test_real", "gsv_real", "osv_jpeg50_real", "arm_real", "reenc_real"}

    def evaluate(score):
        vs = score(Xv)
        td = {f: thr_draws(vs, boot, f) for f in (0.01, 0.05)}
        o = {"val_threshold@0.01": float(np.quantile(vs, 0.99))}
        for k in evals:
            o[k] = summarize(score(EX[k]), vs, boot, k, td)
            o[k]["kind"] = "fpr" if k in real_sets else "tpr"
        osv = score(EX["osv_test_real"])
        for k in evals:
            if k not in real_sets:
                s = score(EX[k])
                o[k]["auc_vs_osv_test_real"] = float(roc_auc_score(np.r_[np.zeros(len(osv)), np.ones(len(s))], np.r_[osv, s]))
        return o, (vs, td)

    def train_with(extra_rows, extra_variant, policy, scaler=sc0, base=tr_r0):
        if len(extra_rows):
            Xe = F.get(extra_rows, extra_variant)
            X = np.r_[F.get(base), Xe]
            y = np.r_[(base.kind != "real").astype(int).values, np.ones(len(extra_rows), int)]
            fam = np.r_[base.family.values, extra_rows.family.values]
        else:
            X, y, fam = F.get(base), (base.kind != "real").astype(int).values, base.family.values
        return fit(X, y, fam, C, scaler, policy)

    # R1 (k = 0 is R0)
    variants = [("path", "balanced"), ("path", "unit")] + ([("path_native", "balanced")] if True else [])
    r1 = {}
    for variant, policy in variants:
        key = f"{variant}|{policy}"
        r1[key] = {}
        cache = {}
        for seed in SEEDS:
            order = acquisition_order(pool, seed)
            for k in KS:
                if k in (0, 150) and seed > 0:
                    r1[key][f"k{k}_s{seed}"] = r1[key][f"k{k}_s0"]
                    continue
                rows = pool.set_index("key").loc[order[:k]].reset_index() if k else pool.iloc[:0]
                score = train_with(rows, variant, policy)
                o, vs = evaluate(score)
                r1[key][f"k{k}_s{seed}"] = o
                cache[(k, seed)] = (score, vs)
        s0, (v0, t0) = cache[(0, 0)]
        s150, (v150, t150) = cache[(150, 0)]
        test_name = "gpt" if variant == "path" else "gpt_native"
        r1[key]["contrast_k150_minus_k0"] = {t: paired(s0(EX[t]), v0, s150(EX[t]), v150, boot, t, t0[0.01], t150[0.01])
                                            for t in evals}
        if key == "path|balanced":  # per-image scores of the primary pair, for the content-strata analysis
            pd.concat([pd.DataFrame({"set": t, "key": evals[t][0].key.values, "k0": s0(EX[t]), "k150": s150(EX[t])})
                       for t in evals]).assign(thr_k0=float(np.quantile(v0, 0.99)), thr_k150=float(np.quantile(v150, 0.99))
                       ).to_csv(P2 / "meta" / f"e16_scores_{encoder}.csv", index=False)
        r1[key]["cross_rendition_target"] = test_name
        print(encoder, key, "k0", round(r1[key]["k0_s0"][test_name]["rate@0.01"], 3), "k150",
              round(r1[key]["k150_s0"][test_name]["rate@0.01"], 3), r1[key]["contrast_k150_minus_k0"][test_name], flush=True)
    res["R1"] = r1
    # R2 (CLIP only)
    if encoder == "clip":
        r2 = {}
        sd = tr_r0
        folds = {"sdxl+kandinsky->gpt": ([sd, K_train.assign()], ["gpt"]),
                 "sdxl+gpt->kandinsky": ([sd, pool], ["kandinsky_test_half"]),
                 "kandinsky+gpt->sdxl": ([tr_r0[tr_r0.kind == "real"], K_train, pool], ["sdxl_easy", "sdxl_hard"])}
        baselines = {"sdxl+kandinsky->gpt": "sdxl->gpt", "sdxl+gpt->kandinsky": "sdxl->kandinsky"}
        for name, (parts, targets) in folds.items():
            base = pd.concat(parts, ignore_index=True)
            Xb = np.r_[F.get(parts[0])] if len(parts) == 1 else np.concatenate([F.get(p) for p in parts])
            sc = StandardScaler().fit(Xb)
            y = (base.kind != "real").astype(int).values
            score = fit(Xb, y, base.family.values, C, sc, "balanced")
            o, (vs, td) = evaluate(score)
            r2[name] = {t: o[t] for t in targets + ["osv_test_real", "gsv_real", "osv_jpeg50_real", "flux"]}
            if name in baselines:  # matched single-family baseline on identical test IDs: SDXL only, fold-style scaler
                scb = StandardScaler().fit(F.get(sd))
                sb = fit(F.get(sd), (sd.kind != "real").astype(int).values, sd.family.values, C, scb, "balanced")
                vb = sb(Xv)
                tb = thr_draws(vb, boot, 0.01)
                r2[name]["vs_" + baselines[name]] = {t: paired(sb(EX[t]), vb, score(EX[t]), vs, boot, t, tb, td[0.01]) for t in targets}
            print(encoder, "R2", name, {t: round(o[t]["rate@0.01"], 3) for t in targets}, flush=True)
        res["R2"] = r2
    out[encoder] = res


def strata(man):
    """Content strata from CLIP zero-shot text similarity (independent of any detector head)."""
    import torch
    from transformers import CLIPModel, CLIPTokenizer
    m = CLIPModel.from_pretrained("openai/clip-vit-base-patch16").eval()
    tok = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch16")
    with torch.no_grad():
        T = lambda xs: torch.nn.functional.normalize(
            m.text_projection(m.text_model(**tok(xs, padding=True, return_tensors="pt")).pooler_output), dim=-1)
        ts, tv = T([f"a photo of {s}" for s in SCENES]), T(VIEWS)
    F = Feats(man, "clip")
    live = man[man.purged.fillna("") == ""]
    sets = {"osv_test_real": live[(live.part == "test") & (live.kind == "real")], "gpt": live[(live.kind == "gpt") & (live.part == "test")],
            "kandinsky": live[live.kind == "heldout"], "sdxl_easy": live[(live.part == "test") & (live.kind == "easy")]}
    out = {}
    for k, r in sets.items():
        with torch.no_grad():
            e = torch.nn.functional.normalize(m.visual_projection(torch.as_tensor(F.get(r))), dim=-1)
        out[k] = pd.DataFrame({"key": r.key.values, "scene": np.array(SCENES)[(e @ ts.T).argmax(1).numpy()],
                               "view": np.array(["dashcam", "clean"])[(e @ tv.T).argmax(1).numpy()]})
    return out


def main():
    man = pd.read_csv(P2 / "meta/e16_manifest.csv", dtype=str, keep_default_na=False)
    out = {}
    dst = ROOT / "results/analysis/e16_detector_v2.json"
    run("clip", man, out)
    dst.write_text(json.dumps(out, indent=1, default=float))  # save before the optional parts
    st = strata(man)
    pd.concat([v.assign(set=k) for k, v in st.items()]).to_csv(P2 / "meta/e16_strata.csv", index=False)
    out["strata_counts"] = {k: v.groupby(["scene", "view"]).size().rename("n").reset_index().to_dict("records") for k, v in st.items()}
    try:
        run("streetclip", man, out)
    except FileNotFoundError as e:
        out["streetclip"] = {"skipped": f"missing cached features: {e}"}
    dst.write_text(json.dumps(out, indent=1, default=float))
    print("saved", flush=True)


if __name__ == "__main__":
    main()
