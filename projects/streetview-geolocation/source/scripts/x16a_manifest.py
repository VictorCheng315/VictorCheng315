"""E16 step 1: derivatives, CLIP features, duplicate audit and the frozen partition manifest
(analysis/DESIGN_P2_detection.md, version 3). Run once, before any E16 detector score.

1. Derivative images (data/p2/analysis/e16/): JPEG q50 copies of every GPT-Image file (both renditions), and the
   resampling arm (Lanczos 256 -> 128 -> 256, re-saved with the image's own final quality) for the 100 GPT test
   images, 300 test reals and 300 SDXL easy test fakes (IDs drawn with seed 0).
2. CLIP ViT-B/16 pooled features (same transform as p2_score.Detectors: centre 224 crop, no resize) for every image
   not covered by data/p2/features/clip_b16_pre.npy; cached in data/p2/features/e16_clip_<set>.npy.
3. Duplicate audit: exact decoded-pixel hashes and CLIP cosine >= 0.97 nearest neighbours.
4. Partitions (photographer purge, GPT 2 test + 3 pool per country with prompt and duplicate groups intact,
   Kandinsky 10 / 10 per country), duplicate resolution, disjointness asserts.
Outputs: data/p2/meta/e16_manifest.csv, results/analysis/e16_partition_tables.json
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2_eval import p2_table
from x01_unseen_photographer import ROOT

P2 = ROOT / "data/p2"
A = P2 / "analysis"
E16 = A / "e16"
FEAT = P2 / "features"
COS = 0.97


def q_final(key):
    return 75 + int(hashlib.md5(key.encode()).hexdigest(), 16) % 21


def resample_arm(src, dst, q):
    if not dst.exists():
        im = Image.open(src).convert("RGB")
        im.resize((128, 128), Image.LANCZOS).resize((256, 256), Image.LANCZOS).save(dst, "JPEG", quality=int(q))


def reencode(src, dst, q):
    """Control for the resampling arm: the same extra JPEG save at the same quality, without resampling."""
    if not dst.exists():
        Image.open(src).convert("RGB").save(dst, "JPEG", quality=int(q))


def q50(src, dst):
    if not dst.exists():
        Image.open(src).convert("RGB").save(dst, "JPEG", quality=50)


def pixel_hash(p):
    return hashlib.md5(np.asarray(Image.open(p).convert("RGB")).tobytes()).hexdigest()


def gsv_clusters(lat, lon, km=1.0):
    """Connected components of photos within `km` of each other (single linkage), so neighbouring cells merge."""
    from scipy.sparse.csgraph import connected_components
    from sklearn.neighbors import BallTree
    X = np.radians(np.c_[lat, lon])
    nb = BallTree(X, metric="haversine").query_radius(X, r=km / 6371.0)
    import scipy.sparse as sp
    rows = np.repeat(np.arange(len(X)), [len(n) for n in nb]); cols = np.concatenate(nb)
    _, lab = connected_components(sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(X),) * 2))
    return [f"gsvloc:{x}" for x in lab]


def template(prompt, country_name):
    return prompt.replace(f" in {country_name}", " in <C>") if isinstance(prompt, str) else ""


def main():
    rng = np.random.default_rng(0)
    out_manifest = P2 / "meta/e16_manifest.csv"
    assert not out_manifest.exists(), "manifest is frozen; delete it deliberately to rebuild"
    ds = p2_table()
    from p1_common import COUNTRY_NAMES
    # ---------- base rows: OSV reals, SDXL easy / hard, Kandinsky ----------
    b = ds[ds.kind.isin(["real", "easy", "hard", "heldout"])].copy().reset_index(drop=True)
    b["family"] = b.kind.map({"real": "real", "easy": "sdxl", "hard": "sdxl", "heldout": "kandinsky"})
    b["part"] = b.split
    b["purged"] = ""
    pc = b[b.kind.isin(["real", "hard"])]
    cre = {s: set(pc[pc.split == s].cluster) for s in ["train", "val", "test"]}
    m_tr = b.kind.isin(["real", "hard"]) & (b.split == "train") & b.cluster.isin(cre["val"] | cre["test"])
    m_va = b.kind.isin(["real", "hard"]) & (b.split == "val") & b.cluster.isin(cre["test"])
    b.loc[m_tr | m_va, "purged"] = "photographer"
    tmpl = [template(p, COUNTRY_NAMES[c]) for p, c in zip(b.prompt, b.country)]
    b["cluster_boot"] = np.where(b.kind.isin(["real", "hard"]), b.cluster, ["tmpl:" + t for t in tmpl])
    b["key"], b["path"], b["path_native"], b["style"] = b.id, [str(P2 / p) for p in b.path], "", ""
    b["q"] = [q_final(i) for i in b.id]
    # ---------- GPT-Image, FLUX.2, Street View ----------
    pr = pd.read_csv(ROOT / "analysis/e9_prompts_gpt.csv")
    g = pd.DataFrame({"key": pr.pid, "kind": "gpt", "family": "gpt", "country": pr.country, "style": pr["style"],
                      "prompt": pr.prompt, "part": "", "purged": "",
                      "path": [str(A / "images/gpt_image" / f"{p}.jpg") for p in pr.pid],
                      "path_native": [str(A / "images/gpt_image_native512" / f"{p}.jpg") for p in pr.pid],
                      "q": [q_final(f"gpt_image_{p}") for p in pr.pid]})
    f250 = pd.read_csv(ROOT / "analysis/e9_prompts_250.csv")
    f250 = f250[[(A / "images/flux2_klein4b" / f"{p}.jpg").exists() for p in f250.pid]]
    fl = pd.DataFrame({"key": "flux_" + f250.pid, "kind": "flux", "family": "flux", "country": f250.country,
                       "style": f250["style"], "prompt": f250.prompt, "part": "test", "purged": "",
                       "path": [str(A / "images/flux2_klein4b" / f"{p}.jpg") for p in f250.pid], "path_native": "",
                       "cluster_boot": "flux_" + f250.pid, "q": 0})
    gm = pd.read_csv(A / "images/gsv_meta.csv")
    gs = pd.DataFrame({"key": gm.gid, "kind": "gsv_real", "family": "real", "country": gm.country, "style": "",
                       "prompt": "", "part": "test", "purged": "",
                       "path": [str(A / "images/gsv" / f"{x}.jpg") for x in gm.gid], "path_native": "",
                       "cluster_boot": gsv_clusters(gm.lat.values, gm.lon.values), "q": 0})
    # ---------- CLIP features + duplicate audit (before any split is drawn) ----------
    from p2_score import Detectors
    det = Detectors()
    Xb = np.load(FEAT / "clip_b16_pre.npy").astype(np.float32)
    ds_pos = pd.Series(np.arange(len(ds)), index=ds.id)
    Xb = Xb[ds_pos.loc[b.key].values]

    def feats(name, paths):
        f = FEAT / f"e16_clip_{name}.npy"
        if not f.exists():
            np.save(f, det.clip_features(list(paths)).astype(np.float32))
        return np.load(f)
    Xg, Xgn, Xf, Xs = feats("gpt", g.path), feats("gpt_native", g.path_native), feats("flux", fl.path), feats("gsv", gs.path)
    allrows = pd.concat([b[["key", "kind", "part", "path"]], g[["key", "kind", "part", "path"]]], ignore_index=True)
    X = np.concatenate([Xb, Xg])
    Z = X / np.linalg.norm(X, axis=1, keepdims=True)
    hashes = [pixel_hash(p) for p in allrows.path]
    exact = pd.Series(hashes).duplicated(keep=False).values
    pairs = []
    for s in range(0, len(Z), 2048):
        S = Z[s:s + 2048] @ Z.T
        for i, j in zip(*np.nonzero(S >= COS)):
            if s + i < j:
                pairs.append((s + i, j, float(S[i, j])))
    for i, j in zip(*np.nonzero(exact[:, None] & exact[None, :])):
        if i < j and hashes[i] == hashes[j]:
            pairs.append((i, j, 1.0))
    dup = pd.DataFrame(pairs, columns=["i", "j", "cos"]).drop_duplicates(["i", "j"])
    dup["key_i"], dup["key_j"] = allrows.key.values[dup.i], allrows.key.values[dup.j]
    dup["kind_i"], dup["kind_j"] = allrows.kind.values[dup.i], allrows.kind.values[dup.j]
    # ---------- GPT split: prompt groups and duplicate groups merged, 2 test + 3 pool per country ----------
    parent = {k: k for k in g.key}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]; k = parent[k]
        return k
    for _, gg in g.groupby("prompt"):
        for k in gg.key.iloc[1:]:
            parent[find(k)] = find(gg.key.iloc[0])
    gd = dup[(dup.kind_i == "gpt") & (dup.kind_j == "gpt")]
    for a, c in zip(gd.key_i, gd.key_j):
        parent[find(a)] = find(c)
    g["group"] = ["gpt_" + find(k) for k in g.key]
    cross_country = g.groupby("group").country.nunique().gt(1).sum()
    assert cross_country == 0, "a GPT group spans countries; cannot keep 2 test per country"
    test = []
    for c, gc in g.groupby("country"):
        groups = [x for _, x in gc.groupby("group")]
        best = None
        for _ in range(500):
            pick, n = [], 0
            for i in rng.permutation(len(groups)):
                if n + len(groups[i]) <= 2:
                    pick.append(i); n += len(groups[i])
            if n != 2:
                continue
            rows = pd.concat([groups[i] for i in pick])
            sc = int((rows["style"] == "dashcam").sum() == 1)
            if best is None or sc > best[0]:
                best = (sc, rows.key.tolist())
            if sc:
                break
        assert best is not None, f"no 2-image test draw for {c}"
        test += best[1]
    g["part"] = np.where(g.key.isin(test), "test", "pool")
    g["cluster_boot"] = g.group
    # ---------- Kandinsky 10 / 10 per country (prompts unique; duplicates merged) ----------
    k = b.kind == "heldout"
    kd = dup[(dup.kind_i == "heldout") & (dup.kind_j == "heldout")]
    kpar = {x: x for x in b.key[k]}
    for a_, c_ in zip(kd.key_i, kd.key_j):
        kpar[c_] = kpar[a_]
    kb = b[k].assign(kg=[kpar[x] for x in b.key[k]])
    for c, gc in kb.groupby("country"):
        grp = list(dict.fromkeys(gc.kg))
        rng.shuffle(grp)
        tr, n = set(), 0
        for x in grp:
            m = (gc.kg == x).sum()
            if n + m <= 10:
                tr.add(x); n += m
        b.loc[gc.index, "part"] = np.where(gc.kg.isin(tr), "train", "test")
    # ---------- reals / SDXL: drop the TRAIN-side member of cross-partition duplicates ----------
    part_of = dict(zip(b.key, b.part)) | dict(zip(g.key, g.part))
    drop, gpt_pool_cross, bkeys, gkeys = set(), [], set(b.key), set(g.key)
    for a_, c_ in zip(dup.key_i, dup.key_j):
        pa, pc_ = part_of[a_], part_of[c_]
        if pa == pc_:
            continue
        for x, px in [(a_, pa), (c_, pc_)]:
            other = pc_ if x == a_ else pa
            if x in bkeys and (px == "train" or (px == "val" and other == "test")):
                drop.add(x)  # train side of any cross-partition pair (any family), val side of val-test pairs
            if x in gkeys and px == "pool" and {pa, pc_} != {"pool"}:
                gpt_pool_cross.append((a_, c_))  # reported, not dropped (keeps the 150 pool)
    src = b.set_index("key").source_id
    drop_src = {src[x] for x in drop if isinstance(src[x], str)}
    grp_drop = b.key.isin(drop) | (b.kind.isin(["real", "hard"]) & b.source_id.isin(drop_src))
    b.loc[grp_drop & (b.purged == ""), "purged"] = "duplicate"  # a source photo and its hard fake leave together
    # ---------- resampling arm IDs ----------
    te = b[(b.part == "test") & (b.purged == "")]
    arm_real = te[te.kind == "real"].sample(300, random_state=0).key.tolist()
    arm_easy = te[te.kind == "easy"].sample(300, random_state=0).key.tolist()
    E16.mkdir(parents=True, exist_ok=True)
    for sub in ["arm", "reenc", "q50", "q50_native"]:
        (E16 / sub).mkdir(exist_ok=True)
    b["path_arm"], g["path_arm"], b["path_reenc"], g["path_reenc"] = "", "", "", ""
    for i in b.index[b.key.isin(arm_real + arm_easy)]:
        key = b.at[i, "key"]
        resample_arm(b.at[i, "path"], E16 / "arm" / f"{key}.jpg", b.at[i, "q"])
        reencode(b.at[i, "path"], E16 / "reenc" / f"{key}.jpg", b.at[i, "q"])
        b.at[i, "path_arm"], b.at[i, "path_reenc"] = str(E16 / "arm" / f"{key}.jpg"), str(E16 / "reenc" / f"{key}.jpg")
    g["path_q50"], g["path_q50_native"] = "", ""
    for i in g.index:
        key = g.at[i, "key"]
        q50(g.at[i, "path"], E16 / "q50" / f"{key}.jpg"); q50(g.at[i, "path_native"], E16 / "q50_native" / f"{key}.jpg")
        g.at[i, "path_q50"], g.at[i, "path_q50_native"] = str(E16 / "q50" / f"{key}.jpg"), str(E16 / "q50_native" / f"{key}.jpg")
        if g.at[i, "part"] == "test":
            resample_arm(g.at[i, "path"], E16 / "arm" / f"{key}.jpg", g.at[i, "q"])
            reencode(g.at[i, "path"], E16 / "reenc" / f"{key}.jpg", g.at[i, "q"])
            g.at[i, "path_arm"], g.at[i, "path_reenc"] = str(E16 / "arm" / f"{key}.jpg"), str(E16 / "reenc" / f"{key}.jpg")
    # ---------- assemble, assert, write ----------
    cols = ["key", "kind", "family", "country", "style", "prompt", "part", "purged", "cluster_boot", "path",
            "path_native", "path_arm", "path_reenc"]
    b["photographer"] = np.where(b.kind.isin(["real", "hard"]), b.cluster, "")
    man = pd.concat([b[cols + ["photographer"]], g[cols + ["path_q50", "path_q50_native"]].assign(photographer=""),
                     fl[cols[:-2]].assign(path_arm="", path_reenc="", photographer=""),
                     gs[cols[:-2]].assign(path_arm="", path_reenc="", photographer="")], ignore_index=True)
    assert man.key.is_unique
    live = man[man.purged == ""]
    ph = live[live.photographer != ""]
    for s1, s2 in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not set(ph[ph.part == s1].photographer) & set(ph[ph.part == s2].photographer), (s1, s2)
    gl = live[live.kind == "gpt"]
    assert gl.groupby("cluster_boot").part.nunique().max() == 1
    assert (gl[gl.part == "test"].groupby("country").size() == 2).all() and len(gl[gl.part == "pool"]) == 150
    pos = dict(zip(live.key, live.part))
    for a_, c_ in zip(dup.key_i, dup.key_j):
        if a_ in pos and c_ in pos:
            assert pos[a_] == pos[c_] or "train" not in (pos[a_], pos[c_]), (a_, c_)
    man.to_csv(out_manifest, index=False)
    dup.to_csv(P2 / "meta/e16_duplicates.csv", index=False)
    tab = {"counts": live.groupby(["kind", "part"]).size().rename("n").reset_index().to_dict("records"),
           "purge": man[man.purged != ""].groupby(["purged", "kind", "part"]).size().rename("n").reset_index().to_dict("records"),
           "duplicate_pairs": {"n": len(dup), "by_kind": dup.groupby(["kind_i", "kind_j"]).size().rename("n").reset_index().to_dict("records")},
           "gpt_test_style": gl[gl.part == "test"]["style"].value_counts().to_dict(),
           "gpt_test_country_style": pd.crosstab(gl[gl.part == "test"].country, gl[gl.part == "test"]["style"]).to_dict(),
           "gpt_groups": int(gl.cluster_boot.nunique()),
           "gpt_pool_cross_partition_duplicates": gpt_pool_cross,
           "flux_composition": fl.groupby(["country", "style"]).size().rename("n").reset_index().to_dict("records")}
    (ROOT / "results/analysis/e16_partition_tables.json").write_text(json.dumps(tab, indent=1, default=str))
    print(json.dumps({k_: tab[k_] for k_ in ["purge", "duplicate_pairs", "gpt_test_style", "gpt_groups"]}, default=str), flush=True)


if __name__ == "__main__":
    main()
