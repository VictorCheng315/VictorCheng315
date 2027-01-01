"""E16 step 3: content strata and R2 summary from x16b outputs (no refitting).

Per scene / view stratum (CLIP zero-shot labels, data/p2/meta/e16_strata.csv): GPT-Image test TPR and OSV test-real
FPR at each model's calibrated 1% threshold for the primary pair (k = 0 and k = 150, CLIP + LR, downscaled, balanced),
and a stratum-reweighted GPT TPR (GPT strata reweighted to the test reals' stratum distribution, strata with >= 5 GPT
images only). Output: results/analysis/e16_strata_summary.json
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from x01_unseen_photographer import ROOT

P2 = ROOT / "data/p2"


def main():
    sc = pd.read_csv(P2 / "meta/e16_scores_clip.csv", dtype={"key": str})
    st = pd.read_csv(P2 / "meta/e16_strata.csv", dtype={"key": str})
    thr = {"k0": sc.thr_k0.iloc[0], "k150": sc.thr_k150.iloc[0]}
    out = {}
    for dim in ["scene", "view"]:
        g = sc[sc.set == "gpt"].merge(st[st.set == "gpt"][["key", dim]], on="key")
        r = sc[sc.set == "osv_test_real"].merge(st[st.set == "osv_test_real"][["key", dim]], on="key")
        tab = {}
        for s in sorted(set(g[dim]) | set(r[dim])):
            gs, rs = g[g[dim] == s], r[r[dim] == s]
            tab[s] = {"n_gpt": len(gs), "n_real": len(rs),
                      **{f"tpr_{m}": float((gs[m] >= thr[m]).mean()) if len(gs) else None for m in thr},
                      **{f"fpr_{m}": float((rs[m] >= thr[m]).mean()) if len(rs) else None for m in thr}}
        ok = [s for s, v in tab.items() if v["n_gpt"] >= 5 and v["n_real"] > 0]
        w = {s: tab[s]["n_real"] / sum(tab[x]["n_real"] for x in ok) for s in ok}
        out[dim] = {"strata": tab, "reweighted_tpr": {m: float(sum(w[s] * tab[s][f"tpr_{m}"] for s in ok)) for m in thr},
                    "raw_tpr": {m: float((g[m] >= thr[m]).mean()) for m in thr},
                    "strata_used": ok, "share_of_reals_covered": float(sum(tab[s]["n_real"] for s in ok) / len(r))}
    (ROOT / "results/analysis/e16_strata_summary.json").write_text(json.dumps(out, indent=1))
    for dim in out:
        print(dim, out[dim]["raw_tpr"], "reweighted", out[dim]["reweighted_tpr"], "covered", round(out[dim]["share_of_reals_covered"], 3))
        for s, v in out[dim]["strata"].items():
            print("  ", s, v)


if __name__ == "__main__":
    main()
