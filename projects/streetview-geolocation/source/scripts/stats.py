"""Shared statistics for the analysis scripts: cluster bootstrap and Holm correction."""
import numpy as np
import pandas as pd

N_BOOT = 2000


def cluster_bootstrap(df: pd.DataFrame, cluster: str, stat, n=N_BOOT, seed=0):
    """Resample clusters with replacement; `stat(frame) -> float`. Returns (point, lo, hi)."""
    rng = np.random.default_rng(seed)
    groups = {k: g for k, g in df.groupby(cluster, sort=False)}
    keys = np.array(list(groups))
    vals = []
    for _ in range(n):
        pick = rng.choice(keys, size=len(keys), replace=True)
        vals.append(stat(pd.concat([groups[k] for k in pick], ignore_index=True)))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(stat(df)), float(lo), float(hi)


def cluster_bootstrap_mean(values, clusters, n=N_BOOT, seed=0):
    """Fast cluster bootstrap for a mean of per-row values. Returns (point, lo, hi, p_two_sided_vs_0)."""
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"v": values, "c": clusters}).groupby("c").v.agg(["sum", "size"])
    s, m = d["sum"].values, d["size"].values
    idx = rng.integers(0, len(s), size=(n, len(s)))
    boots = s[idx].sum(1) / m[idx].sum(1)
    point = s.sum() / m.sum()
    p = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(point), float(lo), float(hi), float(p)


def holm(pvals: dict) -> dict:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def cluster_bootstrap_std_acc(ok, country, cluster, n=N_BOOT, seed=0):
    """Country-standardised accuracy (mean of per-country accuracies) with a cluster bootstrap. Returns (point, lo, hi)."""
    d = pd.DataFrame({"ok": ok.astype(float), "k": country, "c": cluster})
    s = d.pivot_table(index="c", columns="k", values="ok", aggfunc="sum", fill_value=0).values
    m = d.pivot_table(index="c", columns="k", values="ok", aggfunc="size", fill_value=0).values
    point = np.nanmean(s.sum(0) / m.sum(0))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n // 100):
        idx = rng.integers(0, len(s), size=(100, len(s)))
        ss, mm = s[idx].sum(1), m[idx].sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            vals.extend(np.nanmean(ss / mm, axis=1))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(point), float(lo), float(hi)
