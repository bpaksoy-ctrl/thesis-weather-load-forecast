"""Paired inference for forecast comparisons.

* Daily paired MAE differences (24 hourly absolute errors per day and model).
* Moving-block bootstrap over consecutive retained days (Sprint 2: 7-day blocks, 2,000 draws, 95% percentile interval; 14 days as sensitivity).
* Diebold-Mariano test on the daily loss differential with Bartlett HAC variance and the Harvey-Leybourne-Newbold correction.
* Fold-level corrected paired t-test (Nadeau & Bengio; Lecture 2) with Holm adjustment across a comparison family.

Sign convention everywhere: difference = reference loss minus candidate loss, so positive values mean the candidate is better.
"""
from __future__ import annotations

import numpy as np
from scipy import stats as st


def block_bootstrap_mean(values: np.ndarray, block: int, rng: np.random.Generator) -> float:
    n = len(values)
    idx: list[int] = []
    while len(idx) < n:
        start = int(rng.integers(0, max(n - block + 1, 1)))
        idx.extend(range(start, min(start + block, n)))
    return float(values[np.asarray(idx[:n], dtype=int)].mean())


def moving_block_ci(groups: dict[str, np.ndarray], block: int = 7, reps: int = 2000, seed: int = 2026, level: float = 0.95):
    """Equal-weight mean over groups (validation folds) or a single group for the held-out year.

    Blocks are drawn inside each group so that block boundaries do not cross fold boundaries.
    Returns (point estimate, lower bound, upper bound).
    """
    rng = np.random.default_rng(seed)
    vals = [np.asarray(v, dtype=float) for v in groups.values()]
    point = float(np.mean([v.mean() for v in vals]))
    draws = np.empty(reps)
    for b in range(reps):
        draws[b] = np.mean([block_bootstrap_mean(v, block, rng) for v in vals])
    alpha = (1 - level) / 2
    return point, float(np.quantile(draws, alpha)), float(np.quantile(draws, 1 - alpha))


def dm_test(diff: np.ndarray, bandwidth: int | None = None) -> tuple[float, float]:
    """Two-sided Diebold-Mariano test with Bartlett HAC variance (Harvey et al., 1997 small-sample correction)."""
    d = np.asarray(diff, dtype=float)
    n = len(d)
    if n < 10 or np.allclose(d, d[0]):
        return float("nan"), float("nan")
    L = int(np.floor(n ** (1 / 3))) if bandwidth is None else bandwidth
    x = d - d.mean()
    gamma0 = float(np.dot(x, x) / n)
    long_run = gamma0
    for k in range(1, L + 1):
        gk = float(np.dot(x[k:], x[:-k]) / n)
        long_run += 2 * (1 - k / (L + 1)) * gk
    if long_run <= 0:
        return float("nan"), float("nan")
    dm = d.mean() / np.sqrt(long_run / n)
    h = 1  # day-ahead loss differential defined per forecast day
    correction = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = float(dm * correction)
    p = float(2 * st.t.sf(abs(stat), df=n - 1))
    return stat, p


def corrected_t_test(fold_diffs: np.ndarray, n_train: np.ndarray, n_test: np.ndarray) -> tuple[float, float]:
    """Nadeau-Bengio corrected paired t-test across the m chronological folds (Lecture 2 formula, with fold-size ratio averaged)."""
    d = np.asarray(fold_diffs, dtype=float)
    m = len(d)
    if m < 2 or np.allclose(d, d[0]):
        return float("nan"), float("nan")
    ratio = float(np.mean(np.asarray(n_test, dtype=float) / np.asarray(n_train, dtype=float)))
    var_corr = np.var(d, ddof=1) * (1 / m + ratio)
    if var_corr <= 0:
        return float("nan"), float("nan")
    t = float(d.mean() / np.sqrt(var_corr))
    return t, float(2 * st.t.sf(abs(t), df=m - 1))


def holm_adjust(pvals) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    valid = ~np.isnan(p)
    out = np.full(len(p), np.nan)
    order = np.argsort(p[valid])
    ranked = p[valid][order]
    m = len(ranked)
    adj = np.minimum(1.0, np.maximum.accumulate(ranked * (m - np.arange(m))))
    tmp = np.empty(m)
    tmp[order] = adj
    out[valid] = tmp
    return out


def paired_summary(groups: dict[str, np.ndarray], fold_means: dict[str, float] | None = None, fold_sizes=None, reps: int = 2000):
    """All statistics for one contrast. `groups`: daily differences per fold (or {"test": array})."""
    pooled = np.concatenate(list(groups.values()))
    p7, lo7, hi7 = moving_block_ci(groups, block=7, reps=reps)
    p14, lo14, hi14 = moving_block_ci(groups, block=14, reps=reps)
    dm_stat, dm_p = dm_test(pooled)
    sd = float(np.std(pooled, ddof=1))
    row = dict(mean_diff_mw=p7, ci95_low_mw=lo7, ci95_high_mw=hi7, ci95_low_14d_mw=lo14, ci95_high_14d_mw=hi14,
               median_daily_diff_mw=float(np.median(pooled)), win_rate_candidate_pct=float(100 * np.mean(pooled > 0)),
               cohens_dz=float(pooled.mean() / sd) if sd > 0 else float("nan"), dm_stat=dm_stat, dm_p=dm_p, n_days=int(len(pooled)))
    if fold_means is not None:
        t, p = corrected_t_test(np.array(list(fold_means.values())), np.array([fs[0] for fs in fold_sizes]), np.array([fs[1] for fs in fold_sizes]))
        row.update(fold_corrected_t=t, fold_corrected_t_p=p)
    return row
