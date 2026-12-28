"""
BR-005.2 Stage 3: Statistical Validation, Null Testing, Multiple-Testing & Stress Utilities
========================================================================================
Pure, deterministic statistical inference, null calibration, multiple-testing
correction (WRC, Hansen SPA, Bailey-LdP DSR, Benjamini-Hochberg FDR), and
accounting-identical stress simulation helpers for Stage 3.

Never modifies Stage 1/2 artifacts or alters BR-005 model hyperparameters.
Governance: Strictly RESEARCH_ONLY.
"""

from __future__ import annotations

import math
from datetime import date
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata, spearmanr, t as student_t, wilcoxon

from app.research.br005_2.portfolio_sim_v2 import (
    FEE_ONEWAY_DEFAULT,
    PriceBook,
    _solve_post_fee_equity,
    compute_daily_metrics,
)

EULER_MASCHERONI = 0.5772156649015329


# ---------------------------------------------------------------------------
# 1. Cross-Sectional Daily IC & Quintile Spread Extraction
# ---------------------------------------------------------------------------

def extract_daily_signal_metrics(
    pred_df: pd.DataFrame,
    score_col: str,
    target_col: str,
    min_cross_section: int = 15,
) -> pd.DataFrame:
    """
    Extract aligned date-indexed daily cross-sectional Spearman Rank IC,
    Q5/Q1 returns, Q5-Q1 spread, and EW universe return for `score_col` -> `target_col`.
    """
    rows: List[Dict[str, Any]] = []
    for dt, grp in pred_df.groupby("date", sort=True):
        sub = grp.dropna(subset=[score_col, target_col])
        n = len(sub)
        if n < min_cross_section:
            continue
        sc = sub[score_col].to_numpy(dtype=float)
        tg = sub[target_col].to_numpy(dtype=float)
        if np.std(sc) < 1e-12 or np.std(tg) < 1e-12:
            continue

        ic, _ = spearmanr(sc, tg)
        if not np.isfinite(ic):
            continue

        order = np.argsort(sc, kind="mergesort")
        tg_sorted = tg[order]
        # Exact quantile size mirroring `pd.qcut(rank(method='first'), 5)` (equal 20% bins)
        edges = np.linspace(0, n, 6).round().astype(int)
        q1_mean = float(np.mean(tg_sorted[edges[0]:edges[1]]))
        q2_mean = float(np.mean(tg_sorted[edges[1]:edges[2]]))
        q3_mean = float(np.mean(tg_sorted[edges[2]:edges[3]]))
        q4_mean = float(np.mean(tg_sorted[edges[3]:edges[4]]))
        q5_mean = float(np.mean(tg_sorted[edges[4]:edges[5]]))

        rows.append({
            "date": pd.Timestamp(dt).floor("D"),
            "n_assets": int(n),
            "rank_ic": float(ic),
            "q1_ret": q1_mean,
            "q2_ret": q2_mean,
            "q3_ret": q3_mean,
            "q4_ret": q4_mean,
            "q5_ret": q5_mean,
            "q5_q1_spread": float(q5_mean - q1_mean),
            "ew_ret": float(np.mean(tg)),
        })

    if not rows:
        return pd.DataFrame(columns=[
            "date", "n_assets", "rank_ic", "q1_ret", "q2_ret",
            "q3_ret", "q4_ret", "q5_ret", "q5_q1_spread", "ew_ret",
        ])
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. Discontinuity-Safe HAC (Bartlett, Parzen, Hansen-Hodrick) & IID Checks
# ---------------------------------------------------------------------------

def _kernel_weight(lag: int, max_lag: int, kernel: str) -> float:
    if lag <= 0:
        return 1.0
    if lag > max_lag:
        return 0.0
    if kernel == "bartlett":
        return 1.0 - (lag / (max_lag + 1.0))
    if kernel == "hansen_hodrick":
        return 1.0
    if kernel == "parzen":
        x = lag / (max_lag + 1.0)
        if x <= 0.5:
            return 1.0 - 6.0 * (x ** 2) + 6.0 * (x ** 3)
        return 2.0 * ((1.0 - x) ** 3)
    raise ValueError(f"Unsupported HAC kernel: {kernel}")


def compute_segment_hac_stats(
    series: Sequence[float] | np.ndarray,
    lag: int,
    segment_ids: Optional[Sequence[Any]] = None,
    kernel: str = "bartlett",
) -> Dict[str, Any]:
    """
    Computes sample mean, discontinuity-safe HAC variance/SE/t-stat/p-value.
    Autocovariances at lag `l` are summed ONLY across pairs (t - l, t) belonging
    to the exact same contiguous `segment_id` and normalized by T.
    """
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)] if segment_ids is None else x
    T = len(x)
    if T < 3:
        return {
            "n": int(T),
            "lag": int(lag),
            "kernel": kernel,
            "mean": float(np.mean(x)) if T else 0.0,
            "std": 0.0,
            "se_iid": 0.0,
            "t_iid": 0.0,
            "p_iid": 1.0,
            "se_hac": 0.0,
            "t_hac": 0.0,
            "p_hac_norm": 1.0,
            "p_hac_t": 1.0,
            "se_ratio_vs_iid": 1.0,
            "raw_lrv_negative": False,
        }

    mean_val = float(np.mean(x))
    dev = x - mean_val
    std_val = float(np.std(x, ddof=1))
    se_iid = std_val / math.sqrt(T)
    t_iid = mean_val / se_iid if se_iid > 1e-12 else 0.0
    p_iid = float(2.0 * student_t.sf(abs(t_iid), df=max(T - 1, 1))) if se_iid > 1e-12 else 1.0

    if segment_ids is None:
        seg_arr = np.zeros(T, dtype=int)
    else:
        seg_arr = np.asarray(segment_ids)
        if len(seg_arr) != T:
            raise ValueError("segment_ids length must match series length")

    gamma_0 = float(np.sum(dev ** 2) / T)
    weighted_sum = 0.0
    eff_lag = min(max(int(lag), 0), T - 2)
    for l in range(1, eff_lag + 1):
        w = _kernel_weight(l, eff_lag, kernel)
        same_seg = seg_arr[l:] == seg_arr[:-l]
        if not np.any(same_seg):
            continue
        gamma_l = float(np.sum((dev[l:] * dev[:-l])[same_seg]) / T)
        weighted_sum += 2.0 * w * gamma_l

    raw_lrv = gamma_0 + weighted_sum
    raw_negative = raw_lrv <= 0.0
    # Never allow negative Hansen-Hodrick / HAC variance to hide calibration issues:
    # flag raw_negative explicitly and fall back to var_iid if non-positive.
    var_hac = (raw_lrv / T) if not raw_negative else (std_val ** 2 / T)
    se_hac = math.sqrt(max(var_hac, 1e-16))
    t_hac = mean_val / se_hac if se_hac > 1e-12 else 0.0
    p_hac_norm = float(2.0 * norm.sf(abs(t_hac))) if se_hac > 1e-12 else 1.0
    p_hac_t = float(2.0 * student_t.sf(abs(t_hac), df=max(T - 1, 1))) if se_hac > 1e-12 else 1.0

    return {
        "n": int(T),
        "lag": int(eff_lag),
        "kernel": kernel,
        "mean": mean_val,
        "std": std_val,
        "se_iid": se_iid,
        "t_iid": t_iid,
        "p_iid": p_iid,
        "se_hac": se_hac,
        "t_hac": t_hac,
        "p_hac_norm": p_hac_norm,
        "p_hac_t": p_hac_t,
        "se_ratio_vs_iid": float(se_hac / se_iid) if se_iid > 1e-12 else 1.0,
        "raw_lrv_negative": bool(raw_negative),
    }


def compute_hac_sensitivity_grid(
    series: Sequence[float] | np.ndarray,
    lags: Sequence[int] = (13, 15, 21, 28),
    segment_ids: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Run Bartlett (Newey-West), Parzen, and Hansen-Hodrick across lag specifications."""
    out: Dict[str, Any] = {}
    for kern in ("bartlett", "parzen", "hansen_hodrick"):
        out[kern] = {
            f"L{lag}": compute_segment_hac_stats(series, lag=lag, segment_ids=segment_ids, kernel=kern)
            for lag in lags
        }
    return out


# ---------------------------------------------------------------------------
# 3. Non-Overlapping Horizon Stride Inference (All H Phase Offsets)
# ---------------------------------------------------------------------------

def compute_nonoverlapping_stride_inference(
    series: Sequence[float] | np.ndarray,
    horizon_days: int = 14,
) -> Dict[str, Any]:
    """
    Evaluates all H independent non-overlapping phase schedules (`series[p::H]`)
    without overlap dependence or discarding unselected phases.
    """
    x = np.asarray(series, dtype=float)
    phase_rows: List[Dict[str, Any]] = []

    for phase in range(horizon_days):
        sub = x[phase::horizon_days]
        sub = sub[np.isfinite(sub)]
        n_p = len(sub)
        if n_p < 3:
            continue
        mn = float(np.mean(sub))
        sd = float(np.std(sub, ddof=1))
        se = sd / math.sqrt(n_p)
        t_stat = mn / se if se > 1e-12 else 0.0
        p_t = float(2.0 * student_t.sf(abs(t_stat), df=n_p - 1)) if se > 1e-12 else 1.0
        try:
            _, p_wilcox = wilcoxon(sub)
            p_wilcox = float(p_wilcox)
        except Exception:
            p_wilcox = 1.0

        phase_rows.append({
            "phase": int(phase),
            "n_obs": int(n_p),
            "mean": mn,
            "std": sd,
            "se": se,
            "t_stat": t_stat,
            "p_value_t": p_t,
            "p_value_wilcoxon": p_wilcox,
        })

    if not phase_rows:
        return {"horizon_days": int(horizon_days), "phases": [], "aggregate": {}}

    means = np.array([r["mean"] for r in phase_rows], dtype=float)
    t_stats = np.array([r["t_stat"] for r in phase_rows], dtype=float)
    p_vals = np.array([r["p_value_t"] for r in phase_rows], dtype=float)

    return {
        "horizon_days": int(horizon_days),
        "n_phases": len(phase_rows),
        "phases": phase_rows,
        "aggregate": {
            "mean_across_phases": float(np.mean(means)),
            "median_across_phases": float(np.median(means)),
            "min_phase_mean": float(np.min(means)),
            "max_phase_mean": float(np.max(means)),
            "mean_t_stat": float(np.mean(t_stats)),
            "median_t_stat": float(np.median(t_stats)),
            "min_t_stat": float(np.min(t_stats)),
            "max_t_stat": float(np.max(t_stats)),
            "median_p_value_t": float(np.median(p_vals)),
            "phase0_p_value_t": float(phase_rows[0]["p_value_t"]),
            "phases_positive_mean_count": int(np.sum(means > 0.0)),
            "phases_p_lt_005_count": int(np.sum((p_vals < 0.05) & (means > 0.0))),
            "frac_phases_p_lt_005": float(np.mean((p_vals < 0.05) & (means > 0.0))),
        },
    }


# ---------------------------------------------------------------------------
# 4. Discontinuity-Safe Block Bootstraps (Moving & Stationary Politis-Romano)
# ---------------------------------------------------------------------------

def _contiguous_segment_slices(segment_ids: Optional[Sequence[Any]], n: int) -> List[Tuple[int, int]]:
    if segment_ids is None:
        return [(0, n)]
    arr = np.asarray(segment_ids)
    slices: List[Tuple[int, int]] = []
    start = 0
    for i in range(1, n):
        if arr[i] != arr[i - 1]:
            slices.append((start, i))
            start = i
    if n > 0:
        slices.append((start, n))
    return slices


def block_bootstrap_mean(
    series: Sequence[float] | np.ndarray,
    block_len: int = 14,
    n_boot: int = 2000,
    method: str = "moving",
    segment_ids: Optional[Sequence[Any]] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Time-block bootstrap preserving contiguous segments without wraparound contamination
    across walk-forward gaps. Supports `moving` (MBB) and `stationary` (geometric block).
    """
    x = np.asarray(series, dtype=float)
    n = len(x)
    obs_mean = float(np.mean(x)) if n else 0.0
    if n < max(4, block_len):
        return {
            "n": int(n),
            "block_len": int(block_len),
            "method": method,
            "n_boot": int(n_boot),
            "mean": obs_mean,
            "boot_se": 0.0,
            "ci95_low": obs_mean,
            "ci95_high": obs_mean,
            "p_val_two_sided": 1.0,
        }

    slices = _contiguous_segment_slices(segment_ids, n)
    rng = np.random.default_rng(seed)

    # Precompute valid contiguous MBB starts per segment (never crossing segment gap)
    valid_starts_per_seg: List[Tuple[int, int]] = []
    seg_weights: List[int] = []
    for s0, s1 in slices:
        seg_len = s1 - s0
        max_start = max(s0 + 1, s1 - block_len + 1)
        valid_starts_per_seg.append((s0, max_start))
        seg_weights.append(seg_len)

    seg_probs = np.array(seg_weights, dtype=float)
    seg_probs /= np.sum(seg_probs)

    boot_means = np.empty(n_boot, dtype=float)
    p_geom = 1.0 / max(1, block_len)

    if method == "moving" and len(slices) == 1:
        # Vectorized fast path for continuous single segment (e.g. Policy 3)
        max_st = max(1, n - block_len + 1)
        n_blocks = int(math.ceil(n / block_len))
        starts = rng.integers(0, max_st, size=(n_boot, n_blocks))
        offsets = np.arange(block_len)[None, None, :]
        idx = (starts[:, :, None] + offsets).reshape(n_boot, -1)[:, :n]
        boot_means = np.mean(x[idx], axis=1)
    elif method == "moving" and len(slices) > 1:
        # Vectorized fast path for disconnected multi-segment MBB: sample only full within-segment blocks
        valid_blocks = np.concatenate([
            np.arange(s0, max(s0 + 1, s1 - block_len + 1))
            for s0, s1 in slices
            if s1 - s0 >= block_len
        ])
        if len(valid_blocks) == 0:
            valid_blocks = np.array([s0 for s0, _ in slices], dtype=int)
        n_blocks = int(math.ceil(n / block_len))
        chosen_starts = rng.choice(valid_blocks, size=(n_boot, n_blocks), replace=True)
        offsets = np.arange(block_len)[None, None, :]
        idx = np.clip((chosen_starts[:, :, None] + offsets).reshape(n_boot, -1)[:, :n], 0, n - 1)
        boot_means = np.mean(x[idx], axis=1)
    elif method == "stationary" and len(slices) == 1:
        # Vectorized Politis-Romano stationary bootstrap: 880 vectorized array steps (~15 ms total)
        jumps = rng.random((n_boot, n)) < p_geom
        r_starts = rng.integers(0, n, size=(n_boot, n))
        idx = np.empty((n_boot, n), dtype=int)
        idx[:, 0] = r_starts[:, 0]
        for t in range(1, n):
            idx[:, t] = np.where(jumps[:, t], r_starts[:, t], (idx[:, t - 1] + 1) % n)
        boot_means = np.mean(x[idx], axis=1)
    else:
        for b_idx in range(n_boot):
            collected: List[np.ndarray] = []
            tot = 0
            while tot < n:
                seg_i = int(rng.choice(len(slices), p=seg_probs))
                s0, s1 = slices[seg_i]
                if method == "moving":
                    _, m_end = valid_starts_per_seg[seg_i]
                    st = int(rng.integers(s0, m_end))
                    en = min(st + block_len, s1)
                elif method == "stationary":
                    st = int(rng.integers(s0, s1))
                    L = int(rng.geometric(p_geom))
                    en = min(st + L, s1)
                else:
                    raise ValueError(f"Unknown block bootstrap method: {method}")
                collected.append(x[st:en])
                tot += (en - st)
            cat = np.concatenate(collected)[:n]
            boot_means[b_idx] = float(np.mean(cat))

    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    # Bootstrap empirical p-value under H0: mean = 0 (centered distribution)
    centered = boot_means - np.mean(boot_means)
    p_two = float(np.mean(np.abs(centered) >= abs(obs_mean)))
    return {
        "n": int(n),
        "block_len": int(block_len),
        "method": method,
        "n_boot": int(n_boot),
        "mean": obs_mean,
        "boot_se": float(np.std(boot_means, ddof=1)),
        "ci95_low": float(ci_lo),
        "ci95_high": float(ci_hi),
        "excludes_zero": bool(ci_lo > 0.0 or ci_hi < 0.0),
        "p_val_two_sided": p_two,
    }


def compute_bootstrap_sensitivity_grid(
    series: Sequence[float] | np.ndarray,
    block_lengths: Sequence[int] = (7, 14, 21, 28),
    n_boot: int = 2000,
    segment_ids: Optional[Sequence[Any]] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for meth in ("moving", "stationary"):
        out[meth] = {
            f"B{b}": block_bootstrap_mean(
                series, block_len=b, n_boot=n_boot, method=meth, segment_ids=segment_ids, seed=seed + b
            )
            for b in block_lengths
        }
    return out


# ---------------------------------------------------------------------------
# 5. Fast Exact Multi-Seed Random & Permutation Null Calibration Engine
# ---------------------------------------------------------------------------

def run_fast_null_ic_monte_carlo(
    pred_df: pd.DataFrame,
    target_col: str,
    model_score_col: str = "score_Model3_LambdaRank",
    n_random_seeds: int = 200,
    n_permutations: int = 200,
    horizon_days: int = 14,
    segment_ids_by_day: Optional[np.ndarray] = None,
    seed: int = 1000,
    min_cross_section: int = 15,
) -> Dict[str, Any]:
    """
    Runs:
      1. `n_random_seeds` independent i.i.d. uniform random baseline panels (`B0_Random`)
         matching the exact daily PIT cross-sectional universe.
      2. `n_permutations` within-date score permutations of `model_score_col` preserving
         cross-sectional asset correlation and marginal score distribution.
      3. `n_permutations` 14-day block cross-section permutations preserving serial return overlap.
    Checks rejection rate at alpha=0.05 for t_iid, t_hac(H+1), t_hac(2H), and moving block boot.
    """
    day_target_ranks: List[np.ndarray] = []
    day_target_vals: List[np.ndarray] = []
    day_model_scores: List[np.ndarray] = []
    day_dates: List[pd.Timestamp] = []

    for dt, grp in pred_df.groupby("date", sort=True):
        sub = grp.dropna(subset=[target_col, model_score_col])
        if len(sub) < min_cross_section:
            continue
        tg = sub[target_col].to_numpy(dtype=float)
        ms = sub[model_score_col].to_numpy(dtype=float)
        if np.std(tg) < 1e-12 or np.std(ms) < 1e-12:
            continue
        tr = rankdata(tg, method="average")
        tr_z = (tr - np.mean(tr)) / np.std(tr)
        day_target_ranks.append(tr_z)
        day_target_vals.append(tg)
        day_model_scores.append(ms)
        day_dates.append(pd.Timestamp(dt).floor("D"))

    T = len(day_target_vals)
    # Observed model IC & Q5-Q1 spread series
    obs_ics = np.empty(T, dtype=float)
    obs_spreads = np.empty(T, dtype=float)
    for d in range(T):
        ic, _ = spearmanr(day_model_scores[d], day_target_vals[d])
        obs_ics[d] = float(ic)
        n_d = len(day_target_vals[d])
        k_q = max(1, int(round(n_d * 0.2)))
        ord_m = np.argsort(day_model_scores[d], kind="mergesort")
        obs_spreads[d] = float(
            np.mean(day_target_vals[d][ord_m[-k_q:]]) - np.mean(day_target_vals[d][ord_m[:k_q]])
        )

    obs_mean_ic = float(np.mean(obs_ics))
    obs_mean_spread = float(np.mean(obs_spreads))

    rng = np.random.default_rng(seed)

    # 1. Multi-seed Uniform B0 Random Monte Carlo (vectorized per day across n_random_seeds)
    b0_ic_matrix = np.empty((T, n_random_seeds), dtype=float)
    b0_sp_matrix = np.empty((T, n_random_seeds), dtype=float)
    for d in range(T):
        tg = day_target_vals[d]
        trz = day_target_ranks[d]
        n_d = len(tg)
        u = rng.uniform(0.0, 1.0, size=(n_d, n_random_seeds))
        ranks_u = np.argsort(np.argsort(u, axis=0), axis=0).astype(float) + 1.0
        ranks_u_z = (ranks_u - np.mean(ranks_u, axis=0, keepdims=True)) / np.std(ranks_u, axis=0, keepdims=True)
        b0_ic_matrix[d] = (trz[:, None] * ranks_u_z).mean(axis=0)

        edges = np.linspace(0, n_d, 6).round().astype(int)
        order_u = np.argsort(u, axis=0)
        q5_vals = tg[order_u[edges[4]:edges[5], :]].mean(axis=0)
        q1_vals = tg[order_u[edges[0]:edges[1], :]].mean(axis=0)
        b0_sp_matrix[d] = q5_vals - q1_vals

    # 2. Within-date Model3 score permutation & 3. Coherent date-block permutation
    block_sz = max(7, horizon_days)
    perm_summary = None
    block_perm_summary = None
    if n_permutations > 0:
        perm_ic_matrix = np.empty((T, n_permutations), dtype=float)
        perm_sp_matrix = np.empty((T, n_permutations), dtype=float)
        day_score_ranks = [
            (r - np.mean(r)) / max(np.std(r), 1e-12)
            for r in [rankdata(ms, method="average") for ms in day_model_scores]
        ]
        for d in range(T):
            tg = day_target_vals[d]
            trz = day_target_ranks[d]
            ms = day_model_scores[d]
            rk_z = day_score_ranks[d]
            n_d = len(tg)
            edges = np.linspace(0, n_d, 6).round().astype(int)
            u = rng.uniform(0.0, 1.0, size=(n_d, n_permutations))
            perm_idx = np.argsort(u, axis=0)
            ranks_p_z = rk_z[perm_idx]
            perm_ic_matrix[d] = (trz[:, None] * ranks_p_z).mean(axis=0)

            ms_perm = ms[perm_idx]
            order_p = np.argsort(ms_perm, axis=0)
            perm_sp_matrix[d] = (
                tg[order_p[edges[4]:edges[5], :]].mean(axis=0)
                - tg[order_p[edges[0]:edges[1], :]].mean(axis=0)
            )

        n_blocks = int(math.ceil(T / block_sz))
        date_blocks = [np.arange(b * block_sz, min((b + 1) * block_sz, T)) for b in range(n_blocks)]
        block_perm_ic_matrix = np.empty((T, n_permutations), dtype=float)
        block_perm_sp_matrix = np.empty((T, n_permutations), dtype=float)
        for j in range(n_permutations):
            blk_order = rng.permutation(n_blocks)
            idx_perm = np.concatenate([date_blocks[b] for b in blk_order])[:T]
            for d in range(T):
                src_d = int(idx_perm[d])
                tg = day_target_vals[d]
                trz = day_target_ranks[d]
                n_d = len(tg)
                ms_src = day_model_scores[src_d]
                if len(ms_src) == n_d:
                    rk_z = day_score_ranks[src_d]
                    ms_use = ms_src
                else:
                    ms_use = ms_src[:n_d] if len(ms_src) > n_d else np.resize(ms_src, n_d)
                    rk_s = np.argsort(np.argsort(ms_use)).astype(float) + 1.0
                    rk_z = (rk_s - np.mean(rk_s)) / max(np.std(rk_s), 1e-12)
                block_perm_ic_matrix[d, j] = float(np.mean(rk_z * trz))
                k_q = max(1, int(round(n_d * 0.2)))
                ord_bp = np.argsort(ms_use, kind="mergesort")
                block_perm_sp_matrix[d, j] = float(np.mean(tg[ord_bp[-k_q:]]) - np.mean(tg[ord_bp[:k_q]]))

    def _summarize_null_matrix(mat_ic: np.ndarray, mat_sp: np.ndarray, label: str) -> Dict[str, Any]:
        n_sim = mat_ic.shape[1]
        means_ic = mat_ic.mean(axis=0)
        means_sp = mat_sp.mean(axis=0)

        reject_iid = 0
        reject_hac_hp1 = 0
        reject_hac_2h = 0
        reject_boot = 0
        hac_ratios_hp1 = []
        hac_ratios_2h = []
        t_hac_hp1_vals = []

        for j in range(n_sim):
            col = mat_ic[:, j]
            st1 = compute_segment_hac_stats(col, lag=horizon_days + 1, segment_ids=segment_ids_by_day, kernel="bartlett")
            st2 = compute_segment_hac_stats(col, lag=2 * horizon_days, segment_ids=segment_ids_by_day, kernel="bartlett")
            if abs(st1["t_iid"]) >= 1.96:
                reject_iid += 1
            if abs(st1["t_hac"]) >= 1.96:
                reject_hac_hp1 += 1
            if abs(st2["t_hac"]) >= 1.96:
                reject_hac_2h += 1
            hac_ratios_hp1.append(st1["se_ratio_vs_iid"])
            hac_ratios_2h.append(st2["se_ratio_vs_iid"])
            t_hac_hp1_vals.append(st1["t_hac"])
            # Check MBB CI calibration on first 100 sims (fast exact) or all 200
            bt = block_bootstrap_mean(
                col, block_len=horizon_days, n_boot=400, method="moving",
                segment_ids=segment_ids_by_day, seed=seed + j,
            )
            if bt["excludes_zero"]:
                reject_boot += 1

        emp_p_two = float((1.0 + np.sum(np.abs(means_ic) >= abs(obs_mean_ic))) / (n_sim + 1.0))
        emp_p_one = float((1.0 + np.sum(means_ic >= obs_mean_ic)) / (n_sim + 1.0))
        emp_p_sp_one = float((1.0 + np.sum(means_sp >= obs_mean_spread)) / (n_sim + 1.0))

        return {
            "label": label,
            "n_trials": int(n_sim),
            "n_days": int(T),
            "null_ic_mean": float(np.mean(means_ic)),
            "null_ic_std": float(np.std(means_ic, ddof=1)),
            "null_ic_q025": float(np.percentile(means_ic, 2.5)),
            "null_ic_q975": float(np.percentile(means_ic, 97.5)),
            "null_ic_min": float(np.min(means_ic)),
            "null_ic_max": float(np.max(means_ic)),
            "null_spread_mean": float(np.mean(means_sp)),
            "null_spread_q975": float(np.percentile(means_sp, 97.5)),
            "false_sig_rate_t_iid_005": float(reject_iid / n_sim),
            "false_sig_rate_hac_hp1_005": float(reject_hac_hp1 / n_sim),
            "false_sig_rate_hac_2h_005": float(reject_hac_2h / n_sim),
            "false_sig_rate_mbb_005": float(reject_boot / n_sim),
            "mean_se_ratio_hac_hp1_vs_iid": float(np.mean(hac_ratios_hp1)),
            "min_se_ratio_hac_hp1_vs_iid": float(np.min(hac_ratios_hp1)),
            "mean_se_ratio_hac_2h_vs_iid": float(np.mean(hac_ratios_2h)),
            "max_abs_t_hac_hp1": float(np.max(np.abs(t_hac_hp1_vals))),
            "observed_model_mean_ic": obs_mean_ic,
            "observed_model_mean_spread": obs_mean_spread,
            "empirical_p_ic_two_sided": emp_p_two,
            "empirical_p_ic_one_sided": emp_p_one,
            "empirical_p_spread_one_sided": emp_p_sp_one,
        }

    perm_summary = _summarize_null_matrix(perm_ic_matrix, perm_sp_matrix, f"WithinDatePerm_{n_permutations}") if n_permutations > 0 else None
    block_perm_summary = (
        _summarize_null_matrix(block_perm_ic_matrix, block_perm_sp_matrix, f"DateBlockPerm_{block_sz}d_{n_permutations}")
        if n_permutations > 0
        else None
    )

    return {
        "n_days": int(T),
        "horizon_days": int(horizon_days),
        "b0_random_mc": _summarize_null_matrix(b0_ic_matrix, b0_sp_matrix, f"B0_Random_{n_random_seeds}seeds"),
        "within_date_perm": perm_summary,
        "date_block_perm": block_perm_summary,
    }


# ---------------------------------------------------------------------------
# 6. Multiple Testing: WRC (2000), Hansen SPA (2005), DSR (2014), BH-FDR
# ---------------------------------------------------------------------------

def _stationary_bootstrap_indices(n: int, block_len: float, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Politis-Romano stationary bootstrap index matrix `(n_boot, n)` preserving cross-strategy alignment."""
    p = 1.0 / max(1.0, float(block_len))
    jumps = rng.random((n_boot, n)) < p
    r_starts = rng.integers(0, n, size=(n_boot, n))
    idx_mat = np.empty((n_boot, n), dtype=int)
    idx_mat[:, 0] = r_starts[:, 0]
    for t in range(1, n):
        idx_mat[:, t] = np.where(jumps[:, t], r_starts[:, t], (idx_mat[:, t - 1] + 1) % n)
    return idx_mat


def compute_wrc_and_spa(
    diff_matrix: np.ndarray,
    strategy_names: Sequence[str],
    block_len: float = 14.0,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Computes White's Reality Check (2000) and Hansen's Superior Predictive Ability (2005)
    for loss-differential / excess-performance matrix `D` of shape `(T, K)` where positive
    `D[t, k]` indicates strategy `k` outperformed the benchmark on day `t`.
    """
    D = np.asarray(diff_matrix, dtype=float)
    T, K = D.shape
    if T < 10 or K == 0:
        return {"error": "insufficient_data"}

    d_bar = np.mean(D, axis=0)
    # Estimate long-run standard error omega_k using Bartlett HAC lag = ceil(block_len)
    lag_hac = max(1, int(round(block_len)))
    omega_k = np.empty(K, dtype=float)
    for k in range(K):
        st = compute_segment_hac_stats(D[:, k], lag=lag_hac, kernel="bartlett")
        omega_k[k] = st["se_hac"] * math.sqrt(T)
    omega_k = np.maximum(omega_k, 1e-10)

    # Observed test stats: WRC uses un-studentized max, Hansen SPA uses studentized max_+(0)
    t_wrc_obs = float(np.max(math.sqrt(T) * d_bar))
    t_spa_obs = float(max(0.0, np.max((math.sqrt(T) * d_bar) / omega_k)))
    best_idx_wrc = int(np.argmax(d_bar))
    best_idx_spa = int(np.argmax(d_bar / omega_k))

    # Re-centering vectors for WRC and Hansen SPA (lower, consistent, upper)
    tau = math.sqrt(2.0 * math.log(max(math.log(max(T, 3)), 1.1)))
    thresh = -omega_k * tau
    sqrt_t_dbar = math.sqrt(T) * d_bar

    mu_wrc = np.zeros(K)
    mu_spa_l = np.minimum(d_bar, 0.0)
    mu_spa_c = np.where(sqrt_t_dbar <= thresh, d_bar, 0.0)
    mu_spa_u = np.zeros(K)

    rng = np.random.default_rng(seed)
    idx_mat = _stationary_bootstrap_indices(T, block_len=block_len, n_boot=n_boot, rng=rng)

    # Bootstrapped means `(n_boot, K)`
    boot_means = np.empty((n_boot, K), dtype=float)
    for b in range(n_boot):
        boot_means[b] = np.mean(D[idx_mat[b]], axis=0)

    centered = boot_means - d_bar[None, :]

    wrc_boot = np.max(math.sqrt(T) * centered, axis=1)
    # Under Hansen (2005) Eq. (7), Z*_{b,k} = d*_{b,k} - d_bar_k + mu_k
    spa_boot_l = np.maximum(0.0, np.max((math.sqrt(T) * (centered + mu_spa_l[None, :])) / omega_k[None, :], axis=1))
    spa_boot_c = np.maximum(0.0, np.max((math.sqrt(T) * (centered + mu_spa_c[None, :])) / omega_k[None, :], axis=1))
    spa_boot_u = np.maximum(0.0, np.max((math.sqrt(T) * (centered + mu_spa_u[None, :])) / omega_k[None, :], axis=1))

    return {
        "n_days": int(T),
        "n_strategies": int(K),
        "block_len": float(block_len),
        "n_boot": int(n_boot),
        "best_strategy_mean": str(strategy_names[best_idx_wrc]),
        "best_strategy_tstat": str(strategy_names[best_idx_spa]),
        "t_wrc_obs": t_wrc_obs,
        "p_wrc": float(np.mean(wrc_boot >= t_wrc_obs)),
        "t_spa_obs": t_spa_obs,
        "p_spa_lower": float(np.mean(spa_boot_l >= t_spa_obs)),
        "p_spa_consistent": float(np.mean(spa_boot_c >= t_spa_obs)),
        "p_spa_upper": float(np.mean(spa_boot_u >= t_spa_obs)),
        "per_strategy": {
            str(strategy_names[k]): {
                "mean_diff": float(d_bar[k]),
                "omega_hac": float(omega_k[k]),
                "t_hac": float((math.sqrt(T) * d_bar[k]) / omega_k[k]),
            }
            for k in range(K)
        },
    }


def compute_deflated_sharpe_ratio(
    returns: Sequence[float] | np.ndarray,
    n_trials: int = 32,
    sharpe_variance_across_trials: Optional[float] = None,
    periods_per_year: float = 365.0,
) -> Dict[str, Any]:
    """
    Computes Probabilistic Sharpe Ratio (PSR vs SR=0) and Deflated Sharpe Ratio (DSR)
    following Bailey & Lopez de Prado (2014) at native return frequency (`daily`).
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    T = len(r)
    if T < 10:
        return {"psr": 0.5, "dsr": 0.5, "sharpe_ann": 0.0, "n_trials": int(n_trials)}

    mean_r = float(np.mean(r))
    std_r = float(np.std(r, ddof=1))
    sr_daily = mean_r / std_r if std_r > 1e-12 else 0.0
    sr_ann = sr_daily * math.sqrt(periods_per_year)

    z = (r - mean_r) / std_r if std_r > 1e-12 else np.zeros_like(r)
    skew = float(np.mean(z ** 3))
    raw_kurt = float(np.mean(z ** 4))  # Normal = 3.0; Bailey-LdP denominator uses (raw_kurt - 1)/4

    def _sr_std_err(sr_target: float) -> float:
        denom_inner = 1.0 - skew * sr_target + ((raw_kurt - 1.0) / 4.0) * (sr_target ** 2)
        return math.sqrt(max(denom_inner, 1e-8) / max(T - 1, 1))

    # Probabilistic Sharpe Ratio vs 0 threshold
    se_psr = _sr_std_err(0.0)
    z_psr = sr_daily / se_psr if se_psr > 1e-12 else 0.0
    psr = float(norm.cdf(z_psr))

    # Expected maximum daily SR under N independent null strategies
    if sharpe_variance_across_trials is None:
        # Theoretical null variance across length-T Gaussian trials ~ 1 / (T - 1)
        var_sr_daily = 1.0 / max(T - 1, 1)
    else:
        var_sr_daily = max(float(sharpe_variance_across_trials), 1e-12)

    if n_trials <= 1:
        sr0_daily = 0.0
    else:
        z1 = norm.ppf(1.0 - 1.0 / n_trials)
        z2 = norm.ppf(1.0 - 1.0 / (math.e * n_trials))
        sr0_daily = math.sqrt(var_sr_daily) * ((1.0 - EULER_MASCHERONI) * z1 + EULER_MASCHERONI * z2)

    se_dsr = _sr_std_err(sr0_daily)
    z_dsr = (sr_daily - sr0_daily) / se_dsr if se_dsr > 1e-12 else 0.0
    dsr = float(norm.cdf(z_dsr))

    return {
        "n_obs": int(T),
        "n_trials": int(n_trials),
        "sharpe_daily": sr_daily,
        "sharpe_ann": sr_ann,
        "skewness": skew,
        "raw_kurtosis": raw_kurt,
        "excess_kurtosis": raw_kurt - 3.0,
        "sr0_benchmark_daily": sr0_daily,
        "sr0_benchmark_ann": sr0_daily * math.sqrt(periods_per_year),
        "psr_vs_zero": psr,
        "p_val_psr_one_sided": float(1.0 - psr),
        "dsr": dsr,
        "p_val_dsr_one_sided": float(1.0 - dsr),
    }


def benjamini_hochberg_fdr(p_values: Sequence[float]) -> List[float]:
    """Compute Benjamini-Hochberg adjusted FDR q-values preserving input order."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    ranked = p[order]
    q_ranked = np.empty(m, dtype=float)
    min_so_far = 1.0
    for i in range(m - 1, -1, -1):
        val = ranked[i] * m / (i + 1)
        min_so_far = min(min_so_far, float(val))
        q_ranked[i] = min_so_far
    q_out = np.empty(m, dtype=float)
    q_out[order] = np.clip(q_ranked, 0.0, 1.0)
    return [float(x) for x in q_out]


# ---------------------------------------------------------------------------
# 7. Exact Accounting-Identical Portfolio Simulator Wrapper for Stress Scenarios
# ---------------------------------------------------------------------------

def _select_weights_with_frac(
    scores_for_day: Dict[str, float],
    selection_mode: str,
    eligible_syms: List[str],
    selection_frac: float = 0.20,
) -> Dict[str, float]:
    if selection_mode == "BTC":
        return {"BTCUSDT": 1.0} if "BTCUSDT" in eligible_syms else {}
    if selection_mode == "EW":
        if not eligible_syms:
            return {}
        w = 1.0 / len(eligible_syms)
        return {s: w for s in eligible_syms}

    pairs = [(s, scores_for_day[s]) for s in eligible_syms if s in scores_for_day]
    if len(pairs) < 5:
        return {}
    pairs.sort(key=lambda x: x[1])
    k = max(1, int(math.ceil(len(pairs) * selection_frac)))
    chosen = [s for s, _ in pairs[-k:]]
    w = 1.0 / len(chosen)
    return {s: w for s in chosen}


def _solve_post_fee_equity_per_sym(
    v_pre: float,
    pre_values: Dict[str, float],
    target_weights: Dict[str, float],
    fee_by_sym: Dict[str, float],
    default_fee: float,
) -> Tuple[float, float, float]:
    """Fixed-point solver generalizing `_solve_post_fee_equity` with per-symbol slippage+fee."""
    all_syms = set(target_weights) | set(pre_values)
    v_post = v_pre
    fee = 0.0
    traded = 0.0
    for _ in range(6):
        traded = 0.0
        fee = 0.0
        for s in all_syms:
            delta = abs(target_weights.get(s, 0.0) * v_post - pre_values.get(s, 0.0))
            traded += delta
            fee += fee_by_sym.get(s, default_fee) * delta
        v_post = max(0.0, v_pre - fee)
    return v_post, fee, traded


def simulate_staggered_portfolio_stress(
    price_book: PriceBook,
    signal_dates: List[date],
    daily_scores: Dict[date, Optional[Dict[str, float]]],
    macro_weights: Dict[date, float],
    selection_mode: str = "Q5",
    selection_frac: float = 0.20,
    n_cohorts: int = 14,
    fee_oneway: float = FEE_ONEWAY_DEFAULT,
    extra_slippage_by_sym_date: Optional[Dict[Tuple[str, date], float]] = None,
    allowed_syms_by_date: Optional[Dict[date, set[str]]] = None,
    delist_haircut: float = 0.0,
    forced_unresolved_loss: float = 0.0,
    strategy_name: str = "BR005_2_Stress",
    regime_flags: Optional[Dict[str, bool]] = None,
) -> Dict[str, Any]:
    """
    Identical unified daily MTM accounting to `portfolio_sim_v2.simulate_staggered_portfolio`
    (verified bit-for-bit at default parameters), extended for Stage 3 stress tests:
      - Custom `selection_frac` (Top 10%, Top 20%, Top 30%, Top 40%)
      - Liquidity filter `allowed_syms_by_date`
      - Per-asset daily liquidity slippage add-on (`extra_slippage_by_sym_date`)
      - Terminal delisting haircut (`delist_haircut`) & synthetic unresolved loss (`forced_unresolved_loss`)
    """
    pit = price_book.pit
    cohort_weights: List[Dict[str, float]] = [{} for _ in range(n_cohorts)]
    shares_held: Dict[str, float] = {}
    cash_held: float = 1.0
    gross_shares_held: Dict[str, float] = {}
    gross_cash_held: float = 1.0

    prev_exec_date: Optional[date] = None
    prev_w_macro_eff: float = 0.0
    daily_records: List[Dict[str, Any]] = []

    for day_idx, sig_dt in enumerate(signal_dates):
        exec_dt = sig_dt + pd.Timedelta(days=1)
        next_exec_dt = exec_dt + pd.Timedelta(days=1)
        exec_date_py = exec_dt.date() if isinstance(exec_dt, pd.Timestamp) else exec_dt
        next_date_py = next_exec_dt.date() if isinstance(next_exec_dt, pd.Timestamp) else next_exec_dt

        if prev_exec_date is not None:
            for c_idx in range(n_cohorts):
                cw = cohort_weights[c_idx]
                if not cw:
                    continue
                drifted: Dict[str, float] = {}
                tot_w = 0.0
                for sym, w_val in cw.items():
                    if sym == "__CASH__":
                        drifted[sym] = w_val
                        tot_w += w_val
                        continue
                    p0 = price_book.get_open(sym, prev_exec_date)
                    p1 = price_book.get_open(sym, exec_date_py)
                    if p0 is not None and p1 is not None:
                        nv = w_val * (p1 / p0)
                        drifted[sym] = nv
                        tot_w += nv
                cohort_weights[c_idx] = {s: v / tot_w for s, v in drifted.items()} if tot_w > 0.0 else {}

        pre_spot_vals: Dict[str, float] = {}
        for sym, sh in shares_held.items():
            op = price_book.get_open(sym, exec_date_py)
            if op is not None:
                pre_spot_vals[sym] = sh * op
        v_pre = cash_held + sum(pre_spot_vals.values())

        gross_pre_vals: Dict[str, float] = {}
        for sym, sh in gross_shares_held.items():
            op = price_book.get_open(sym, exec_date_py)
            if op is not None:
                gross_pre_vals[sym] = sh * op
        gross_v_pre = gross_cash_held + sum(gross_pre_vals.values())

        c_rot = day_idx % n_cohorts
        scores_today = daily_scores.get(sig_dt)
        eligible_set = pit.eligible_symbols(sig_dt)
        if allowed_syms_by_date is not None and sig_dt in allowed_syms_by_date:
            eligible_set = eligible_set & allowed_syms_by_date[sig_dt]
        executable_syms = sorted(s for s in eligible_set if price_book.has_open(s, exec_date_py))

        if selection_mode in ("EW", "BTC"):
            new_cohort_w = _select_weights_with_frac({}, selection_mode, executable_syms, selection_frac)
            w_macro_eff = float(macro_weights.get(sig_dt, 1.0))
        elif scores_today is None:
            new_cohort_w = {}
            w_macro_eff = 0.0
        else:
            new_cohort_w = _select_weights_with_frac(scores_today, selection_mode, executable_syms, selection_frac)
            w_macro_eff = float(macro_weights.get(sig_dt, 1.0))
            if not new_cohort_w:
                w_macro_eff = 0.0

        prev_cohorts_snapshot = [dict(cw) for cw in cohort_weights]
        cohort_weights[c_rot] = new_cohort_w

        inv_m = 1.0 / n_cohorts
        unnetted_rot_trade = 0.0
        for idx_c in range(n_cohorts):
            cw_old = prev_cohorts_snapshot[idx_c]
            cw_new = cohort_weights[idx_c]
            syms_c = (set(cw_old) | set(cw_new)) - {"__CASH__"}
            for sym in syms_c:
                w_old_c = prev_w_macro_eff * inv_m * cw_old.get(sym, 0.0)
                w_new_c = w_macro_eff * inv_m * cw_new.get(sym, 0.0)
                unnetted_rot_trade += abs(w_new_c - w_old_c)
        prev_w_macro_eff = w_macro_eff

        agg_sleeve_w: Dict[str, float] = {}
        for cw in cohort_weights:
            for sym, w_val in cw.items():
                if sym == "__CASH__":
                    continue
                agg_sleeve_w[sym] = agg_sleeve_w.get(sym, 0.0) + (w_val * inv_m)

        target_spot_w: Dict[str, float] = {}
        if w_macro_eff > 0.0:
            for sym, sw in agg_sleeve_w.items():
                tw = w_macro_eff * sw
                if tw > 0.0:
                    target_spot_w[sym] = tw

        total_spot_target_w = sum(target_spot_w.values())
        target_cash_w = max(0.0, 1.0 - total_spot_target_w)

        if extra_slippage_by_sym_date is None:
            v_post, rebalance_fee, traded_notional = _solve_post_fee_equity(
                v_pre, pre_spot_vals, target_spot_w, fee_oneway
            )
        else:
            fee_map = {
                s: fee_oneway + extra_slippage_by_sym_date.get((s, sig_dt), 0.0)
                for s in (set(target_spot_w) | set(pre_spot_vals))
            }
            v_post, rebalance_fee, traded_notional = _solve_post_fee_equity_per_sym(
                v_pre, pre_spot_vals, target_spot_w, fee_map, fee_oneway
            )

        gross_v_post, _, _ = _solve_post_fee_equity(gross_v_pre, gross_pre_vals, target_spot_w, 0.0)

        new_shares_held: Dict[str, float] = {}
        for sym, tw in target_spot_w.items():
            op = price_book.get_open(sym, exec_date_py)
            if op is not None and op > 0.0:
                new_shares_held[sym] = (tw * v_post) / op
        new_cash_held = max(0.0, v_post - sum(
            sh * price_book.get_open(s, exec_date_py) for s, sh in new_shares_held.items()
        ))

        new_gross_shares: Dict[str, float] = {}
        for sym, tw in target_spot_w.items():
            op = price_book.get_open(sym, exec_date_py)
            if op is not None and op > 0.0:
                new_gross_shares[sym] = (tw * gross_v_post) / op
        new_gross_cash = max(0.0, gross_v_post - sum(
            sh * price_book.get_open(s, exec_date_py) for s, sh in new_gross_shares.items()
        ))

        end_spot_val = 0.0
        end_cash_val = new_cash_held
        gross_end_spot = 0.0
        gross_end_cash = new_gross_cash

        delist_liq_count = 0
        delist_fees = 0.0
        unresolved_cnt = 0
        surviving_shares: Dict[str, float] = {}
        surviving_gross_shares: Dict[str, float] = {}

        for sym, sh in new_shares_held.items():
            next_op = price_book.get_open(sym, next_date_py)
            g_sh = new_gross_shares.get(sym, 0.0)
            if next_op is not None:
                end_spot_val += sh * next_op
                gross_end_spot += g_sh * next_op
                surviving_shares[sym] = sh
                surviving_gross_shares[sym] = g_sh
            else:
                d_dt = price_book.delist_dates.get(sym)
                if d_dt == exec_date_py and price_book.terminal_verified.get(sym, False):
                    eff_loss = max(delist_haircut, forced_unresolved_loss)
                    term_px = price_book.delist_close[sym] * max(0.0, 1.0 - eff_loss)
                    gross_proceeds = sh * term_px
                    liq_fee = fee_oneway * gross_proceeds
                    end_cash_val += (gross_proceeds - liq_fee)
                    gross_end_cash += g_sh * term_px
                    delist_liq_count += 1
                    delist_fees += liq_fee
                    for cw in cohort_weights:
                        if sym in cw:
                            w_del = cw.pop(sym)
                            cw["__CASH__"] = cw.get("__CASH__", 0.0) + w_del
                else:
                    cur_op = (price_book.get_open(sym, exec_date_py) or 0.0) * max(0.0, 1.0 - forced_unresolved_loss)
                    end_spot_val += sh * cur_op
                    gross_end_spot += g_sh * cur_op
                    surviving_shares[sym] = sh
                    surviving_gross_shares[sym] = g_sh
                    unresolved_cnt += 1

        v_end = end_spot_val + end_cash_val
        gross_v_end = gross_end_spot + gross_end_cash
        total_day_fee = rebalance_fee + delist_fees
        gross_day_ret = (gross_v_end / gross_v_pre) - 1.0 if gross_v_pre > 0 else 0.0
        net_day_ret = (v_end / v_pre) - 1.0 if v_pre > 0 else 0.0
        fee_drag = total_day_fee / v_pre if v_pre > 0 else 0.0
        traded_pct = traded_notional / v_pre if v_pre > 0 else 0.0

        daily_records.append({
            "signal_date": str(sig_dt),
            "exec_date": str(exec_date_py),
            "next_exec_date": str(next_date_py),
            "v_pre": v_pre,
            "v_post_fee": v_post,
            "v_end": v_end,
            "gross_return": gross_day_ret,
            "net_return": net_day_ret,
            "fee_paid": total_day_fee,
            "fee_drag": fee_drag,
            "traded_notional_pct": traded_pct,
            "unnetted_cohort_traded_pct": unnetted_rot_trade,
            "market_exposure": total_spot_target_w,
            "cash_exposure": target_cash_w,
            "n_held_assets": len(new_shares_held),
            "delisting_liquidations": delist_liq_count,
            "unresolved_events": unresolved_cnt,
            "gross_equity": gross_v_end,
            "net_equity": v_end,
        })

        shares_held = surviving_shares
        cash_held = end_cash_val
        gross_shares_held = surviving_gross_shares
        gross_cash_held = gross_end_cash
        prev_exec_date = exec_date_py

    summary = compute_daily_metrics(daily_records, strategy_name, regime_flags=regime_flags)
    return {
        "summary": summary,
        "daily_curve": daily_records,
    }
