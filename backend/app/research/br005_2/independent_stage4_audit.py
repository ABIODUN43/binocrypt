"""
BR-005.2 Stage 4 — Independent From-Scratch Scientific Audit
==============================================================
Read-only independent audit script verifying BR-005.2 Stage 4.
Zero runtime imports from Stage 2/3/4 helper libraries (`signal_decomp_v2`,
`stats_validation_v2`, `portfolio_sim_v2`, `study_stage2/3/4`, `walk_forward_v2`)
for statistical, residualization, or portfolio logic — all key metrics are
recomputed cleanly from frozen raw OHLCV, PIT_V2 CSV, Stage 1 feature/label
Parquets, and cached Stage 2 Policy 3 daily predictions.

Strictly preserves Stages 1-4 untouched. Governance: RESEARCH_ONLY.
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from lightgbm import LGBMRanker
from scipy.stats import norm, rankdata, spearmanr, t as student_t

FEATURE_COLS: List[str] = [
    "dd_from_30d_high", "dd_from_90d_high", "dd_from_180d_high", "dd_from_365d_high",
    "up_from_30d_low", "up_from_90d_low", "up_from_180d_low", "up_from_365d_low",
    "dist_from_ath", "dist_from_atl",
    "dist_ema20", "dist_ema50", "dist_ema200", "ema20_slope_5d",
    "mom_7d", "mom_14d", "mom_30d", "mom_60d", "mom_90d",
    "rsi14", "rsi_change_7d", "macd_hist", "macd_accel_3d",
    "adx14", "adx_change_7d",
    "lower_low_count_20d", "higher_low_count_20d", "lower_high_count_20d", "higher_high_count_20d",
    "trend_persistence_20d",
    "rvol20", "vol_zscore_30d", "vol_price_divergence", "taker_buy_ratio", "amihud_illiquidity_proxy",
    "realized_vol_14d", "vol_change_14d", "atr_pct_14d", "bb_width", "bb_percentile_90d",
    "rel_strength_btc_7d", "rel_strength_btc_14d", "rel_strength_eth_7d", "rel_strength_eth_14d",
    "market_breadth_proxy",
]

FEATURE_GROUPS_STAGE4 = {
    "slow_structural_and_liquidity": [
        "dist_from_ath", "dist_from_atl", "dd_from_365d_high", "up_from_365d_low",
        "dd_from_180d_high", "up_from_180d_low", "dist_ema200", "amihud_illiquidity_proxy",
    ],
    "medium_trend_and_volatility": [
        "dd_from_90d_high", "up_from_90d_low", "dd_from_30d_high", "up_from_30d_low",
        "dist_ema50", "mom_30d", "mom_60d", "mom_90d", "adx14", "adx_change_7d",
        "realized_vol_14d", "atr_pct_14d", "bb_width", "bb_percentile_90d", "vol_zscore_30d", "rvol20",
    ],
}
FEATURE_GROUPS_STAGE4["short_term_dynamic_and_rel_strength"] = [
    c for c in FEATURE_COLS
    if c not in FEATURE_GROUPS_STAGE4["slow_structural_and_liquidity"]
    and c not in FEATURE_GROUPS_STAGE4["medium_trend_and_volatility"]
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    raise TypeError(f"Not JSON serializable: {type(obj).__name__}")


# ---------------------------------------------------------------------------
# Independent Statistical Inference Library (From Scratch)
# ---------------------------------------------------------------------------

def indep_daily_ic_and_spread(
    df: pd.DataFrame,
    score_col: str,
    target_col: str = "fwd_ret_exec_14d",
    min_n: int = 15,
) -> pd.DataFrame:
    rows = []
    for dt, grp in df.groupby("date", sort=True):
        sub = grp.dropna(subset=[score_col, target_col])
        n = len(sub)
        if n < min_n:
            continue
        sc = sub[score_col].to_numpy(dtype=float)
        tg = sub[target_col].to_numpy(dtype=float)
        if np.std(sc) < 1e-12 or np.std(tg) < 1e-12:
            continue
        ic, _ = spearmanr(sc, tg)
        if not np.isfinite(ic):
            continue
        order = np.argsort(sc, kind="mergesort")
        tg_s = tg[order]
        edges = np.linspace(0, n, 6).round().astype(int)
        q1 = float(np.mean(tg_s[edges[0]:edges[1]]))
        q5 = float(np.mean(tg_s[edges[4]:edges[5]]))
        rows.append({
            "date": pd.Timestamp(dt).floor("D"),
            "n_assets": int(n),
            "rank_ic": float(ic),
            "q1_ret": q1,
            "q5_ret": q5,
            "q5_q1_spread": q5 - q1,
        })
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def indep_hac(
    series: Sequence[float] | np.ndarray,
    lag: int = 15,
    segment_ids: Optional[Sequence[Any]] = None,
    kernel: str = "bartlett",
) -> Dict[str, float]:
    x = np.asarray(series, dtype=float)
    T = len(x)
    if T < 3:
        return {"n": T, "mean": 0.0, "se_iid": 0.0, "t_iid": 0.0, "se_hac": 0.0, "t_hac": 0.0, "p_hac": 1.0}
    mn = float(np.mean(x))
    dev = x - mn
    sd = float(np.std(x, ddof=1))
    se_iid = sd / math.sqrt(T)
    t_iid = mn / se_iid if se_iid > 1e-12 else 0.0
    seg = np.zeros(T, dtype=int) if segment_ids is None else np.asarray(segment_ids)

    gamma0 = float(np.sum(dev ** 2) / T)
    wsum = 0.0
    eff_lag = min(max(int(lag), 0), T - 2)
    for l in range(1, eff_lag + 1):
        w = 1.0 - (l / (eff_lag + 1.0)) if kernel == "bartlett" else 1.0
        ok = seg[l:] == seg[:-l]
        if np.any(ok):
            gl = float(np.sum((dev[l:] * dev[:-l])[ok]) / T)
            wsum += 2.0 * w * gl
    lrv = gamma0 + wsum
    var_hac = (lrv / T) if lrv > 0.0 else (sd ** 2 / T)
    se_hac = math.sqrt(max(var_hac, 1e-16))
    t_hac = mn / se_hac if se_hac > 1e-12 else 0.0
    p_hac = float(2.0 * student_t.sf(abs(t_hac), df=max(T - 1, 1))) if se_hac > 1e-12 else 1.0
    return {"n": int(T), "mean": mn, "se_iid": se_iid, "t_iid": t_iid, "se_hac": se_hac, "t_hac": t_hac, "p_hac": p_hac}


def indep_nonov_stride(series: Sequence[float] | np.ndarray, horizon: int = 14) -> Dict[str, Any]:
    x = np.asarray(series, dtype=float)
    ps, ts, ms = [], [], []
    for ph in range(horizon):
        sub = x[ph::horizon]
        sub = sub[np.isfinite(sub)]
        if len(sub) < 3:
            continue
        se = float(np.std(sub, ddof=1)) / math.sqrt(len(sub))
        t_val = float(np.mean(sub)) / se if se > 1e-12 else 0.0
        p_val = float(2.0 * student_t.sf(abs(t_val), df=len(sub) - 1)) if se > 1e-12 else 1.0
        ms.append(float(np.mean(sub)))
        ts.append(t_val)
        ps.append(p_val)
    return {
        "n_phases": len(ps),
        "median_p": float(np.median(ps)) if ps else 1.0,
        "sig_phases_p05": int(sum(1 for p, m in zip(ps, ms) if p < 0.05 and m > 0)),
        "mean_across_phases": float(np.mean(ms)) if ms else 0.0,
        "min_t": float(np.min(ts)) if ts else 0.0,
        "max_t": float(np.max(ts)) if ts else 0.0,
    }


def indep_moving_boot_ci(
    series: Sequence[float] | np.ndarray,
    block_len: int = 14,
    n_boot: int = 1500,
    seed: int = 42,
) -> Tuple[float, float, float]:
    x = np.asarray(series, dtype=float)
    n = len(x)
    rng = np.random.default_rng(seed)
    max_st = max(1, n - block_len + 1)
    nb = int(math.ceil(n / block_len))
    starts = rng.integers(0, max_st, size=(n_boot, nb))
    idx = (starts[:, :, None] + np.arange(block_len)[None, None, :]).reshape(n_boot, -1)[:, :n]
    bmeans = np.mean(x[idx], axis=1)
    lo, hi = np.percentile(bmeans, [2.5, 97.5])
    centered = bmeans - np.mean(bmeans)
    p2 = float(np.mean(np.abs(centered) >= abs(float(np.mean(x)))))
    return float(lo), float(hi), p2


def indep_bh_fdr(p_vals: Sequence[float]) -> List[float]:
    p = np.asarray(p_vals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q_r = np.empty(m, dtype=float)
    cur = 1.0
    for i in range(m - 1, -1, -1):
        cur = min(cur, float(ranked[i] * m / (i + 1)))
        q_r[i] = cur
    q = np.empty(m, dtype=float)
    q[order] = np.clip(q_r, 0.0, 1.0)
    return [float(v) for v in q]


def indep_holm(p_vals: Sequence[float]) -> List[float]:
    p = np.asarray(p_vals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adj = np.empty(m, dtype=float)
    cur = 0.0
    for i in range(m):
        cur = max(cur, float(ranked[i] * (m - i)))
        adj[i] = min(cur, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = adj
    return [float(v) for v in out]


def indep_dsr(returns: Sequence[float], n_trials: int, var_sr_daily: Optional[float] = None) -> Dict[str, float]:
    r = np.asarray(returns, dtype=float)
    T = len(r)
    mn, sd = float(np.mean(r)), float(np.std(r, ddof=1))
    sr = mn / sd if sd > 1e-12 else 0.0
    z = (r - mn) / sd if sd > 1e-12 else np.zeros_like(r)
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))
    v = (1.0 / max(T - 1, 1)) if var_sr_daily is None else max(var_sr_daily, 1e-12)
    emc = 0.5772156649015329
    sr0 = 0.0 if n_trials <= 1 else math.sqrt(v) * (
        (1.0 - emc) * norm.ppf(1.0 - 1.0 / n_trials) + emc * norm.ppf(1.0 - 1.0 / (math.e * n_trials))
    )
    se = math.sqrt(max(1.0 - skew * sr0 + ((kurt - 1.0) / 4.0) * (sr0 ** 2), 1e-8) / max(T - 1, 1))
    return {"sharpe_ann": sr * math.sqrt(365.0), "sr0_ann": sr0 * math.sqrt(365.0), "dsr": float(norm.cdf((sr - sr0) / se))}


def indep_spa(diff_mat: np.ndarray, names: Sequence[str], block_len: float = 14.0, n_boot: int = 1500, seed: int = 7) -> Dict[str, Any]:
    D = np.asarray(diff_mat, dtype=float)
    T, K = D.shape
    d_bar = np.mean(D, axis=0)
    lag = max(1, int(round(block_len)))
    omega = np.array([max(indep_hac(D[:, k], lag=lag)["se_hac"] * math.sqrt(T), 1e-10) for k in range(K)])
    t_wrc = float(np.max(math.sqrt(T) * d_bar))
    t_spa = float(max(0.0, np.max((math.sqrt(T) * d_bar) / omega)))
    tau = math.sqrt(2.0 * math.log(max(math.log(max(T, 3)), 1.1)))
    mu_c = np.where(math.sqrt(T) * d_bar <= -omega * tau, d_bar, 0.0)

    rng = np.random.default_rng(seed)
    p_g = 1.0 / block_len
    jumps = rng.random((n_boot, T)) < p_g
    r_st = rng.integers(0, T, size=(n_boot, T))
    idx_m = np.empty((n_boot, T), dtype=int)
    idx_m[:, 0] = r_st[:, 0]
    for t in range(1, T):
        idx_m[:, t] = np.where(jumps[:, t], r_st[:, t], (idx_m[:, t - 1] + 1) % T)

    b_means = np.empty((n_boot, K), dtype=float)
    for b in range(n_boot):
        b_means[b] = np.mean(D[idx_m[b]], axis=0)
    cent = b_means - d_bar[None, :]
    wrc_b = np.max(math.sqrt(T) * cent, axis=1)
    spa_c_b = np.maximum(0.0, np.max((math.sqrt(T) * (cent + mu_c[None, :])) / omega[None, :], axis=1))
    return {
        "best_t_strategy": str(names[int(np.argmax(d_bar / omega))]),
        "best_mean_strategy": str(names[int(np.argmax(d_bar))]),
        "t_wrc": t_wrc,
        "p_wrc": float(np.mean(wrc_b >= t_wrc)),
        "t_spa": t_spa,
        "p_spa_consistent": float(np.mean(spa_c_b >= t_spa)),
    }


def _zscore_cs(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=float)
    med = np.nanmedian(x)
    x = np.where(np.isfinite(x), x, med if np.isfinite(med) else 0.0)
    lo, hi = np.percentile(x, [1.0, 99.0])
    x = np.clip(x, lo, hi)
    sd = np.std(x)
    return np.zeros_like(x) if sd < 1e-12 else (x - np.mean(x)) / sd


def indep_residualize_daily(df: pd.DataFrame, y_col: str, ctrl_cols: Sequence[str]) -> Tuple[np.ndarray, float]:
    out = np.full(len(df), np.nan, dtype=float)
    r2s = []
    for _, idx in df.groupby("date", sort=True).indices.items():
        if len(idx) < max(15, len(ctrl_cols) + 5):
            continue
        y = _zscore_cs(df[y_col].iloc[idx].to_numpy(dtype=float))
        X = np.column_stack([np.ones(len(idx))] + [_zscore_cs(df[c].iloc[idx].to_numpy(dtype=float)) for c in ctrl_cols])
        coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ coef
        out[idx] = res
        tss = float(np.sum((y - np.mean(y)) ** 2))
        r2s.append(1.0 - float(np.sum(res ** 2)) / tss if tss > 1e-12 else 0.0)
    return out, float(np.mean(r2s)) if r2s else 0.0


def indep_fama_macbeth(df: pd.DataFrame, target_col: str, preds: Sequence[str]) -> Dict[str, Any]:
    coefs = []
    for _, grp in df.groupby("date", sort=True):
        sub = grp.dropna(subset=[target_col] + list(preds))
        if len(sub) < max(20, len(preds) + 5):
            continue
        y = sub[target_col].to_numpy(dtype=float)
        if np.std(y) < 1e-12:
            continue
        X = np.column_stack([np.ones(len(sub))] + [_zscore_cs(sub[p].to_numpy(dtype=float)) for p in preds])
        c, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        coefs.append(c)
    M = np.vstack(coefs)
    out = {}
    for j, name in enumerate(["intercept"] + list(preds)):
        h = indep_hac(M[:, j], lag=15)
        no = indep_nonov_stride(M[:, j], horizon=14)
        out[name] = {
            "slope_pct": h["mean"] * 100.0,
            "t_hac_15": h["t_hac"],
            "p_hac_15": h["p_hac"],
            "nonov_median_p": no["median_p"],
        }
    return out


# ---------------------------------------------------------------------------
# Independent From-Scratch 14-Cohort Daily MTM Spot Simulator
# ---------------------------------------------------------------------------

def indep_simulate_14tranche(
    bars_map: Dict[str, Dict[date, Tuple[float, float, int]]],
    pit_df: pd.DataFrame,
    sig_dates: List[date],
    scores_by_date: Optional[Dict[date, Dict[str, float]]],
    macro_by_date: Dict[date, float],
    mode: str = "Q5",            # Q5, EW, BTC
    n_cohorts: int = 14,
    base_fee: float = 0.0020,
    extra_slip: Optional[Dict[Tuple[str, date], float]] = None,
    allowed_by_date: Optional[Dict[date, set[str]]] = None,
) -> Dict[str, Any]:
    listed_map: Dict[str, date] = {}
    delisted_map: Dict[str, Optional[date]] = {}
    delist_px: Dict[str, float] = {}
    term_ver: Dict[str, bool] = {}

    for r in pit_df.itertuples(index=False):
        if not bool(r.has_local_raw):
            continue
        listed_map[r.symbol] = pd.Timestamp(r.listed_date).date()
        delisted_map[r.symbol] = pd.Timestamp(r.delisted_date).date() if pd.notna(r.delisted_date) else None
        delist_px[r.symbol] = float(r.last_executable_close) if pd.notna(r.last_executable_close) else float("nan")
        term_ver[r.symbol] = bool(r.terminal_price_verified)

    cohorts: List[Dict[str, float]] = [{} for _ in range(n_cohorts)]
    shares: Dict[str, float] = {}
    cash: float = 1.0
    prev_ex: Optional[date] = None
    curve: List[Dict[str, Any]] = []

    def _op(sym: str, dt: date) -> Optional[float]:
        b = bars_map.get(sym, {}).get(dt)
        return float(b[0]) if (b is not None and b[0] > 0.0 and b[2] > 0) else None

    for idx, sd in enumerate(sig_dates):
        ex = sd + timedelta(days=1)
        nx = sd + timedelta(days=2)

        if prev_ex is not None:
            for c_i in range(n_cohorts):
                cw = cohorts[c_i]
                if not cw:
                    continue
                drifted, tot = {}, 0.0
                for s, w in cw.items():
                    if s == "__CASH__":
                        drifted[s] = w
                        tot += w
                    else:
                        p0, p1 = _op(s, prev_ex), _op(s, ex)
                        if p0 is not None and p1 is not None:
                            nv = w * (p1 / p0)
                            drifted[s] = nv
                            tot += nv
                cohorts[c_i] = {s: v / tot for s, v in drifted.items()} if tot > 0 else {}

        pre_vals = {s: sh * _op(s, ex) for s, sh in shares.items() if _op(s, ex) is not None}
        v_pre = cash + sum(pre_vals.values())

        elig = [
            s for s, ls in listed_map.items()
            if sd >= ls and (delisted_map[s] is None or sd <= delisted_map[s]) and _op(s, ex) is not None
        ]
        if allowed_by_date is not None and sd in allowed_by_date:
            elig = [s for s in elig if s in allowed_by_date[sd]]
        elig.sort()

        if mode == "BTC":
            new_cw = {"BTCUSDT": 1.0} if "BTCUSDT" in elig else {}
        elif mode == "EW":
            new_cw = {s: 1.0 / len(elig) for s in elig} if elig else {}
        else:
            sc_map = scores_by_date.get(sd, {}) if scores_by_date else {}
            pairs = sorted([(s, sc_map[s]) for s in elig if s in sc_map], key=lambda x: x[1])
            if len(pairs) < 5:
                new_cw = {}
            else:
                k = max(1, int(math.ceil(len(pairs) * 0.20)))
                chosen = [s for s, _ in pairs[-k:]]
                new_cw = {s: 1.0 / len(chosen) for s in chosen}

        w_mac = float(macro_by_date.get(sd, 1.0)) if new_cw else 0.0
        cohorts[idx % n_cohorts] = new_cw

        target_w: Dict[str, float] = {}
        if w_mac > 0.0:
            inv_m = 1.0 / n_cohorts
            for cw in cohorts:
                for s, w in cw.items():
                    if s != "__CASH__":
                        target_w[s] = target_w.get(s, 0.0) + w_mac * inv_m * w

        # Fixed-point fee solver
        all_s = set(target_w) | set(pre_vals)
        fee_map = {s: base_fee + (extra_slip.get((s, sd), 0.0) if extra_slip else 0.0) for s in all_s}
        v_post, fee, traded = v_pre, 0.0, 0.0
        for _ in range(6):
            traded = 0.0
            fee = 0.0
            for s in all_s:
                dlt = abs(target_w.get(s, 0.0) * v_post - pre_vals.get(s, 0.0))
                traded += dlt
                fee += fee_map[s] * dlt
            v_post = max(0.0, v_pre - fee)

        new_sh = {s: (tw * v_post) / _op(s, ex) for s, tw in target_w.items() if _op(s, ex) is not None}
        new_cash = max(0.0, v_post - sum(sh * _op(s, ex) for s, sh in new_sh.items()))

        end_spot, end_cash = 0.0, new_cash
        surv_sh: Dict[str, float] = {}
        for s, sh in new_sh.items():
            np_x = _op(s, nx)
            if np_x is not None:
                end_spot += sh * np_x
                surv_sh[s] = sh
            elif delisted_map.get(s) == ex and term_ver.get(s, False):
                gp = sh * delist_px[s]
                lf = base_fee * gp
                end_cash += gp - lf
                fee += lf
                for cw in cohorts:
                    if s in cw:
                        wd = cw.pop(s)
                        cw["__CASH__"] = cw.get("__CASH__", 0.0) + wd
            else:
                end_spot += sh * (_op(s, ex) or 0.0)
                surv_sh[s] = sh

        v_end = end_spot + end_cash
        curve.append({
            "signal_date": sd,
            "net_return": (v_end / v_pre) - 1.0 if v_pre > 0 else 0.0,
            "fee_drag": fee / v_pre if v_pre > 0 else 0.0,
            "traded_pct": traded / v_pre if v_pre > 0 else 0.0,
            "exposure": sum(target_w.values()),
            "net_equity": v_end,
        })
        shares, cash, prev_ex = surv_sh, end_cash, ex

    rets = np.array([c["net_return"] for c in curve], dtype=float)
    eq = np.concatenate([[1.0], np.cumprod(1.0 + rets)])
    rmax = np.maximum.accumulate(eq)
    max_dd = float(np.max((rmax - eq) / rmax))
    sd = float(np.std(rets))
    sharpe = float((np.mean(rets) / sd) * math.sqrt(365.0)) if sd > 1e-12 else 0.0
    cagr = float((eq[-1] ** (365.0 / len(rets))) - 1.0)
    return {
        "days": len(rets),
        "cum_return_net": float(eq[-1] - 1.0),
        "cagr_net": cagr,
        "ann_vol": sd * math.sqrt(365.0),
        "sharpe_net": sharpe,
        "max_dd_net": max_dd,
        "fee_drag_pct": float((1.0 - np.prod(1.0 - np.array([c["fee_drag"] for c in curve]))) * 100.0),
        "avg_exposure": float(np.mean([c["exposure"] for c in curve])),
        "daily_returns": rets,
        "daily_curve": curve,
    }


# ---------------------------------------------------------------------------
# Main Audit Execution
# ---------------------------------------------------------------------------

def run_independent_stage4_review(backend_dir: Path) -> Dict[str, Any]:
    out_dir = backend_dir / "data" / "research" / "BR-005.2" / "stage4_review_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 0. Verify all upstream Stage 1..4 artifacts exist & record initial hashes
    s4_manifest = json.loads((backend_dir / "data/research/BR-005.2/stage4_outputs/STAGE4_SHA256_MANIFEST.json").read_text())
    stage4_raw = json.loads((backend_dir / "br005_2_stage4_results_raw.json").read_text())
    stage3_raw = json.loads((backend_dir / "br005_2_stage3_results_raw.json").read_text())
    s2_folds = json.loads((backend_dir / "data/research/BR-005.2/stage2_outputs/fold_level_evaluations.json").read_text())

    # 1. Load raw OHLCV, PIT_V2, Stage 1 Features & Labels, and Stage 2 Predictions independently
    pit_df = pd.read_csv(backend_dir / "data/research/BR-005.2/universe_pit_v2.csv")
    feat_dir = backend_dir / "data/research/BR-005.2/features"
    lbl_dir = backend_dir / "data/research/BR-005.2/labels"
    raw_dir = backend_dir / "data/raw/binance/spot"

    bars_map: Dict[str, Dict[date, Tuple[float, float, int]]] = {}
    panel_parts: List[pd.DataFrame] = []
    btc_raw = pd.read_parquet(raw_dir / "BTCUSDT.parquet").sort_values("open_time").drop_duplicates("open_time")
    btc_exec = btc_raw.loc[(btc_raw["trade_count"] > 0) & (btc_raw["volume"] > 0) & (btc_raw["close"] > 0)].copy()
    btc_exec["date"] = pd.to_datetime(btc_exec["open_time"], unit="ms", utc=True).dt.tz_localize(None).dt.date
    btc_exec["ema50"] = btc_exec["close"].ewm(span=50, adjust=False).mean()
    btc_exec["btc_r1"] = btc_exec["close"].pct_change()
    btc_exec["btc_var60"] = btc_exec["btc_r1"].rolling(60, min_periods=20).var(ddof=1)
    btc_lookup = btc_exec.set_index("open_time")[["btc_r1", "btc_var60"]]

    for f_path in sorted(feat_dir.glob("*.parquet")):
        sym = f_path.stem
        r_df = pd.read_parquet(raw_dir / f"{sym}.parquet").sort_values("open_time").drop_duplicates("open_time")
        ex_df = r_df.loc[(r_df["trade_count"] > 0) & (r_df["volume"] > 0) & (r_df["close"] > 0)].reset_index(drop=True)
        dts = pd.to_datetime(ex_df["open_time"], unit="ms", utc=True).dt.tz_localize(None).dt.date
        bars_map[sym] = {
            dt: (float(o), float(c), int(tr))
            for dt, o, c, tr in zip(dts, ex_df["open"], ex_df["close"], ex_df["trade_count"])
        }
        ex_df["qv_30d_strict"] = ex_df["quote_volume"].rolling(30, min_periods=30).median()
        ex_df["qv_30d_min1"] = ex_df["quote_volume"].rolling(30, min_periods=1).median()
        ex_df["r1"] = ex_df["close"].pct_change()
        ex_df = ex_df.join(btc_lookup, on="open_time", how="left")
        if sym == "BTCUSDT":
            ex_df["btc_beta_60d"] = 1.0
        else:
            cov = ex_df["r1"].rolling(60, min_periods=20).cov(ex_df["btc_r1"])
            ex_df["btc_beta_60d"] = (cov / ex_df["btc_var60"].replace(0.0, np.nan)).clip(-3.0, 5.0).fillna(1.0)

        f_df = pd.read_parquet(f_path)
        if "open_time" not in f_df.columns and "timestamp" in f_df.columns:
            f_df = f_df.rename(columns={"timestamp": "open_time"})
        elif "timestamp" in f_df.columns:
            f_df = f_df.drop(columns=["timestamp"])
        l_df = pd.read_parquet(lbl_dir / f"{sym}.parquet")
        m_df = pd.merge(f_df, l_df[["open_time", "fwd_ret_14d", "fwd_ret_exec_14d", "resolved_14d"]], on="open_time", how="inner")
        m_df = pd.merge(m_df, ex_df[["open_time", "qv_30d_strict", "qv_30d_min1", "btc_beta_60d"]], on="open_time", how="left")
        m_df["symbol"] = sym
        m_df["date"] = pd.to_datetime(m_df["open_time"], unit="ms", utc=True).dt.tz_localize(None).dt.floor("D")
        panel_parts.append(m_df)

    full_panel = pd.concat(panel_parts, ignore_index=True).sort_values(["date", "symbol"]).reset_index(drop=True)
    p3_pred = pd.read_parquet(backend_dir / "data/research/BR-005.2/stage2_outputs/policy3_daily_predictions.parquet")
    p3_pred["date"] = pd.to_datetime(p3_pred["date"]).dt.floor("D")

    # Merge exact Stage 2 OOS panel with features
    df = pd.merge(
        p3_pred,
        full_panel[["symbol", "open_time", "qv_30d_strict", "qv_30d_min1", "btc_beta_60d"] + [c for c in FEATURE_COLS if c not in p3_pred.columns]],
        on=["symbol", "open_time"],
        how="inner",
        validate="one_to_one",
    ).sort_values(["date", "symbol"]).reset_index(drop=True)

    # Fold bounds & macro regime weights
    p3_folds_meta = s2_folds["POLICY_3_CONTIGUOUS_RETRAIN"]
    df["fold_index"] = -1
    for fm in p3_folds_meta:
        m = (df["date"] >= pd.Timestamp(fm["test_start"])) & (df["date"] <= pd.Timestamp(fm["test_end"]))
        df.loc[m, "fold_index"] = int(fm["fold_index"])

    breadth_by_date = full_panel.groupby(full_panel["date"].dt.date)["market_breadth_proxy"].mean().to_dict()
    regime_bull = {r.date: bool(r.close >= r.ema50) for r in btc_exec.itertuples(index=False)}
    w_e1 = {dt: (1.0 if fl else 0.0) for dt, fl in regime_bull.items()}
    w_e2 = {
        dt: (1.0 if (fl and breadth_by_date.get(dt, 0.5) >= 0.40) else (0.5 if fl else 0.0))
        for dt, fl in regime_bull.items()
    }
    df["regime_bull"] = [regime_bull.get(d.date(), True) for d in df["date"]]
    dates_880 = [d.date() for d in sorted(df["date"].unique())]

    # -----------------------------------------------------------------------
    # Investigation 1: Simple-Factor Baselines Validity & Missingness Audit
    # -----------------------------------------------------------------------
    df["S1_LowVolRank"] = -df["realized_vol_14d"]
    df["S2_LiquidityRank"] = np.log1p(df["qv_30d_min1"].clip(lower=0.0))
    df["S2_LiquidityStrict30"] = np.log1p(df["qv_30d_strict"].clip(lower=0.0))
    df["S3_StructuralResilience"] = df["dist_from_ath"]
    df["M3_LambdaRank"] = df["score_Model3_LambdaRank"]

    # Check universe & eligibility parity
    missing_counts = {c: int(df[c].isna().sum()) for c in ["M3_LambdaRank", "S1_LowVolRank", "S2_LiquidityRank", "S2_LiquidityStrict30", "S3_StructuralResilience", "btc_beta_60d", "fwd_ret_exec_14d"]}
    inv1_baselines = {}
    fold_ic_rows = []
    for name in ["S1_LowVolRank", "S2_LiquidityRank", "S2_LiquidityStrict30", "S3_StructuralResilience", "M3_LambdaRank"]:
        dm = indep_daily_ic_and_spread(df, name)
        h15 = indep_hac(dm["rank_ic"].values, lag=15)
        no = indep_nonov_stride(dm["rank_ic"].values, horizon=14)
        ci_l, ci_h, _ = indep_moving_boot_ci(dm["rank_ic"].values, block_len=14)
        # Regime breakdown
        reg_stats = {}
        for rl, rf in [("Bull", True), ("Bear", False)]:
            sub_r = df.loc[df["regime_bull"] == rf]
            dm_r = indep_daily_ic_and_spread(sub_r, name)
            dts_r = pd.Series(dm_r["date"]).diff().dt.days.fillna(1).to_numpy()
            seg_r = np.cumsum(dts_r > 1)
            hr = indep_hac(dm_r["rank_ic"].values, lag=14, segment_ids=seg_r)
            reg_stats[rl] = {"n_days": len(dm_r), "mean_ic": hr["mean"], "t_hac_14_seg": hr["t_hac"], "p_hac_14_seg": hr["p_hac"]}

        inv1_baselines[name] = {
            "n_days": len(dm),
            "mean_ic": h15["mean"],
            "t_hac_15": h15["t_hac"],
            "p_hac_15": h15["p_hac"],
            "mbb14_ci95": [ci_l, ci_h],
            "nonov_med_p": no["median_p"],
            "nonov_sig_phases": no["sig_phases_p05"],
            "mean_spread": float(dm["q5_q1_spread"].mean()),
            "regimes": reg_stats,
        }
        for fi in range(10):
            sub_f = df.loc[df["fold_index"] == fi]
            dm_f = indep_daily_ic_and_spread(sub_f, name)
            hf = indep_hac(dm_f["rank_ic"].values, lag=14)
            fold_ic_rows.append({
                "model": name, "fold_index": fi, "n_days": len(dm_f),
                "mean_ic": hf["mean"], "t_hac_14": hf["t_hac"], "mean_spread": float(dm_f["q5_q1_spread"].mean()),
            })

    # Verify dist_from_ath post-2023-09-27 anchor bias check
    legacy_old_coins = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "BALUSDT", "COMPUSDT", "EOSUSDT", "YFIUSDT"]
    ath_check = []
    for sym in legacy_old_coins:
        sub_s = full_panel.loc[full_panel["symbol"] == sym].sort_values("date")
        if sub_s.empty:
            continue
        ath_check.append({
            "symbol": sym,
            "first_date": str(sub_s["date"].iloc[0].date()),
            "max_high_in_sample": float(sub_s["ath_to_date"].iloc[-1]) if "ath_to_date" in sub_s.columns else None,
            "mean_dist_from_ath_oos": float(df.loc[df["symbol"] == sym, "dist_from_ath"].mean()),
        })

    # -----------------------------------------------------------------------
    # Investigation 2: Decomposition, Initialization Sensitivity & Tree Ablation/Permutation
    # -----------------------------------------------------------------------
    df_s = df.sort_values(["symbol", "date"]).copy()
    df_s["p_rank"] = df_s.groupby("date")["M3_LambdaRank"].rank(pct=True, method="average")
    df_s["p_static_full"] = df_s.groupby("symbol")["p_rank"].transform("mean")
    df_s["p_dynamic_full"] = df_s["p_rank"] - df_s["p_static_full"]

    # Default Stage 4 causal
    df_s["p_static_causal_s4"] = df_s.groupby("symbol")["p_rank"].transform(lambda s: s.shift(1).expanding(min_periods=1).mean()).fillna(0.5)
    df_s["p_dynamic_causal_s4"] = df_s["p_rank"] - df_s["p_static_causal_s4"]

    # Rolling trailing baselines (30d, 60d, 90d, 180d) strictly shifted by 1 day
    for w_tr in (30, 60, 90, 180):
        st_w = df_s.groupby("symbol")["p_rank"].transform(lambda s: s.shift(1).rolling(w_tr, min_periods=1).mean()).fillna(0.5)
        df_s[f"p_static_roll{w_tr}"] = st_w
        df_s[f"p_dyn_roll{w_tr}"] = df_s["p_rank"] - st_w

    df_s = df_s.sort_values(["date", "symbol"]).reset_index(drop=True)
    # Check leakage of static full quality into p_dynamic_causal_s4
    corr_dyn_causal_vs_static_full = float(np.corrcoef(df_s["p_dynamic_causal_s4"], df_s["p_static_full"])[0, 1])
    corr_dyn_full_vs_static_full = float(np.corrcoef(df_s["p_dynamic_full"], df_s["p_static_full"])[0, 1])

    # Initialization drop warmup check (exclude first 30d, 60d, 90d, 180d of OOS) & survivor-only constant-asset check
    init_sensitivity = {}
    for drop_d in (0, 30, 60, 90, 180):
        cutoff = pd.Timestamp(dates_880[0]) + pd.Timedelta(days=drop_d)
        sub_d = df_s.loc[df_s["date"] >= cutoff]
        for col in ["p_rank", "p_static_causal_s4", "p_dynamic_causal_s4", "p_dynamic_full"]:
            dm_i = indep_daily_ic_and_spread(sub_d, col)
            hi = indep_hac(dm_i["rank_ic"].values, lag=15)
            init_sensitivity[f"drop_{drop_d}d__{col}"] = {
                "n_days": len(dm_i), "mean_ic": hi["mean"], "t_hac_15": hi["t_hac"], "p_hac_15": hi["p_hac"],
            }
    for w_tr in (30, 60, 90, 180):
        dm_r = indep_daily_ic_and_spread(df_s, f"p_dyn_roll{w_tr}")
        hr = indep_hac(dm_r["rank_ic"].values, lag=15)
        init_sensitivity[f"rolling_{w_tr}d_full880__p_dyn_roll{w_tr}"] = {
            "n_days": len(dm_r), "mean_ic": hr["mean"], "t_hac_15": hr["t_hac"], "p_hac_15": hr["p_hac"],
        }

    # Survivor-only sensitivity (assets present all 880 days)
    sym_cnts = df_s.groupby("symbol").size()
    full_span_syms = set(sym_cnts.loc[sym_cnts == 880].index)
    df_surv = df_s.loc[df_s["symbol"].isin(full_span_syms)].copy()
    survivor_check = {}
    for col in ["p_rank", "p_static_causal_s4", "p_dynamic_causal_s4", "p_dynamic_full"]:
        dm_sv = indep_daily_ic_and_spread(df_surv, col)
        hs = indep_hac(dm_sv["rank_ic"].values, lag=15)
        survivor_check[col] = {"n_syms": len(full_span_syms), "mean_ic": hs["mean"], "t_hac_15": hs["t_hac"], "p_hac_15": hs["p_hac"]}

    # Amihud 14d variance decomposition (between vs within asset)
    amihud_rank = df_s.groupby("date")["amihud_illiquidity_proxy"].rank(pct=True)
    amihud_between = amihud_rank.groupby(df_s["symbol"]).transform("mean")
    amihud_static_var_share = float(np.var(amihud_between) / max(np.var(amihud_rank), 1e-12))

    # True OOS Feature-Group Ablation & Permutation across Policy 3 10 folds
    pit_cache: Dict[date, frozenset] = {}
    elig_mask = np.zeros(len(full_panel), dtype=bool)
    p_dates = full_panel["date"].dt.date.values
    p_syms = full_panel["symbol"].values
    for idx_r, (dt_py, sym) in enumerate(zip(p_dates, p_syms)):
        es = pit_cache.get(dt_py)
        if es is None:
            sub_p = pit_df.loc[pit_df["has_local_raw"].astype(bool)]
            es = frozenset(
                r.symbol for r in sub_p.itertuples(index=False)
                if dt_py >= pd.Timestamp(r.listed_date).date()
                and (pd.isna(r.delisted_date) or dt_py <= pd.Timestamp(r.delisted_date).date())
            )
            pit_cache[dt_py] = es
        elig_mask[idx_r] = sym in es

    elig_panel = full_panel.loc[elig_mask].copy()
    train_panel = elig_panel.loc[elig_panel["fwd_ret_14d"].notna() & elig_panel["resolved_14d"].astype(bool)].copy()

    def _run_ablated_policy3(drop_cols: Sequence[str], keep_only_cols: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        cols_use = list(keep_only_cols) if keep_only_cols is not None else [c for c in FEATURE_COLS if c not in drop_cols]
        preds_all = []
        for fm in p3_folds_meta:
            t0, t1 = pd.Timestamp(fm["train_start"]), pd.Timestamp(fm["train_end"])
            s0, s1 = pd.Timestamp(fm["test_start"]), pd.Timestamp(fm["test_end"])
            tr = train_panel.loc[(train_panel["date"] >= t0) & (train_panel["date"] <= t1)].sort_values(["date", "symbol"]).copy()
            te = elig_panel.loc[(elig_panel["date"] >= s0) & (elig_panel["date"] <= s1)].sort_values(["date", "symbol"]).copy()
            grps = tr.groupby("date", sort=False).size().values
            y_rk = tr.groupby("date", sort=False)["fwd_ret_14d"].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=[0, 1, 2, 3, 4]).astype(int)).values
            mdl = LGBMRanker(
                objective="lambdarank", n_estimators=100, max_depth=3, num_leaves=7, learning_rate=0.03,
                subsample=0.8, colsample_bytree=0.8, min_child_samples=30, reg_alpha=0.5, reg_lambda=1.0, random_state=42, verbose=-1,
            )
            mdl.fit(tr[cols_use].fillna(0.0).values, y_rk, group=grps)
            te["pred"] = mdl.predict(te[cols_use].fillna(0.0).values)
            preds_all.append(te[["date", "symbol", "fwd_ret_exec_14d", "pred"]])
        p_df = pd.concat(preds_all, ignore_index=True)
        dm_a = indep_daily_ic_and_spread(p_df, "pred")
        ha = indep_hac(dm_a["rank_ic"].values, lag=15)
        no = indep_nonov_stride(dm_a["rank_ic"].values, horizon=14)
        return {"n_features": len(cols_use), "mean_ic": ha["mean"], "t_hac_15": ha["t_hac"], "p_hac_15": ha["p_hac"], "nonov_med_p": no["median_p"], "mean_spread": float(dm_a["q5_q1_spread"].mean())}

    ablation_diagnostics = {
        "Baseline_All45": _run_ablated_policy3([]),
        "Drop_Amihud_Only44": _run_ablated_policy3(["amihud_illiquidity_proxy"]),
        "Drop_SlowStructuralGroup_37": _run_ablated_policy3(FEATURE_GROUPS_STAGE4["slow_structural_and_liquidity"]),
        "Drop_MediumTrendVolGroup_29": _run_ablated_policy3(FEATURE_GROUPS_STAGE4["medium_trend_and_volatility"]),
        "Drop_ShortTermGroup_24": _run_ablated_policy3(FEATURE_GROUPS_STAGE4["short_term_dynamic_and_rel_strength"]),
        "Only_SlowStructuralGroup_8": _run_ablated_policy3([], keep_only_cols=FEATURE_GROUPS_STAGE4["slow_structural_and_liquidity"]),
        "Only_ShortTermGroup_21": _run_ablated_policy3([], keep_only_cols=FEATURE_GROUPS_STAGE4["short_term_dynamic_and_rel_strength"]),
    }

    # OOS Test-time feature-group permutation (fitting exact 45-feature model once, permuting each group across assets within test dates across 5 seeds)
    rng_perm = np.random.default_rng(42)
    test_perm_drops: Dict[str, List[float]] = {k: [] for k in FEATURE_GROUPS_STAGE4}
    fitted_boosters = []
    fold_test_dfs = []
    for fm in p3_folds_meta:
        t0, t1 = pd.Timestamp(fm["train_start"]), pd.Timestamp(fm["train_end"])
        s0, s1 = pd.Timestamp(fm["test_start"]), pd.Timestamp(fm["test_end"])
        tr = train_panel.loc[(train_panel["date"] >= t0) & (train_panel["date"] <= t1)].sort_values(["date", "symbol"]).copy()
        te = elig_panel.loc[(elig_panel["date"] >= s0) & (elig_panel["date"] <= s1)].sort_values(["date", "symbol"]).copy()
        grps = tr.groupby("date", sort=False).size().values
        y_rk = tr.groupby("date", sort=False)["fwd_ret_14d"].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=[0, 1, 2, 3, 4]).astype(int)).values
        mdl = LGBMRanker(
            objective="lambdarank", n_estimators=100, max_depth=3, num_leaves=7, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=30, reg_alpha=0.5, reg_lambda=1.0, random_state=42, verbose=-1,
        )
        mdl.fit(tr[FEATURE_COLS].fillna(0.0).values, y_rk, group=grps)
        fitted_boosters.append(mdl)
        fold_test_dfs.append(te)

    for grp_name, grp_cols in FEATURE_GROUPS_STAGE4.items():
        for _ in range(5):
            parts = []
            for mdl, te in zip(fitted_boosters, fold_test_dfs):
                te_p = te.copy()
                # Permute group columns jointly within each date to break group cross-sectional info
                for _, idx_d in te_p.groupby("date", sort=False).indices.items():
                    perm_i = rng_perm.permutation(idx_d)
                    te_p.iloc[idx_d, te_p.columns.get_indexer(grp_cols)] = te_p.iloc[perm_i, te_p.columns.get_indexer(grp_cols)].values
                te_p["pred"] = mdl.predict(te_p[FEATURE_COLS].fillna(0.0).values)
                parts.append(te_p[["date", "symbol", "fwd_ret_exec_14d", "pred"]])
            dm_p = indep_daily_ic_and_spread(pd.concat(parts, ignore_index=True), "pred")
            test_perm_drops[grp_name].append(float(dm_p["rank_ic"].mean()))

    perm_importance_oos = {
        grp_name: {
            "base_ic": ablation_diagnostics["Baseline_All45"]["mean_ic"],
            "mean_ic_when_permuted": float(np.mean(vals)),
            "ic_drop": float(ablation_diagnostics["Baseline_All45"]["mean_ic"] - np.mean(vals)),
        }
        for grp_name, vals in test_perm_drops.items()
    }

    # -----------------------------------------------------------------------
    # Investigation 3: Incremental Predictive Information & Causality Checks
    # -----------------------------------------------------------------------
    df_s["log_qv_30d"] = np.log1p(df_s["qv_30d_min1"].clip(lower=0.0))
    df_s["orth_full4"], r2_full4 = indep_residualize_daily(df_s, "p_rank", ["btc_beta_60d", "log_qv_30d", "realized_vol_14d", "dist_from_ath"])
    df_s["orth_dyn_vs_s123"], r2_dyn_s123 = indep_residualize_daily(df_s, "p_dynamic_causal_s4", ["S1_LowVolRank", "S2_LiquidityRank", "S3_StructuralResilience"])
    df_s["orth_dyn_vs_s123_beta"], r2_dyn_s123b = indep_residualize_daily(df_s, "p_dynamic_causal_s4", ["S1_LowVolRank", "S2_LiquidityRank", "S3_StructuralResilience", "btc_beta_60d"])
    df_s["orth_full_vs_s123_beta"], r2_full_s123b = indep_residualize_daily(df_s, "p_rank", ["S1_LowVolRank", "S2_LiquidityRank", "S3_StructuralResilience", "btc_beta_60d"])

    # Residualization future-perturbation causality verification (corrupt all days > 2025-01-01)
    cut_causality = pd.Timestamp("2025-01-01")
    df_corrupt = df_s.copy()
    m_fut = df_corrupt["date"] > cut_causality
    df_corrupt.loc[m_fut, ["p_rank", "btc_beta_60d", "log_qv_30d", "realized_vol_14d", "dist_from_ath"]] *= -10.0
    orth_corrupt, _ = indep_residualize_daily(df_corrupt, "p_rank", ["btc_beta_60d", "log_qv_30d", "realized_vol_14d", "dist_from_ath"])
    m_pre = (df_s["date"] <= cut_causality).to_numpy()
    resid_max_future_delta = float(np.max(np.abs(df_s["orth_full4"].to_numpy()[m_pre] - orth_corrupt[m_pre])))

    # Cross-sectional dependence diagnostic: pairwise 1D return correlation inside Q5 (M3 & S3) vs EW
    r1_piv = full_panel.merge(
        pd.DataFrame({"symbol": full_panel["symbol"], "open_time": full_panel["open_time"]}), on=["symbol", "open_time"]
    )
    # Use Stage 2 OOS dates 1D returns directly from bars_map
    r1_rows = {}
    for sym, dmap in bars_map.items():
        s_ser = pd.Series({dt: val[1] for dt, val in dmap.items()}).sort_index().pct_change()
        r1_rows[sym] = s_ser
    r1_mat = pd.DataFrame(r1_rows).loc[dates_880]
    corr_mat = r1_mat.corr(min_periods=60).to_numpy()
    tri = corr_mat[np.triu_indices_from(corr_mat, k=1)]
    mean_pairwise_corr_all = float(np.nanmean(tri))

    # Effective independent sample size of Q5 vs universe given pairwise correlation rho: N_eff = N / (1 + (N - 1)*rho)
    avg_n_cs = float(df_s.groupby("date").size().mean())
    n_eff_cs = avg_n_cs / (1.0 + max(avg_n_cs - 1.0, 0.0) * max(mean_pairwise_corr_all, 0.0))

    inv3_results = {
        "r2_full4": r2_full4,
        "r2_dyn_vs_s123": r2_dyn_s123,
        "r2_dyn_vs_s123_beta": r2_dyn_s123b,
        "r2_full_vs_s123_beta": r2_full_s123b,
        "residualization_future_perturbation_max_delta": resid_max_future_delta,
        "residualization_strictly_causal": bool(resid_max_future_delta < 1e-12),
        "signals": {},
        "fama_macbeth_dyn_vs_s123_beta": indep_fama_macbeth(df_s, "fwd_ret_exec_14d", ["p_dynamic_causal_s4", "S1_LowVolRank", "S2_LiquidityRank", "S3_StructuralResilience", "btc_beta_60d"]),
        "fama_macbeth_rank_vs_s123_beta": indep_fama_macbeth(df_s, "fwd_ret_exec_14d", ["p_rank", "S1_LowVolRank", "S2_LiquidityRank", "S3_StructuralResilience", "btc_beta_60d"]),
    }
    for col in ["orth_full4", "orth_dyn_vs_s123", "orth_dyn_vs_s123_beta", "orth_full_vs_s123_beta"]:
        dm_o = indep_daily_ic_and_spread(df_s, col)
        ho = indep_hac(dm_o["rank_ic"].values, lag=15)
        no = indep_nonov_stride(dm_o["rank_ic"].values, horizon=14)
        inv3_results["signals"][col] = {
            "mean_ic": ho["mean"], "t_hac_15": ho["t_hac"], "p_hac_15": ho["p_hac"],
            "nonov_med_p": no["median_p"], "mean_spread": float(dm_o["q5_q1_spread"].mean()),
        }

    # -----------------------------------------------------------------------
    # Investigation 4: Market Regime Analysis (Bull 429d vs Bear 451d)
    # -----------------------------------------------------------------------
    inv4_regimes = {}
    for reg_lbl, flg in [("Bull", True), ("Bear", False)]:
        sub_r = df_s.loc[df_s["regime_bull"] == flg]
        dts_u = sorted(sub_r["date"].unique())
        seg_map = dict(zip(dts_u, np.cumsum(pd.Series(dts_u).diff().dt.days.fillna(1).to_numpy() > 1)))
        res_r = {}
        for col in ["p_rank", "p_static_causal_s4", "p_dynamic_causal_s4", "p_dynamic_full", "orth_dyn_vs_s123", "S1_LowVolRank", "S2_LiquidityRank", "S3_StructuralResilience"]:
            dm_r = indep_daily_ic_and_spread(sub_r, col)
            sg = [seg_map[pd.Timestamp(d)] for d in dm_r["date"]]
            hr = indep_hac(dm_r["rank_ic"].values, lag=14, segment_ids=sg)
            res_r[col] = {"n_days": len(dm_r), "mean_ic": hr["mean"], "t_hac_14_seg": hr["t_hac"], "p_hac_14_seg": hr["p_hac"], "mean_spread": float(dm_r["q5_q1_spread"].mean())}
        inv4_regimes[reg_lbl] = {"n_days": len(dts_u), "n_episodes": int(max(seg_map.values()) + 1), "signals": res_r}

    # -----------------------------------------------------------------------
    # Investigation 5: Structural-Resilience (S3) Independent Portfolio Audit & Stress
    # -----------------------------------------------------------------------
    def _scores_dict(col: str) -> Dict[date, Dict[str, float]]:
        return {dt.date(): dict(zip(g["symbol"].values, g[col].values)) for dt, g in df_s.groupby("date", sort=True)}

    sc_s3 = _scores_dict("S3_StructuralResilience")
    sc_m3 = _scores_dict("p_rank")
    sc_s2 = _scores_dict("S2_LiquidityRank")
    sc_dyn = _scores_dict("p_dynamic_causal_s4")
    ones_880 = {dt: 1.0 for dt in dates_880}
    zeros_880 = {dt: 0.0 for dt in dates_880}
    w_e2_880 = {dt: w_e2.get(dt, 0.0) for dt in dates_880}

    qv_sub = df_s[["symbol", "date", "qv_30d_min1"]].copy()
    qv_sub["py_date"] = qv_sub["date"].dt.date
    slip_mod, slip_sev = {}, {}
    liq_top60 = {}
    for dt_py, grp in qv_sub.groupby("py_date"):
        q25, q50, q75 = np.nanpercentile(grp["qv_30d_min1"].values, [25, 50, 75])
        c40 = np.nanpercentile(grp["qv_30d_min1"].values, 40)
        liq_top60[dt_py] = set(grp.loc[grp["qv_30d_min1"] >= c40, "symbol"].values)
        for s, qv in zip(grp["symbol"].values, grp["qv_30d_min1"].values):
            if qv < q25:
                slip_mod[(s, dt_py)], slip_sev[(s, dt_py)] = 0.0050, 0.0100
            elif qv < q50:
                slip_mod[(s, dt_py)], slip_sev[(s, dt_py)] = 0.0025, 0.0050
            elif qv < q75:
                slip_mod[(s, dt_py)], slip_sev[(s, dt_py)] = 0.0010, 0.0020
            else:
                slip_mod[(s, dt_py)], slip_sev[(s, dt_py)] = 0.0000, 0.0005

    port_runs = {
        "S3_Resilience_Q5_E2": indep_simulate_14tranche(bars_map, pit_df, dates_880, sc_s3, w_e2_880, "Q5", 14, 0.0020),
        "S3_Resilience_Q5_Unhedged": indep_simulate_14tranche(bars_map, pit_df, dates_880, sc_s3, ones_880, "Q5", 14, 0.0020),
        "S3_Resilience_Q5_E2_30bps": indep_simulate_14tranche(bars_map, pit_df, dates_880, sc_s3, w_e2_880, "Q5", 14, 0.0030),
        "S3_Resilience_Q5_E2_50bps": indep_simulate_14tranche(bars_map, pit_df, dates_880, sc_s3, w_e2_880, "Q5", 14, 0.0050),
        "S3_Resilience_Q5_E2_ModSlip": indep_simulate_14tranche(bars_map, pit_df, dates_880, sc_s3, w_e2_880, "Q5", 14, 0.0020, slip_mod),
        "S3_Resilience_Q5_E2_SevSlip": indep_simulate_14tranche(bars_map, pit_df, dates_880, sc_s3, w_e2_880, "Q5", 14, 0.0020, slip_sev),
        "S3_Resilience_DropBot40Liq_E2": indep_simulate_14tranche(bars_map, pit_df, dates_880, sc_s3, w_e2_880, "Q5", 14, 0.0020, allowed_by_date=liq_top60),
        "M3_Full_Q5_E2": indep_simulate_14tranche(bars_map, pit_df, dates_880, sc_m3, w_e2_880, "Q5", 14, 0.0020),
        "M3_DynamicCausal_Q5_E2": indep_simulate_14tranche(bars_map, pit_df, dates_880, sc_dyn, w_e2_880, "Q5", 14, 0.0020),
        "S2_Liquidity_Q5_E2": indep_simulate_14tranche(bars_map, pit_df, dates_880, sc_s2, w_e2_880, "Q5", 14, 0.0020),
        "Bench_EW_14Tranche": indep_simulate_14tranche(bars_map, pit_df, dates_880, None, ones_880, "EW", 14, 0.0020),
        "Bench_EW_Matched_E2": indep_simulate_14tranche(bars_map, pit_df, dates_880, None, w_e2_880, "EW", 14, 0.0020),
        "Bench_BTC_BuyHold": indep_simulate_14tranche(bars_map, pit_df, dates_880, None, ones_880, "BTC", 1, 0.0020),
        "Bench_BTC_Matched_E2": indep_simulate_14tranche(bars_map, pit_df, dates_880, None, w_e2_880, "BTC", 14, 0.0020),
        "Bench_BTC_ETH_Matched_E2": indep_simulate_14tranche(bars_map, pit_df, dates_880, None, w_e2_880, "EW", 14, 0.0020, allowed_by_date={dt: {"BTCUSDT", "ETHUSDT"} for dt in dates_880}),
        "Bench_Cash": indep_simulate_14tranche(bars_map, pit_df, dates_880, None, zeros_880, "EW", 1, 0.0020),
    }

    s3_pairs = {}
    for b_key in ["Bench_EW_14Tranche", "Bench_EW_Matched_E2", "Bench_BTC_BuyHold", "Bench_BTC_Matched_E2", "Bench_BTC_ETH_Matched_E2", "Bench_Cash", "M3_Full_Q5_E2"]:
        diff = port_runs["S3_Resilience_Q5_E2"]["daily_returns"] - port_runs[b_key]["daily_returns"]
        h14 = indep_hac(diff, lag=14)
        lo_b, hi_b, p_mb = indep_moving_boot_ci(diff, block_len=14)
        s3_pairs[f"S3_E2__vs__{b_key}"] = {
            "cum_spread_pp": float((port_runs["S3_Resilience_Q5_E2"]["cum_return_net"] - port_runs[b_key]["cum_return_net"]) * 100.0),
            "mean_diff_bps_d": float(h14["mean"] * 10000.0),
            "t_hac_14": h14["t_hac"],
            "p_hac_14": h14["p_hac"],
            "mbb14_p": p_mb,
        }

    # -----------------------------------------------------------------------
    # Investigation 6: Combined Stage 3 + Stage 4 Multiple-Testing Audit
    # -----------------------------------------------------------------------
    # Signal universe (18 Stage 3 model x horizon + 13 Stage 4 components/simple/controlled signals = 31)
    s3_ic_tbl = stage3_raw["multiple_testing"]["ic_family_18"]
    combined_ic_tests = [
        {"family": "Stage3", "name": f"{r['horizon']}_{r['model']}", "mean_ic": r["mean_rank_ic"], "p_raw": r["p_hac_two_sided"]}
        for r in s3_ic_tbl
    ]
    s4_extra_signals = [
        ("Stage4_Decomp", "M3_Static_Causal", stage4_raw["q1_tree_and_static_dynamic_decomposition"]["component_signal_metrics"]["M3_Static_Causal"]["mean_rank_ic"], stage4_raw["q1_tree_and_static_dynamic_decomposition"]["component_signal_metrics"]["M3_Static_Causal"]["p_hac_15_ic"]),
        ("Stage4_Decomp", "M3_Dynamic_Causal", stage4_raw["q1_tree_and_static_dynamic_decomposition"]["component_signal_metrics"]["M3_Dynamic_Causal"]["mean_rank_ic"], stage4_raw["q1_tree_and_static_dynamic_decomposition"]["component_signal_metrics"]["M3_Dynamic_Causal"]["p_hac_15_ic"]),
        ("Stage4_Decomp", "M3_Dynamic_FullSample_Diag", stage4_raw["q1_tree_and_static_dynamic_decomposition"]["component_signal_metrics"]["M3_Dynamic_FullSample"]["mean_rank_ic"], stage4_raw["q1_tree_and_static_dynamic_decomposition"]["component_signal_metrics"]["M3_Dynamic_FullSample"]["p_hac_15_ic"]),
        ("Stage4_Simple", "S1_LowVolRank", inv1_baselines["S1_LowVolRank"]["mean_ic"], inv1_baselines["S1_LowVolRank"]["p_hac_15"]),
        ("Stage4_Simple", "S2_LiquidityRank", inv1_baselines["S2_LiquidityRank"]["mean_ic"], inv1_baselines["S2_LiquidityRank"]["p_hac_15"]),
        ("Stage4_Simple", "S3_StructuralResilience", inv1_baselines["S3_StructuralResilience"]["mean_ic"], inv1_baselines["S3_StructuralResilience"]["p_hac_15"]),
        ("Stage4_Simple", "S5_RiskAdjMomentum", stage4_raw["q2_simple_non_ml_baselines"]["S5_RiskAdjMomentum"]["mean_rank_ic"], stage4_raw["q2_simple_non_ml_baselines"]["S5_RiskAdjMomentum"]["p_hac_15_ic"]),
        ("Stage4_Ctrl", "M3_Orth_BTCBeta", stage4_raw["q3_factor_controls_and_fama_macbeth"]["controlled_signal_metrics"]["M3_Orth_BTCBeta"]["mean_rank_ic"], stage4_raw["q3_factor_controls_and_fama_macbeth"]["controlled_signal_metrics"]["M3_Orth_BTCBeta"]["p_hac_15_ic"]),
        ("Stage4_Ctrl", "M3_Orth_FullChars", inv3_results["signals"]["orth_full4"]["mean_ic"], inv3_results["signals"]["orth_full4"]["p_hac_15"]),
        ("Stage4_Ctrl", "M3_Dynamic_Orth_S123", inv3_results["signals"]["orth_dyn_vs_s123"]["mean_ic"], inv3_results["signals"]["orth_dyn_vs_s123"]["p_hac_15"]),
        ("Stage4_Ctrl", "M3_Dynamic_Orth_S123_Beta", inv3_results["signals"]["orth_dyn_vs_s123_beta"]["mean_ic"], inv3_results["signals"]["orth_dyn_vs_s123_beta"]["p_hac_15"]),
        ("Stage4_Ctrl", "M3_AltcoinsOnly", stage4_raw["q3_factor_controls_and_fama_macbeth"]["controlled_signal_metrics"]["M3_AltcoinsOnly_NoBTCETH"]["mean_rank_ic"], stage4_raw["q3_factor_controls_and_fama_macbeth"]["controlled_signal_metrics"]["M3_AltcoinsOnly_NoBTCETH"]["p_hac_15_ic"]),
        ("Stage4_Ctrl", "M3_Dynamic_AltcoinsOnly", stage4_raw["q3_factor_controls_and_fama_macbeth"]["controlled_signal_metrics"]["M3_Dynamic_AltcoinsOnly"]["mean_rank_ic"], stage4_raw["q3_factor_controls_and_fama_macbeth"]["controlled_signal_metrics"]["M3_Dynamic_AltcoinsOnly"]["p_hac_15_ic"]),
    ]
    for fam, nm, ic_v, p_v in s4_extra_signals:
        combined_ic_tests.append({"family": fam, "name": nm, "mean_ic": ic_v, "p_raw": p_v})

    q_bh_31 = indep_bh_fdr([x["p_raw"] for x in combined_ic_tests])
    q_holm_31 = indep_holm([x["p_raw"] for x in combined_ic_tests])
    for row, qb, qh in zip(combined_ic_tests, q_bh_31, q_holm_31):
        row["q_bh_31"] = qb
        row["p_holm_31"] = qh

    # Portfolio DSR & SPA for S3_Resilience_Q5_E2 in expanded M=50 trial count
    emp_var_s3 = float(stage3_raw["multiple_testing"]["empirical_sharpe_variance_daily"])
    dsr_audit = {}
    for pk in ["S3_Resilience_Q5_E2", "S3_Resilience_Q5_Unhedged", "M3_Full_Q5_E2", "M3_DynamicCausal_Q5_E2", "Bench_BTC_Matched_E2", "Bench_BTC_ETH_Matched_E2"]:
        rets_p = port_runs[pk]["daily_returns"]
        dsr_audit[pk] = {
            "dsr_50_emp_var": indep_dsr(rets_p, 50, var_sr_daily=emp_var_s3),
            "dsr_50_indep_var": indep_dsr(rets_p, 50, var_sr_daily=None),
        }

    spa_s3_family = {
        "vs_Cash": indep_spa(
            np.column_stack([port_runs[k]["daily_returns"] for k in ["S3_Resilience_Q5_E2", "S3_Resilience_Q5_Unhedged", "M3_Full_Q5_E2", "M3_DynamicCausal_Q5_E2", "S2_Liquidity_Q5_E2"]]),
            ["S3_E2", "S3_Unhedged", "M3_E2", "M3_Dyn_E2", "S2_E2"],
        ),
        "vs_BTC_Matched_E2": indep_spa(
            np.column_stack([port_runs[k]["daily_returns"] - port_runs["Bench_BTC_Matched_E2"]["daily_returns"] for k in ["S3_Resilience_Q5_E2", "M3_Full_Q5_E2", "M3_DynamicCausal_Q5_E2", "S2_Liquidity_Q5_E2"]]),
            ["S3_E2", "M3_E2", "M3_Dyn_E2", "S2_E2"],
        ),
        "vs_BTC_BuyHold": indep_spa(
            np.column_stack([port_runs[k]["daily_returns"] - port_runs["Bench_BTC_BuyHold"]["daily_returns"] for k in ["S3_Resilience_Q5_E2", "S3_Resilience_Q5_Unhedged", "M3_Full_Q5_E2", "M3_DynamicCausal_Q5_E2"]]),
            ["S3_E2", "S3_Unhedged", "M3_E2", "M3_Dyn_E2"],
        ),
    }

    # Export fold-level comparison CSV, feature decomposition diagnostics & benchmark/stress CSV
    pd.DataFrame(fold_ic_rows).to_csv(out_dir / "indep_fold_level_ic_comparisons.csv", index=False)
    pd.DataFrame([
        {k: v for k, v in pr.items() if k not in ("daily_returns", "daily_curve")} | {"strategy": pk}
        for pk, pr in port_runs.items()
    ]).to_csv(out_dir / "indep_portfolio_and_stress_table.csv", index=False)
    pd.DataFrame(combined_ic_tests).to_csv(out_dir / "indep_multiple_testing_ic_31.csv", index=False)
    with open(out_dir / "feature_decomposition_diagnostics.json", "w", encoding="utf-8") as f_dec:
        json.dump({
            "corr_dyn_causal_vs_static_full": corr_dyn_causal_vs_static_full,
            "corr_dyn_full_vs_static_full": corr_dyn_full_vs_static_full,
            "amihud_14d_static_variance_share": amihud_static_var_share,
            "mean_pairwise_1d_corr": mean_pairwise_corr_all,
            "avg_cross_section_n": avg_n_cs,
            "effective_cross_section_n": n_eff_cs,
            "initialization_and_rolling_sensitivity": init_sensitivity,
            "survivor_85_vs_pit_sensitivity": survivor_check,
            "oos_feature_group_ablation": ablation_diagnostics,
            "oos_feature_group_permutation": perm_importance_oos,
        }, f_dec, indent=2, default=_json_default)

    # Check exact numerical parity against Stage 4 reported values
    parity_checks = {
        "S1_LowVolRank_IC_diff": abs(inv1_baselines["S1_LowVolRank"]["mean_ic"] - stage4_raw["q2_simple_non_ml_baselines"]["S1_LowVolRank"]["mean_rank_ic"]),
        "S2_LiquidityRank_IC_diff": abs(inv1_baselines["S2_LiquidityRank"]["mean_ic"] - stage4_raw["q2_simple_non_ml_baselines"]["S2_LiquidityRank"]["mean_rank_ic"]),
        "S3_StructuralResilience_IC_diff": abs(inv1_baselines["S3_StructuralResilience"]["mean_ic"] - stage4_raw["q2_simple_non_ml_baselines"]["S3_StructuralResilience"]["mean_rank_ic"]),
        "M3_LambdaRank_IC_diff": abs(inv1_baselines["M3_LambdaRank"]["mean_ic"] - stage4_raw["q1_tree_and_static_dynamic_decomposition"]["component_signal_metrics"]["M3_Full_Rank"]["mean_rank_ic"]),
        "M3_Orth_FullChars_IC_diff": abs(inv3_results["signals"]["orth_full4"]["mean_ic"] - stage4_raw["q3_factor_controls_and_fama_macbeth"]["controlled_signal_metrics"]["M3_Orth_FullChars"]["mean_rank_ic"]),
        "Bull_Dynamic_IC_diff": abs(inv4_regimes["Bull"]["signals"]["p_dynamic_causal_s4"]["mean_ic"] - stage4_raw["q4_regime_conditioned_diagnostics"]["Bull"]["component_ics"]["p_dynamic_causal"]["mean_ic"]),
        "Bear_Dynamic_IC_diff": abs(inv4_regimes["Bear"]["signals"]["p_dynamic_causal_s4"]["mean_ic"] - stage4_raw["q4_regime_conditioned_diagnostics"]["Bear"]["component_ics"]["p_dynamic_causal"]["mean_ic"]),
        "S3_E2_NetRet_diff": abs(port_runs["S3_Resilience_Q5_E2"]["cum_return_net"] - stage4_raw["q5_portfolio_comparisons_and_timing"]["portfolio_summaries"]["S3_Resilience_Q5_E2"]["cum_return_net"]),
        "S3_E2_Sharpe_diff": abs(port_runs["S3_Resilience_Q5_E2"]["sharpe_net"] - stage4_raw["q5_portfolio_comparisons_and_timing"]["portfolio_summaries"]["S3_Resilience_Q5_E2"]["sharpe_net"]),
        "S3_E2_MaxDD_diff": abs(port_runs["S3_Resilience_Q5_E2"]["max_dd_net"] - stage4_raw["q5_portfolio_comparisons_and_timing"]["portfolio_summaries"]["S3_Resilience_Q5_E2"]["max_drawdown_net"]),
    }

    # Verify zero mutation of Stages 1..4
    post_hashes = {k: _sha256_file(backend_dir / k) for k in s4_manifest}
    upstream_intact = (post_hashes == s4_manifest)

    payload = {
        "review_id": "BR-005.2-STAGE4-INDEPENDENT-REVIEW",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "governance": "Strictly RESEARCH_ONLY (Read-only independent audit)",
        "upstream_stages_1_to_4_intact": upstream_intact,
        "exact_numerical_parity_checks": parity_checks,
        "investigation_1_baselines": {
            "missing_counts_in_880d": missing_counts,
            "min_history_bars_in_880d": int(df["history_bars"].min()),
            "baseline_summaries": inv1_baselines,
            "fold_ic_table": fold_ic_rows,
            "dist_from_ath_post2023_anchor_check": ath_check,
        },
        "investigation_2_decomposition": {
            "corr_dyn_causal_vs_static_full": corr_dyn_causal_vs_static_full,
            "corr_dyn_full_vs_static_full": corr_dyn_full_vs_static_full,
            "amihud_14d_static_variance_share": amihud_static_var_share,
            "initialization_and_rolling_sensitivity": init_sensitivity,
            "survivor_85_vs_pit_sensitivity": survivor_check,
            "oos_feature_group_ablation": ablation_diagnostics,
            "oos_feature_group_permutation": perm_importance_oos,
        },
        "investigation_3_incremental_info": inv3_results,
        "investigation_4_regimes": inv4_regimes,
        "investigation_5_s3_portfolio_audit": {
            "portfolio_metrics": {k: {mk: mv for mk, mv in pr.items() if mk not in ("daily_returns", "daily_curve")} for k, pr in port_runs.items()},
            "paired_s3_e2_comparisons": s3_pairs,
        },
        "investigation_6_statistical_validity": {
            "cross_sectional_dependence": {
                "mean_pairwise_1d_corr": mean_pairwise_corr_all,
                "avg_cross_section_n": avg_n_cs,
                "effective_cross_section_n": n_eff_cs,
            },
            "combined_ic_multiple_testing_31": combined_ic_tests,
            "expanded_dsr_50": dsr_audit,
            "spa_s3_family": spa_s3_family,
        },
    }

    raw_out = backend_dir / "stage4_independent_review_raw.json"
    with open(raw_out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=_json_default)
    return payload


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    run_independent_stage4_review(root)
