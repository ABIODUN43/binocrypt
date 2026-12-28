"""
BR-005.2 Stage 4: Predictive Signal Decomposition, Factor Controls & Attribution Utilities
==========================================================================================
Pure, strictly causal utilities for decomposing LambdaRank predictions into static asset
preference vs dynamic signals, orthogonalizing against BTC beta/liquidity/volatility
characteristics, Fama-MacBeth regressions, factor-alpha regressions, and simple
non-ML benchmark generation.

Preserves Stage 1, Stage 2, and Stage 3 code/artifacts untouched.
Governance: Strictly RESEARCH_ONLY.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from app.research.br005_2.stats_validation_v2 import (
    compute_nonoverlapping_stride_inference,
    compute_segment_hac_stats,
)


def compute_rolling_btc_betas(
    exec_bars_by_sym: Dict[str, pd.DataFrame],
    window: int = 60,
    min_periods: int = 20,
) -> pd.DataFrame:
    """
    Computes strictly causal trailing `window`-day daily-return BTC beta and
    1-day close-to-close return per `(symbol, open_time)` using only bars `<= t`.
    """
    btc_df = exec_bars_by_sym["BTCUSDT"][["open_time", "close"]].sort_values("open_time").copy()
    btc_df["btc_ret_1d"] = btc_df["close"].pct_change()
    btc_var = btc_df["btc_ret_1d"].rolling(window, min_periods=min_periods).var(ddof=1)
    btc_df["btc_var"] = btc_var
    btc_map = btc_df.set_index("open_time")[["btc_ret_1d", "btc_var"]]

    rows: List[pd.DataFrame] = []
    for sym, df in sorted(exec_bars_by_sym.items()):
        sub = df[["open_time", "close", "quote_volume"]].sort_values("open_time").copy()
        sub["ret_1d"] = sub["close"].pct_change()
        sub["qv_30d_med"] = sub["quote_volume"].rolling(30, min_periods=1).median()
        sub = sub.join(btc_map, on="open_time", how="left")

        if sym == "BTCUSDT":
            sub["btc_beta_60d"] = 1.0
        else:
            cov = sub["ret_1d"].rolling(window, min_periods=min_periods).cov(sub["btc_ret_1d"])
            beta = cov / sub["btc_var"].replace(0.0, np.nan)
            sub["btc_beta_60d"] = beta.clip(-3.0, 5.0).fillna(1.0)

        sub["symbol"] = sym
        rows.append(sub[["symbol", "open_time", "ret_1d", "qv_30d_med", "btc_beta_60d"]])

    return pd.concat(rows, ignore_index=True)


def compute_static_dynamic_decomposition(
    df: pd.DataFrame,
    score_col: str = "score_Model3_LambdaRank",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Converts `score_col` per date into normalized cross-sectional percentile ranks `p_rank`
    in `[0, 1]` and decomposes them cleanly into:
      - `p_static_causal`: strictly prior-history per-asset expanding mean rank (`shift(1)`)
      - `p_dynamic_causal`: `p_rank - p_static_causal` (exact additive time-varying residual)
      - `p_static_full`: descriptive full-sample per-asset mean rank across the OOS window
      - `p_dynamic_full`: `p_rank - p_static_full` (exact full-sample orthogonal within-asset residual)
    """
    out = df.sort_values(["symbol", "date"]).copy()
    # Within-date cross-sectional percentile rank in [0, 1]
    out["p_rank"] = out.groupby("date")[score_col].rank(pct=True, method="average")

    # Strictly causal expanding mean excluding day t (`shift(1)`)
    out["p_static_causal"] = (
        out.groupby("symbol")["p_rank"]
        .transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
        .fillna(0.5)
    )
    out["p_dynamic_causal"] = out["p_rank"] - out["p_static_causal"]

    # Descriptive full-sample fixed-effect variance decomposition
    out["p_static_full"] = out.groupby("symbol")["p_rank"].transform("mean")
    out["p_dynamic_full"] = out["p_rank"] - out["p_static_full"]

    total_var = float(np.var(out["p_rank"].values))
    between_var = float(np.var(out["p_static_full"].values))
    within_var = float(np.var(out["p_dynamic_full"].values))
    r2_between = between_var / total_var if total_var > 1e-12 else 0.0

    # Score persistence across lags 1d, 7d, 14d, 30d per symbol
    corrs = {}
    for lag in (1, 7, 14, 30):
        shifted = out.groupby("symbol")["p_rank"].shift(lag)
        valid = out["p_rank"].notna() & shifted.notna()
        if int(valid.sum()) >= 3:
            corrs[f"lag_{lag}d"] = float(np.corrcoef(out.loc[valid, "p_rank"], shifted.loc[valid])[0, 1])
        else:
            corrs[f"lag_{lag}d"] = 0.0

    sym_means = (
        out.groupby("symbol")
        .agg(mean_p_rank=("p_rank", "mean"), n_days=("p_rank", "size"), q5_freq=("p_rank", lambda s: float(np.mean(s >= 0.80))))
        .sort_values("mean_p_rank", ascending=False)
        .reset_index()
    )

    stats = {
        "total_rank_variance": total_var,
        "between_asset_variance": between_var,
        "within_asset_variance": within_var,
        "static_variance_share": r2_between,
        "dynamic_variance_share": 1.0 - r2_between,
        "rank_autocorr": corrs,
        "top_10_persistent_assets": sym_means.head(10).to_dict("records"),
        "bottom_10_persistent_assets": sym_means.tail(10).iloc[::-1].to_dict("records"),
    }
    return out.sort_values(["date", "symbol"]).reset_index(drop=True), stats


def _zscore_cross_section(vals: np.ndarray) -> np.ndarray:
    arr = np.asarray(vals, dtype=float)
    med = np.nanmedian(arr)
    arr = np.where(np.isfinite(arr), arr, med if np.isfinite(med) else 0.0)
    lo, hi = np.percentile(arr, [1.0, 99.0])
    arr = np.clip(arr, lo, hi)
    sd = np.std(arr)
    if sd < 1e-12:
        return np.zeros_like(arr)
    return (arr - np.mean(arr)) / sd


def compute_characteristic_residualization(
    df: pd.DataFrame,
    score_col: str,
    control_cols: Sequence[str],
    prefix: str = "resid",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Within each date, regresses normalized `score_col` (`p_rank` z-scored) onto `[1, control_cols]`
    yielding `p_{prefix}_fitted` and strictly orthogonal residual `p_{prefix}_orth`.
    """
    out = df.sort_values(["date", "symbol"]).copy()
    n_rows = len(out)
    fitted = np.full(n_rows, np.nan, dtype=float)
    resid = np.full(n_rows, np.nan, dtype=float)
    daily_r2: List[float] = []
    beta_records: List[np.ndarray] = []

    date_idx_groups = out.groupby("date", sort=True).indices
    score_vals = out[score_col].to_numpy(dtype=float)
    ctrl_mat_all = out[list(control_cols)].to_numpy(dtype=float)

    for _, idx in date_idx_groups.items():
        if len(idx) < max(15, len(control_cols) + 5):
            continue
        y = _zscore_cross_section(score_vals[idx])
        X_cols = [_zscore_cross_section(ctrl_mat_all[idx, j]) for j in range(len(control_cols))]
        X = np.column_stack([np.ones(len(idx))] + X_cols)
        coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        y_hat = X @ coef
        err = y - y_hat
        fitted[idx] = y_hat
        resid[idx] = err
        tss = float(np.sum((y - np.mean(y)) ** 2))
        ess = float(np.sum(err ** 2))
        daily_r2.append(1.0 - (ess / tss) if tss > 1e-12 else 0.0)
        beta_records.append(coef[1:])

    out[f"{prefix}_fitted"] = fitted
    out[f"{prefix}_orth"] = resid

    betas_arr = np.vstack(beta_records) if beta_records else np.zeros((1, len(control_cols)))
    mean_betas = {col: float(np.mean(betas_arr[:, j])) for j, col in enumerate(control_cols)}
    t_betas = {
        col: compute_segment_hac_stats(betas_arr[:, j], lag=15)["t_hac"]
        for j, col in enumerate(control_cols)
    }

    summary = {
        "control_cols": list(control_cols),
        "n_days": len(daily_r2),
        "mean_daily_cs_r2": float(np.mean(daily_r2)) if daily_r2 else 0.0,
        "median_daily_cs_r2": float(np.median(daily_r2)) if daily_r2 else 0.0,
        "mean_std_exposures": mean_betas,
        "hac_t_exposures": t_betas,
    }
    return out, summary


def run_fama_macbeth_regressions(
    df: pd.DataFrame,
    target_col: str,
    predictors: Sequence[str],
    horizon_days: int = 14,
) -> Dict[str, Any]:
    """
    Standard Fama-MacBeth two-pass cross-sectional regression with cross-sectionally
    z-scored predictors and discontinuity-safe HAC + non-overlapping stride inference.
    """
    preds = list(predictors)
    lambdas: List[np.ndarray] = []
    r2s: List[float] = []

    for _, grp in df.groupby("date", sort=True):
        sub = grp.dropna(subset=[target_col] + preds)
        if len(sub) < max(20, len(preds) + 5):
            continue
        y = sub[target_col].to_numpy(dtype=float)
        if np.std(y) < 1e-12:
            continue
        X_cols = [_zscore_cross_section(sub[p].to_numpy(dtype=float)) for p in preds]
        X = np.column_stack([np.ones(len(sub))] + X_cols)
        coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        y_hat = X @ coef
        tss = float(np.sum((y - np.mean(y)) ** 2))
        r2s.append(1.0 - float(np.sum((y - y_hat) ** 2)) / tss if tss > 1e-12 else 0.0)
        lambdas.append(coef)

    mat = np.vstack(lambdas) if lambdas else np.zeros((0, len(preds) + 1))
    col_names = ["intercept"] + preds
    out_coeffs: Dict[str, Any] = {}
    for j, cname in enumerate(col_names):
        arr = mat[:, j]
        hac15 = compute_segment_hac_stats(arr, lag=15, kernel="bartlett")
        hac28 = compute_segment_hac_stats(arr, lag=28, kernel="bartlett")
        nonov = compute_nonoverlapping_stride_inference(arr, horizon_days=horizon_days)
        out_coeffs[cname] = {
            "mean_slope": hac15["mean"],
            "se_hac_15": hac15["se_hac"],
            "t_hac_15": hac15["t_hac"],
            "p_hac_15": hac15["p_hac_t"],
            "t_hac_28": hac28["t_hac"],
            "nonov_median_p": nonov["aggregate"].get("median_p_value_t", 1.0),
            "nonov_sig_phases": nonov["aggregate"].get("phases_p_lt_005_count", 0),
        }

    return {
        "n_days": int(len(r2s)),
        "mean_cs_r2": float(np.mean(r2s)) if r2s else 0.0,
        "predictors": preds,
        "coefficients": out_coeffs,
    }


def compute_factor_regression_attribution(
    strat_returns: Sequence[float] | np.ndarray,
    btc_returns: Sequence[float] | np.ndarray,
    ew_returns: Sequence[float] | np.ndarray,
    label: str = "Strategy",
) -> Dict[str, Any]:
    """
    Time-series daily factor attribution:
      1) Single-factor BTC CAPM: r_strat = alpha + beta_btc * r_btc + eps
      2) Two-factor Crypto Style Model: r_strat = alpha + beta_btc * r_btc + beta_alt * (r_ew - r_btc) + eps
    Reports annualized Jensen's alpha (`alpha * 365`), factor betas, HAC(14) t-stats, R2, and IR_alpha.
    """
    y = np.asarray(strat_returns, dtype=float)
    btc = np.asarray(btc_returns, dtype=float)
    ew = np.asarray(ew_returns, dtype=float)
    alt_spread = ew - btc
    n = len(y)

    def _run_ols(X: np.ndarray, names: List[str]) -> Dict[str, Any]:
        coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ coef
        tss = float(np.sum((y - np.mean(y)) ** 2))
        ess = float(np.sum(resid ** 2))
        r2 = 1.0 - (ess / tss) if tss > 1e-12 else 0.0
        # HAC(14) OLS coefficient variance: (X'X)^-1 * S_hac * (X'X)^-1 * T
        XtX_inv = np.linalg.inv(X.T @ X)
        scores = X * resid[:, None]  # (T, p)
        S = (scores.T @ scores)
        lag = 14
        for l in range(1, lag + 1):
            w = 1.0 - (l / (lag + 1.0))
            G = scores[l:].T @ scores[:-l]
            S = S + w * (G + G.T)
        cov_hac = XtX_inv @ S @ XtX_inv
        se_hac = np.sqrt(np.maximum(np.diag(cov_hac), 1e-16))
        t_hac = coef / se_hac

        alpha_d = float(coef[0])
        res_std = float(np.std(resid, ddof=1))
        ir_alpha = (alpha_d / res_std) * math.sqrt(365.0) if res_std > 1e-12 else 0.0
        return {
            "n_days": int(n),
            "r2": float(r2),
            "ann_alpha_pct": float(alpha_d * 365.0 * 100.0),
            "t_alpha_hac14": float(t_hac[0]),
            "ir_alpha_ann": float(ir_alpha),
            "ann_resid_vol_pct": float(res_std * math.sqrt(365.0) * 100.0),
            "betas": {nm: float(c) for nm, c in zip(names[1:], coef[1:])},
            "t_betas_hac14": {nm: float(t) for nm, t in zip(names[1:], t_hac[1:])},
        }

    X1 = np.column_stack([np.ones(n), btc])
    X2 = np.column_stack([np.ones(n), btc, alt_spread])
    return {
        "strategy": label,
        "model_1f_btc": _run_ols(X1, ["alpha", "beta_btc"]),
        "model_2f_btc_and_altspread": _run_ols(X2, ["alpha", "beta_btc", "beta_alt_minus_btc"]),
    }
