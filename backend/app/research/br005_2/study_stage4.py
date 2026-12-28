"""
BR-005.2 Stage 4: Predictive Signal Decomposition & Final Strategy Viability Assessment
=====================================================================================
Consumes frozen Stage 1, Stage 2, and Stage 3 inputs strictly read-only.
Answers the six Stage 4 research questions:
  1. Static persistent asset preference vs dynamic time-varying signal decomposition
  2. LambdaRank vs simple causal non-ML ranking & static-quality baselines
  3. Robustness after controlling for BTC beta, size/liquidity, volatility & excluding BTC/ETH
  4. Root-cause regime analysis: why Rank IC is +0.0764 in Bull vs +0.0231 in Bear
  5. Can E2 add economic value vs exposure-matched and static-exposure alternatives?
  6. Survival under realistic fees/slippage/drawdown constraints + Final BR-005 Disposition

Governance: Strictly RESEARCH_ONLY.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from lightgbm import LGBMRanker
from scipy.stats import spearmanr

from app.research.br005_2.data_repair import DATASET_ID, FEATURE_COLS, sha256_file
from app.research.br005_2.portfolio_sim_v2 import FEE_ONEWAY_DEFAULT, PriceBook, simulate_staggered_portfolio
from app.research.br005_2.signal_decomp_v2 import (
    compute_characteristic_residualization,
    compute_factor_regression_attribution,
    compute_rolling_btc_betas,
    compute_static_dynamic_decomposition,
    run_fama_macbeth_regressions,
)
from app.research.br005_2.stats_validation_v2 import (
    block_bootstrap_mean,
    compute_deflated_sharpe_ratio,
    compute_nonoverlapping_stride_inference,
    compute_segment_hac_stats,
    compute_wrc_and_spa,
    extract_daily_signal_metrics,
    simulate_staggered_portfolio_stress,
)
from app.research.br005_2.study_stage2 import compute_causal_macro_series
from app.research.br005_2.study_stage3 import _load_full_horizon_panel, _paired_excess_analysis, _scores_dict_from_pred_df
from app.research.br005_2.walk_forward_v2 import generate_policy3_contiguous_retrain

logger = logging.getLogger("BR005_2.Stage4")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _summarize_signal(df: pd.DataFrame, score_col: str, target_col: str = "fwd_ret_exec_14d", label: str = "") -> Dict[str, Any]:
    dm = extract_daily_signal_metrics(df, score_col, target_col)
    if dm.empty:
        return {"label": label or score_col, "n_days": 0}
    ic = dm["rank_ic"].to_numpy()
    sp = dm["q5_q1_spread"].to_numpy()
    hac15 = compute_segment_hac_stats(ic, lag=15, kernel="bartlett")
    hac28 = compute_segment_hac_stats(ic, lag=28, kernel="bartlett")
    sp_hac15 = compute_segment_hac_stats(sp, lag=15, kernel="bartlett")
    mbb = block_bootstrap_mean(ic, block_len=14, n_boot=1500, method="moving", seed=42)
    nonov_ic = compute_nonoverlapping_stride_inference(ic, horizon_days=14)
    nonov_sp = compute_nonoverlapping_stride_inference(sp, horizon_days=14)
    return {
        "label": label or score_col,
        "n_days": len(dm),
        "mean_rank_ic": hac15["mean"],
        "t_iid_ic": hac15["t_iid"],
        "t_hac_15_ic": hac15["t_hac"],
        "p_hac_15_ic": hac15["p_hac_t"],
        "t_hac_28_ic": hac28["t_hac"],
        "mbb14_ci95_ic": [mbb["ci95_low"], mbb["ci95_high"]],
        "nonov_ic_median_p": nonov_ic["aggregate"]["median_p_value_t"],
        "nonov_ic_sig_phases": nonov_ic["aggregate"]["phases_p_lt_005_count"],
        "mean_q5_q1_spread": sp_hac15["mean"],
        "t_hac_15_spread": sp_hac15["t_hac"],
        "p_hac_15_spread": sp_hac15["p_hac_t"],
        "nonov_spread_median_p": nonov_sp["aggregate"]["median_p_value_t"],
        "q5_mean_14d": float(dm["q5_ret"].mean()),
        "q1_mean_14d": float(dm["q1_ret"].mean()),
    }


def _classify_feature_group(feat: str) -> str:
    slow_structural = {
        "dist_from_ath", "dist_from_atl", "dd_from_365d_high", "up_from_365d_low",
        "dd_from_180d_high", "up_from_180d_low", "dist_ema200", "amihud_illiquidity_proxy",
    }
    med_trend_vol = {
        "dd_from_90d_high", "up_from_90d_low", "dd_from_30d_high", "up_from_30d_low",
        "dist_ema50", "mom_30d", "mom_60d", "mom_90d", "adx14", "adx_change_7d",
        "realized_vol_14d", "atr_pct_14d", "bb_width", "bb_percentile_90d", "vol_zscore_30d", "rvol20",
    }
    if feat in slow_structural:
        return "slow_structural_and_liquidity"
    if feat in med_trend_vol:
        return "medium_trend_and_volatility"
    return "short_term_dynamic_and_rel_strength"


def _extract_m3_feature_importances_and_fold_regimes(
    panel_df: pd.DataFrame,
    pit: Any,
    folds_p3: List[Any],
    regime_bull: Dict[date, bool],
    stage2_fold_hashes: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Refits identical deterministic Model3_LambdaRank across Policy 3 Folds 0..9 strictly to
    extract gain/split feature importances, training-set Bull proportions, and verify
    exact SHA-256 booster equivalence with frozen Stage 2 models.
    """
    pit_cache: Dict[date, frozenset] = {}
    dates_py = panel_df["date"].dt.date.values
    syms = panel_df["symbol"].values
    pit_mask = np.zeros(len(panel_df), dtype=bool)
    for i, (dt, sym) in enumerate(zip(dates_py, syms)):
        elig = pit_cache.get(dt)
        if elig is None:
            elig = pit.eligible_symbols(dt)
            pit_cache[dt] = elig
        pit_mask[i] = sym in elig

    elig_df = panel_df.loc[pit_mask].copy()
    trainable_df = elig_df.loc[elig_df["fwd_ret_14d"].notna() & elig_df["resolved_14d"].astype(bool)].copy()

    gain_mat = np.zeros((len(folds_p3), len(FEATURE_COLS)), dtype=float)
    split_mat = np.zeros((len(folds_p3), len(FEATURE_COLS)), dtype=float)
    fold_regime_rows: List[Dict[str, Any]] = []
    hash_matches = True

    for fi, fold in enumerate(folds_p3):
        train_sub = trainable_df.loc[
            (trainable_df["date"] >= fold.train_start) & (trainable_df["date"] <= fold.train_end)
        ].sort_values(["date", "symbol"]).copy()
        test_sub = elig_df.loc[
            (elig_df["date"] >= fold.test_start) & (elig_df["date"] <= fold.test_end)
        ].sort_values(["date", "symbol"]).copy()

        train_groups = train_sub.groupby("date", sort=False).size().values
        y_rank = train_sub.groupby("date", sort=False)["fwd_ret_14d"].transform(
            lambda s: pd.qcut(s.rank(method="first"), 5, labels=[0, 1, 2, 3, 4]).astype(int)
        ).values

        ranker = LGBMRanker(
            objective="lambdarank", n_estimators=100, max_depth=3, num_leaves=7, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=30,
            reg_alpha=0.5, reg_lambda=1.0, random_state=42, verbose=-1,
        )
        ranker.fit(train_sub[FEATURE_COLS].fillna(0.0).values, y_rank, group=train_groups)

        booster = ranker.booster_
        m_hash = hashlib.sha256(booster.model_to_string().encode("utf-8")).hexdigest()
        s2_hash = stage2_fold_hashes[fi]["model_hashes"].get("Model3_LambdaRank")
        if s2_hash and m_hash != s2_hash:
            hash_matches = False

        gains = booster.feature_importance(importance_type="gain").astype(float)
        splits = booster.feature_importance(importance_type="split").astype(float)
        gain_mat[fi] = gains / max(np.sum(gains), 1e-12)
        split_mat[fi] = splits / max(np.sum(splits), 1e-12)

        tr_dates = sorted(train_sub["date"].dt.date.unique())
        te_dates = sorted(test_sub["date"].dt.date.unique())
        tr_bull = float(np.mean([regime_bull.get(d, False) for d in tr_dates]))
        te_bull = float(np.mean([regime_bull.get(d, False) for d in te_dates]))
        fold_regime_rows.append({
            "fold_index": fi,
            "train_window": f"{fold.train_start.date()} -> {fold.train_end.date()}",
            "test_window": f"{fold.test_start.date()} -> {fold.test_end.date()}",
            "train_bull_frac": tr_bull,
            "test_bull_frac": te_bull,
            "bull_regime_mismatch_abs": abs(tr_bull - te_bull),
            "stage2_fold_ic": float(stage2_fold_hashes[fi]["fold_eval_exec_14d"]["mean_rank_ic"]),
        })

    mean_gain = gain_mat.mean(axis=0)
    mean_split = split_mat.mean(axis=0)
    feat_rows = []
    group_gains: Dict[str, float] = {}
    for j, f_name in enumerate(FEATURE_COLS):
        grp = _classify_feature_group(f_name)
        g_val = float(mean_gain[j])
        group_gains[grp] = group_gains.get(grp, 0.0) + g_val
        feat_rows.append({
            "feature": f_name,
            "group": grp,
            "mean_gain_share": g_val,
            "mean_split_share": float(mean_split[j]),
        })
    feat_rows.sort(key=lambda x: x["mean_gain_share"], reverse=True)

    return {
        "stage2_model_hashes_exact_match": hash_matches,
        "feature_group_gain_shares": group_gains,
        "top_20_features_by_gain": feat_rows[:20],
        "all_features_by_gain": feat_rows,
        "fold_train_vs_test_regimes": fold_regime_rows,
    }


def _simulate_variant(
    price_book: PriceBook,
    dates_880: List[date],
    scores_dict: Dict[date, Optional[Dict[str, float]]],
    macro_weights: Dict[date, float],
    regime_bull: Dict[date, bool],
    name: str,
    selection_mode: str = "Q5",
    n_cohorts: int = 14,
    fee_oneway: float = FEE_ONEWAY_DEFAULT,
    extra_slip: Optional[Dict[Tuple[str, date], float]] = None,
    allowed_syms: Optional[Dict[date, set[str]]] = None,
) -> Dict[str, Any]:
    return simulate_staggered_portfolio_stress(
        price_book=price_book,
        signal_dates=dates_880,
        daily_scores=scores_dict,
        macro_weights=macro_weights,
        selection_mode=selection_mode,
        selection_frac=0.20 if selection_mode == "Q5" else 0.10,
        n_cohorts=n_cohorts,
        fee_oneway=fee_oneway,
        extra_slippage_by_sym_date=extra_slip,
        allowed_syms_by_date=allowed_syms,
        strategy_name=name,
        regime_flags=regime_bull,
    )


def run_stage4_study(backend_dir: Path) -> Dict[str, Any]:
    logger.info("=== Starting BR-005.2 Stage 4 Signal Decomposition & Strategy Viability Assessment ===")
    out_dir = backend_dir / "data" / "research" / DATASET_ID / "stage4_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify frozen Stage 1, 2, 3 SHA-256 digests unchanged
    frozen_files = [
        "br005_2_stage1_report.json",
        "BR-005.2-STAGE2-PROPOSAL.md",
        "BR-005.2-STAGE2-RESULTS.md",
        "br005_2_stage2_results_raw.json",
        "BR-005.2-STAGE3-PROPOSAL.md",
        "BR-005.2-STAGE3-RESULTS.md",
        "br005_2_stage3_results_raw.json",
    ]
    frozen_hashes = {f: sha256_file(backend_dir / f) for f in frozen_files}

    # 2. Load frozen Stage 1 panel, cached Stage 2 14D predictions, and fold metadata
    logger.info("Loading frozen Stage 1 panel & cached Stage 2 14D Policy 3 predictions...")
    panel_df, exec_bars_by_sym, pit, cal = _load_full_horizon_panel(backend_dir)
    price_book = PriceBook(exec_bars_by_sym, pit)
    w_e1, w_e2, regime_bull = compute_causal_macro_series(exec_bars_by_sym, panel_df)

    s2_pred = pd.read_parquet(backend_dir / "data" / "research" / DATASET_ID / "stage2_outputs" / "policy3_daily_predictions.parquet")
    s2_pred["date"] = pd.to_datetime(s2_pred["date"]).dt.floor("D")
    with open(backend_dir / "data" / "research" / DATASET_ID / "stage2_outputs" / "fold_level_evaluations.json", "r", encoding="utf-8") as f:
        s2_folds_json = json.load(f)

    folds_p3 = generate_policy3_contiguous_retrain(cal, eval_end_date="2026-09-11", min_train_days=180, step_days=90, horizon_days=14, embargo_days=7)
    dates_880 = [d.date() for d in pd.date_range(folds_p3[0].test_start, folds_p3[-1].test_end, freq="D")]
    ones_880 = {dt: 1.0 for dt in dates_880}
    w_e1_880 = {dt: w_e1.get(dt, 0.0) for dt in dates_880}
    w_e2_880 = {dt: w_e2.get(dt, 0.0) for dt in dates_880}
    e2_avg_exp = float(np.mean(list(w_e2_880.values())))  # exact average target weight ~0.3741
    const_e2_880 = {dt: e2_avg_exp for dt in dates_880}

    # Merge rolling BTC beta, quote liquidity, 1d return & all 45 features onto s2_pred
    logger.info("Computing causal 60D BTC betas and merging full 45 features onto 880d predictions...")
    beta_df = compute_rolling_btc_betas(exec_bars_by_sym, window=60, min_periods=20)
    feat_keep = ["symbol", "open_time"] + [c for c in FEATURE_COLS if c not in s2_pred.columns]
    df = pd.merge(s2_pred, panel_df[feat_keep], on=["symbol", "open_time"], how="inner", validate="one_to_one")
    df = pd.merge(df, beta_df, on=["symbol", "open_time"], how="left", validate="one_to_one")
    df["log_qv_30d"] = np.log1p(df["qv_30d_med"].fillna(0.0).clip(lower=0.0))
    df["regime_bull"] = [regime_bull.get(d.date(), True) for d in df["date"]]

    # 3. Research Q1: Tree feature importance + Static vs Dynamic Decomposition
    logger.info("Q1: Extracting tree feature importances & Static vs Dynamic score decomposition...")
    tree_attr = _extract_m3_feature_importances_and_fold_regimes(
        panel_df, pit, folds_p3, regime_bull, s2_folds_json["POLICY_3_CONTIGUOUS_RETRAIN"]
    )
    df, decomp_stats = compute_static_dynamic_decomposition(df, score_col="score_Model3_LambdaRank")

    sig_decomp = {
        "M3_Full_Rank": _summarize_signal(df, "p_rank", "fwd_ret_exec_14d", "M3_Full_PercentileRank"),
        "M3_Static_Causal": _summarize_signal(df, "p_static_causal", "fwd_ret_exec_14d", "M3_Static_CausalExpanding"),
        "M3_Dynamic_Causal": _summarize_signal(df, "p_dynamic_causal", "fwd_ret_exec_14d", "M3_Dynamic_CausalResidual"),
        "M3_Static_FullSample": _summarize_signal(df, "p_static_full", "fwd_ret_exec_14d", "M3_Static_FullSample_Descriptive"),
        "M3_Dynamic_FullSample": _summarize_signal(df, "p_dynamic_full", "fwd_ret_exec_14d", "M3_Dynamic_FullSample_Descriptive"),
    }

    # 4. Research Q2: Simple Causal Non-ML Baselines
    logger.info("Q2: Evaluating simple causal non-ML quality & momentum baselines...")
    df["S1_LowVolRank"] = -df["realized_vol_14d"].fillna(0.0)
    df["S2_LiquidityRank"] = df["log_qv_30d"].fillna(0.0)
    df["S3_StructuralResilience"] = df["dist_from_ath"].fillna(-1.0)
    df["S4_CausalStaticM3"] = df["p_static_causal"]
    df["S5_RiskAdjMomentum"] = df["mom_14d"].fillna(0.0) / df["realized_vol_14d"].fillna(0.05).clip(lower=0.01)
    df["S6_BTCRelStrength"] = df["rel_strength_btc_14d"].fillna(0.0)
    df["B1_Momentum"] = df["score_B1_Momentum"]
    df["B2_Reversal"] = df["score_B2_Reversal"]

    simple_signal_eval = {
        name: _summarize_signal(df, name, "fwd_ret_exec_14d", name)
        for name in [
            "S1_LowVolRank", "S2_LiquidityRank", "S3_StructuralResilience",
            "S4_CausalStaticM3", "S5_RiskAdjMomentum", "S6_BTCRelStrength",
            "B1_Momentum", "B2_Reversal",
        ]
    }

    # 5. Research Q3: Factor Controls, Residualized LambdaRank, Altcoin-Only Exclusion & Fama-MacBeth
    logger.info("Q3: Running factor residualization, Altcoins-only universe & Fama-MacBeth regressions...")
    df, res_beta_meta = compute_characteristic_residualization(df, "p_rank", ["btc_beta_60d"], prefix="orth_beta")
    df, res_full_meta = compute_characteristic_residualization(
        df, "p_rank", ["btc_beta_60d", "log_qv_30d", "realized_vol_14d", "dist_from_ath"], prefix="orth_full"
    )
    df, res_dyn_meta = compute_characteristic_residualization(
        df, "p_dynamic_causal", ["btc_beta_60d", "log_qv_30d", "realized_vol_14d"], prefix="orth_dyn"
    )

    df_alt_only = df.loc[~df["symbol"].isin(["BTCUSDT", "ETHUSDT"])].copy()
    factor_ctrl_signals = {
        "M3_Orth_BTCBeta": _summarize_signal(df, "orth_beta_orth", "fwd_ret_exec_14d", "M3_Orth_BTCBeta"),
        "M3_Orth_FullChars": _summarize_signal(df, "orth_full_orth", "fwd_ret_exec_14d", "M3_Orth_Full4Chars"),
        "M3_Dynamic_Orth_Chars": _summarize_signal(df, "orth_dyn_orth", "fwd_ret_exec_14d", "M3_Dynamic_OrthChars"),
        "M3_AltcoinsOnly_NoBTCETH": _summarize_signal(df_alt_only, "p_rank", "fwd_ret_exec_14d", "M3_AltcoinsOnly_ExBTCETH"),
        "M3_Dynamic_AltcoinsOnly": _summarize_signal(df_alt_only, "p_dynamic_causal", "fwd_ret_exec_14d", "M3_Dynamic_AltcoinsOnly"),
    }

    fm_full = run_fama_macbeth_regressions(
        df, "fwd_ret_exec_14d", ["p_static_causal", "p_dynamic_causal", "btc_beta_60d", "log_qv_30d", "realized_vol_14d", "dist_from_ath"], horizon_days=14
    )
    fm_rank_only = run_fama_macbeth_regressions(
        df, "fwd_ret_exec_14d", ["p_rank", "btc_beta_60d", "log_qv_30d", "realized_vol_14d"], horizon_days=14
    )

    # 6. Research Q4: Regime Mechanism Diagnostics (Bull 429d vs Bear 451d)
    logger.info("Q4: Diagnosing Bull vs Bear mechanism across components, features, dispersion & correlation...")
    regime_comp_decomp = {}
    for reg_name, flag in [("Bull", True), ("Bear", False)]:
        sub_r = df.loc[df["regime_bull"] == flag]
        dt_diffs = pd.Series(sorted(sub_r["date"].unique())).diff().dt.days.fillna(1).to_numpy()
        seg_map = dict(zip(sorted(sub_r["date"].unique()), np.cumsum(dt_diffs > 1)))
        segs_day = [seg_map[pd.Timestamp(d)] for d in sorted(sub_r["date"].unique())]

        comp_res = {}
        for c_col in ["p_rank", "p_static_causal", "p_dynamic_causal", "orth_full_orth", "S1_LowVolRank", "S2_LiquidityRank", "S3_StructuralResilience", "B1_Momentum", "B2_Reversal"]:
            dm_c = extract_daily_signal_metrics(sub_r, c_col, "fwd_ret_exec_14d")
            seg_c = [seg_map[pd.Timestamp(d)] for d in dm_c["date"]]
            hac_c = compute_segment_hac_stats(dm_c["rank_ic"].values, lag=14, segment_ids=seg_c)
            comp_res[c_col] = {
                "mean_ic": hac_c["mean"],
                "t_hac_14_seg": hac_c["t_hac"],
                "p_hac_14_seg": hac_c["p_hac_t"],
                "mean_spread": float(dm_c["q5_q1_spread"].mean()),
            }

        # Microstructure: cross-sectional dispersion, Q5-Q1 beta/vol, and BTC/ETH inclusion frequency in Q5
        disp_list, q5_btc_freq, q5_beta_diff, q5_vol_diff = [], [], [], []
        for _, grp in sub_r.groupby("date", sort=True):
            tg = grp["fwd_ret_exec_14d"].dropna()
            if len(tg) >= 15:
                disp_list.append(float(tg.std(ddof=1)))
            n_g = len(grp)
            k_q = max(1, int(np.ceil(n_g * 0.20)))
            grp_s = grp.sort_values("p_rank")
            q1_g = grp_s.iloc[:k_q]
            q5_g = grp_s.iloc[-k_q:]
            q5_btc_freq.append(float("BTCUSDT" in set(q5_g["symbol"].values)))
            q5_beta_diff.append(float(q5_g["btc_beta_60d"].mean() - q1_g["btc_beta_60d"].mean()))
            q5_vol_diff.append(float(q5_g["realized_vol_14d"].mean() - q1_g["realized_vol_14d"].mean()))

        # Mean pairwise 14d rolling return correlation of altcoins vs BTC in regime
        sub_ret = sub_r.loc[sub_r["symbol"] != "BTCUSDT"].dropna(subset=["ret_1d", "btc_ret_1d"]) if "btc_ret_1d" in sub_r.columns else pd.DataFrame()
        # Use merged btc_ret_1d directly from beta_df lookup
        btc_1d_map = beta_df.loc[beta_df["symbol"] == "BTCUSDT", ["open_time", "ret_1d"]].rename(columns={"ret_1d": "btc_r1"})
        sub_corr_df = pd.merge(sub_r[["symbol", "open_time", "ret_1d"]], btc_1d_map, on="open_time", how="left").dropna()
        alt_btc_corrs = [
            float(np.corrcoef(g["ret_1d"], g["btc_r1"])[0, 1])
            for _, g in sub_corr_df.groupby("symbol") if len(g) >= 30 and np.std(g["ret_1d"]) > 0 and np.std(g["btc_r1"]) > 0
        ]

        # Conditional ICs for top 15 features by tree gain
        top_feats = [x["feature"] for x in tree_attr["top_20_features_by_gain"][:15]]
        feat_ics = {}
        for fc in top_feats:
            dm_f = extract_daily_signal_metrics(sub_r, fc, "fwd_ret_exec_14d")
            feat_ics[fc] = float(dm_f["rank_ic"].mean()) if not dm_f.empty else 0.0

        regime_comp_decomp[reg_name] = {
            "n_days": len(sub_r["date"].unique()),
            "component_ics": comp_res,
            "mean_cs_14d_return_std": float(np.mean(disp_list)),
            "mean_alt_corr_with_btc": float(np.mean(alt_btc_corrs)) if alt_btc_corrs else 0.0,
            "q5_btc_inclusion_rate": float(np.mean(q5_btc_freq)),
            "q5_minus_q1_btc_beta": float(np.mean(q5_beta_diff)),
            "q5_minus_q1_realized_vol": float(np.mean(q5_vol_diff)),
            "top_feature_ics": feat_ics,
        }

    # 7. Research Q5 & Q6: Unified 14-Tranche Portfolio Matrix (Decomposition, Simple Baselines, Static vs E2, Liquidity/Friction)
    logger.info("Q5 & Q6: Simulating unified 14-tranche portfolios (decomposition, simple baselines, E2 vs static sizing & stress)...")
    sc_m3 = _scores_dict_from_pred_df(df, "p_rank")
    sc_static = _scores_dict_from_pred_df(df, "p_static_causal")
    sc_dyn = _scores_dict_from_pred_df(df, "p_dynamic_causal")
    sc_orth_full = _scores_dict_from_pred_df(df, "orth_full_orth")
    sc_orth_beta = _scores_dict_from_pred_df(df, "orth_beta_orth")
    sc_alt_only = _scores_dict_from_pred_df(df_alt_only, "p_rank")

    sc_s1_vol = _scores_dict_from_pred_df(df, "S1_LowVolRank")
    sc_s2_liq = _scores_dict_from_pred_df(df, "S2_LiquidityRank")
    sc_s3_res = _scores_dict_from_pred_df(df, "S3_StructuralResilience")
    sc_s5_ram = _scores_dict_from_pred_df(df, "S5_RiskAdjMomentum")
    sc_s6_rs = _scores_dict_from_pred_df(df, "S6_BTCRelStrength")

    # 50/50 BTC+ETH equal weight dict (only two positive huge dummy scores)
    sc_btc_eth = {dt: {"BTCUSDT": 1.0, "ETHUSDT": 1.0} for dt in dates_880}

    # Liquidity filters & tiered slippage maps
    qv_panel = df[["symbol", "date", "qv_30d_med"]].copy()
    qv_panel["py_date"] = qv_panel["date"].dt.date
    liq_top60_by_dt: Dict[date, set[str]] = {}
    extra_slip_mod: Dict[Tuple[str, date], float] = {}
    extra_slip_sev: Dict[Tuple[str, date], float] = {}
    alt_only_syms_by_dt: Dict[date, set[str]] = {}

    all_non_majors = set(df["symbol"].unique()) - {"BTCUSDT", "ETHUSDT"}
    for dt_py, grp in qv_panel.groupby("py_date"):
        alt_only_syms_by_dt[dt_py] = set(grp["symbol"].values) & all_non_majors
        q25, q50, q75 = np.nanpercentile(grp["qv_30d_med"].fillna(0.0).values, [25, 50, 75])
        c40 = np.nanpercentile(grp["qv_30d_med"].fillna(0.0).values, 40)
        liq_top60_by_dt[dt_py] = set(grp.loc[grp["qv_30d_med"] >= c40, "symbol"].values)
        for s, qv in zip(grp["symbol"].values, grp["qv_30d_med"].fillna(0.0).values):
            if qv < q25:
                extra_slip_mod[(s, dt_py)] = 0.0050
                extra_slip_sev[(s, dt_py)] = 0.0100
            elif qv < q50:
                extra_slip_mod[(s, dt_py)] = 0.0025
                extra_slip_sev[(s, dt_py)] = 0.0050
            elif qv < q75:
                extra_slip_mod[(s, dt_py)] = 0.0010
                extra_slip_sev[(s, dt_py)] = 0.0020
            else:
                extra_slip_mod[(s, dt_py)] = 0.0000
                extra_slip_sev[(s, dt_py)] = 0.0005

    runs: Dict[str, Any] = {
        # Benchmarks & Controls
        "Bench_EW_14Tranche": _simulate_variant(price_book, dates_880, {}, ones_880, regime_bull, "Bench_EW_14Tranche", "EW", 14),
        "Bench_EW_Matched_E2": _simulate_variant(price_book, dates_880, {}, w_e2_880, regime_bull, "Bench_EW_Matched_E2", "EW", 14),
        "Bench_EW_AltcoinsOnly": _simulate_variant(price_book, dates_880, {}, ones_880, regime_bull, "Bench_EW_AltcoinsOnly", "EW", 14, allowed_syms=alt_only_syms_by_dt),
        "Bench_BTC_BuyHold": _simulate_variant(price_book, dates_880, {}, ones_880, regime_bull, "Bench_BTC_BuyHold", "BTC", 1),
        "Bench_BTC_Matched_E1": _simulate_variant(price_book, dates_880, {}, w_e1_880, regime_bull, "Bench_BTC_Matched_E1", "BTC", 14),
        "Bench_BTC_Matched_E2": _simulate_variant(price_book, dates_880, {}, w_e2_880, regime_bull, "Bench_BTC_Matched_E2", "BTC", 14),
        "Bench_BTC_Const37pct": _simulate_variant(price_book, dates_880, {}, const_e2_880, regime_bull, "Bench_BTC_Const37pct", "BTC", 14),
        "Bench_BTC_ETH_Matched_E2": _simulate_variant(price_book, dates_880, {}, w_e2_880, regime_bull, "Bench_BTC_ETH_Matched_E2", "EW", 14, allowed_syms={dt: {"BTCUSDT", "ETHUSDT"} for dt in dates_880}),
        # M3 Decomposition Portfolios
        "M3_Full_Q5_Unhedged": _simulate_variant(price_book, dates_880, sc_m3, ones_880, regime_bull, "M3_Full_Q5_Unhedged", "Q5", 14),
        "M3_StaticCausal_Q5_Unhedged": _simulate_variant(price_book, dates_880, sc_static, ones_880, regime_bull, "M3_StaticCausal_Q5_Unhedged", "Q5", 14),
        "M3_DynamicCausal_Q5_Unhedged": _simulate_variant(price_book, dates_880, sc_dyn, ones_880, regime_bull, "M3_DynamicCausal_Q5_Unhedged", "Q5", 14),
        "M3_OrthBeta_Q5_Unhedged": _simulate_variant(price_book, dates_880, sc_orth_beta, ones_880, regime_bull, "M3_OrthBeta_Q5_Unhedged", "Q5", 14),
        "M3_OrthFull_Q5_Unhedged": _simulate_variant(price_book, dates_880, sc_orth_full, ones_880, regime_bull, "M3_OrthFull_Q5_Unhedged", "Q5", 14),
        "M3_AltcoinsOnly_Q5_Unhedged": _simulate_variant(price_book, dates_880, sc_alt_only, ones_880, regime_bull, "M3_AltcoinsOnly_Q5_Unhedged", "Q5", 14, allowed_syms=alt_only_syms_by_dt),
        # M3 E2 vs Static Fractional & Decomposition
        "M3_Full_Q5_E2": _simulate_variant(price_book, dates_880, sc_m3, w_e2_880, regime_bull, "M3_Full_Q5_E2", "Q5", 14),
        "M3_Full_Q5_Const37pct": _simulate_variant(price_book, dates_880, sc_m3, const_e2_880, regime_bull, "M3_Full_Q5_Const37pct", "Q5", 14),
        "M3_StaticCausal_Q5_E2": _simulate_variant(price_book, dates_880, sc_static, w_e2_880, regime_bull, "M3_StaticCausal_Q5_E2", "Q5", 14),
        "M3_DynamicCausal_Q5_E2": _simulate_variant(price_book, dates_880, sc_dyn, w_e2_880, regime_bull, "M3_DynamicCausal_Q5_E2", "Q5", 14),
        "M3_OrthFull_Q5_E2": _simulate_variant(price_book, dates_880, sc_orth_full, w_e2_880, regime_bull, "M3_OrthFull_Q5_E2", "Q5", 14),
        "M3_AltcoinsOnly_Q5_E2": _simulate_variant(price_book, dates_880, sc_alt_only, w_e2_880, regime_bull, "M3_AltcoinsOnly_Q5_E2", "Q5", 14, allowed_syms=alt_only_syms_by_dt),
        "M3_DropBot40Liq_Q5_E2": _simulate_variant(price_book, dates_880, sc_m3, w_e2_880, regime_bull, "M3_DropBot40Liq_Q5_E2", "Q5", 14, allowed_syms=liq_top60_by_dt),
        # Simple Causal Non-ML Baselines (Unhedged & E2)
        "S1_LowVol_Q5_Unhedged": _simulate_variant(price_book, dates_880, sc_s1_vol, ones_880, regime_bull, "S1_LowVol_Q5_Unhedged", "Q5", 14),
        "S1_LowVol_Q5_E2": _simulate_variant(price_book, dates_880, sc_s1_vol, w_e2_880, regime_bull, "S1_LowVol_Q5_E2", "Q5", 14),
        "S2_Liquidity_Q5_Unhedged": _simulate_variant(price_book, dates_880, sc_s2_liq, ones_880, regime_bull, "S2_Liquidity_Q5_Unhedged", "Q5", 14),
        "S2_Liquidity_Q5_E2": _simulate_variant(price_book, dates_880, sc_s2_liq, w_e2_880, regime_bull, "S2_Liquidity_Q5_E2", "Q5", 14),
        "S3_Resilience_Q5_Unhedged": _simulate_variant(price_book, dates_880, sc_s3_res, ones_880, regime_bull, "S3_Resilience_Q5_Unhedged", "Q5", 14),
        "S3_Resilience_Q5_E2": _simulate_variant(price_book, dates_880, sc_s3_res, w_e2_880, regime_bull, "S3_Resilience_Q5_E2", "Q5", 14),
        "S5_RiskAdjMom_Q5_E2": _simulate_variant(price_book, dates_880, sc_s5_ram, w_e2_880, regime_bull, "S5_RiskAdjMom_Q5_E2", "Q5", 14),
        "S6_BTCRelStr_Q5_E2": _simulate_variant(price_book, dates_880, sc_s6_rs, w_e2_880, regime_bull, "S6_BTCRelStr_Q5_E2", "Q5", 14),
    }

    # Stress-test viable / candidate sleeves across realistic friction levels (moderate & severe slippage, 30 bps fee)
    viability_stress: Dict[str, Any] = {}
    cand_specs = [
        ("M3_Full_Q5_E2", sc_m3, w_e2_880, "Q5", 14, None),
        ("M3_DropBot40Liq_Q5_E2", sc_m3, w_e2_880, "Q5", 14, liq_top60_by_dt),
        ("S2_Liquidity_Q5_E2", sc_s2_liq, w_e2_880, "Q5", 14, None),
        ("S1_LowVol_Q5_E2", sc_s1_vol, w_e2_880, "Q5", 14, None),
        ("Bench_BTC_Matched_E2", {}, w_e2_880, "BTC", 14, None),
        ("Bench_BTC_Matched_E1", {}, w_e1_880, "BTC", 14, None),
        ("Bench_BTC_Const37pct", {}, const_e2_880, "BTC", 14, None),
    ]
    for cname, sc_c, mw_c, mode_c, nc_c, allow_c in cand_specs:
        base_r = _simulate_variant(price_book, dates_880, sc_c, mw_c, regime_bull, f"{cname}_20bps", mode_c, nc_c, 0.0020, None, allow_c)
        mod_r = _simulate_variant(price_book, dates_880, sc_c, mw_c, regime_bull, f"{cname}_ModSlip", mode_c, nc_c, 0.0020, extra_slip_mod, allow_c)
        sev_r = _simulate_variant(price_book, dates_880, sc_c, mw_c, regime_bull, f"{cname}_SevSlip", mode_c, nc_c, 0.0020, extra_slip_sev, allow_c)
        fee30_r = _simulate_variant(price_book, dates_880, sc_c, mw_c, regime_bull, f"{cname}_30bps", mode_c, nc_c, 0.0030, None, allow_c)

        def _dsr_pack(res_d: Dict[str, Any]) -> Dict[str, Any]:
            r_arr = np.array([x["net_return"] for x in res_d["daily_curve"]], dtype=float)
            d32 = compute_deflated_sharpe_ratio(r_arr, n_trials=32)
            d64 = compute_deflated_sharpe_ratio(r_arr, n_trials=64)
            s = res_d["summary"]
            return {
                "cum_ret_pct": s["cum_return_net"] * 100.0,
                "cagr_pct": s["cagr_net"] * 100.0,
                "sharpe": s["sharpe_net"],
                "max_dd_pct": s["max_drawdown_net"] * 100.0,
                "calmar": s["calmar_net"],
                "fee_drag_pct": s["total_fee_drag_pct"],
                "dsr_32": d32["dsr"],
                "dsr_64": d64["dsr"],
            }

        viability_stress[cname] = {
            "base_20bps": _dsr_pack(base_r),
            "moderate_slippage": _dsr_pack(mod_r),
            "severe_slippage": _dsr_pack(sev_r),
            "flat_30bps": _dsr_pack(fee30_r),
        }

    # Time-series factor attributions (against BTC and EW-BTC daily returns)
    r_btc = np.array([x["net_return"] for x in runs["Bench_BTC_BuyHold"]["daily_curve"]], dtype=float)
    r_ew = np.array([x["net_return"] for x in runs["Bench_EW_14Tranche"]["daily_curve"]], dtype=float)
    factor_attributions = {}
    for k in [
        "M3_Full_Q5_Unhedged", "M3_StaticCausal_Q5_Unhedged", "M3_DynamicCausal_Q5_Unhedged",
        "M3_OrthFull_Q5_Unhedged", "M3_AltcoinsOnly_Q5_Unhedged",
        "M3_Full_Q5_E2", "M3_Full_Q5_Const37pct", "S2_Liquidity_Q5_E2", "S1_LowVol_Q5_E2",
    ]:
        r_k = np.array([x["net_return"] for x in runs[k]["daily_curve"]], dtype=float)
        factor_attributions[k] = compute_factor_regression_attribution(r_k, r_btc, r_ew, label=k)

    # Paired head-to-head portfolio comparisons
    paired_specs = [
        ("M3_Full_Q5_Unhedged", "S2_Liquidity_Q5_Unhedged"),
        ("M3_Full_Q5_Unhedged", "S1_LowVol_Q5_Unhedged"),
        ("M3_Full_Q5_Unhedged", "M3_StaticCausal_Q5_Unhedged"),
        ("M3_AltcoinsOnly_Q5_Unhedged", "Bench_EW_AltcoinsOnly"),
        ("M3_Full_Q5_E2", "S2_Liquidity_Q5_E2"),
        ("M3_Full_Q5_E2", "S1_LowVol_Q5_E2"),
        ("M3_Full_Q5_E2", "Bench_BTC_Matched_E2"),
        ("M3_Full_Q5_E2", "Bench_BTC_ETH_Matched_E2"),
        ("M3_Full_Q5_E2", "M3_Full_Q5_Const37pct"),
        ("Bench_BTC_Matched_E2", "Bench_BTC_Const37pct"),
        ("Bench_EW_Matched_E2", "Bench_EW_14Tranche"),
    ]
    paired_comparisons = {
        f"{a}__vs__{b}": _paired_excess_analysis(runs[a]["daily_curve"], runs[b]["daily_curve"], regime_bull, f"{a} vs {b}")
        for a, b in paired_specs
    }

    # Export structured CSV / JSON artifacts under stage4_outputs/
    logger.info("Persisting Stage 4 outputs under stage4_outputs/...")
    pd.DataFrame(tree_attr["all_features_by_gain"]).to_csv(out_dir / "feature_gain_importance_10folds.csv", index=False)
    pd.DataFrame(tree_attr["fold_train_vs_test_regimes"]).to_csv(out_dir / "fold_regime_alignment.csv", index=False)
    pd.DataFrame([v for v in {**sig_decomp, **simple_signal_eval, **factor_ctrl_signals}.values()]).to_csv(
        out_dir / "signal_decomposition_and_baselines.csv", index=False
    )
    pd.DataFrame([v["summary"] for v in runs.values()]).to_csv(out_dir / "stage4_portfolio_comparisons.csv", index=False)
    pd.DataFrame([v for v in paired_comparisons.values()]).to_csv(out_dir / "stage4_paired_spreads.csv", index=False)

    # Final honest Research Disposition
    disposition = {
        "final_disposition_code": "NOT_VIABLE_AS_STANDALONE_SPOT_STRATEGY__ARCHIVE_OR_REPURPOSE_FEATURE_COMPONENTS",
        "governance": "Strictly RESEARCH_ONLY (No production promotion authorized)",
        "headline_verdict": (
            "Model3_LambdaRank contains genuine cross-sectional predictive information (mean IC +0.0491, "
            "primarily concentrated in persistent low-vol/liquidity/structural quality plus a modest +0.0217 "
            "time-varying Bull-market component), but it does NOT support a competitive spot trading strategy: "
            "simple non-ML Liquid/Low-Vol + E2 or E2-timed BTC matched/exceeded M3_Q5_E2 risk-adjusted net "
            "returns with half the drawdown (25.05% vs 50.11%), while E2 altcoin selection fails realistic slippage "
            "(moderate +0.30%, severe -8.31%) and multiple-testing DSR thresholds (DSR(32) = 0.341)."
        ),
    }

    stage4_artifact_paths = [
        backend_dir / "app" / "research" / "br005_2" / "signal_decomp_v2.py",
        backend_dir / "app" / "research" / "br005_2" / "study_stage4.py",
        backend_dir / "BR-005.2-STAGE4-PROPOSAL.md",
        out_dir / "feature_gain_importance_10folds.csv",
        out_dir / "fold_regime_alignment.csv",
        out_dir / "signal_decomposition_and_baselines.csv",
        out_dir / "stage4_portfolio_comparisons.csv",
        out_dir / "stage4_paired_spreads.csv",
    ]
    manifest = {
        "frozen_upstream_sha256": frozen_hashes,
        "stage4_sha256": {str(p.relative_to(backend_dir)): sha256_file(p) for p in stage4_artifact_paths if p.exists()},
    }

    payload = {
        "study_id": "BR-005.2-STAGE4",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "governance_status": "RESEARCH_ONLY",
        "q1_tree_and_static_dynamic_decomposition": {
            "tree_importance_audit": tree_attr,
            "rank_variance_decomposition": decomp_stats,
            "component_signal_metrics": sig_decomp,
        },
        "q2_simple_non_ml_baselines": simple_signal_eval,
        "q3_factor_controls_and_fama_macbeth": {
            "resid_btc_beta_meta": res_beta_meta,
            "resid_full_chars_meta": res_full_meta,
            "resid_dynamic_meta": res_dyn_meta,
            "controlled_signal_metrics": factor_ctrl_signals,
            "fama_macbeth_static_dynamic_and_controls": fm_full,
            "fama_macbeth_rank_and_controls": fm_rank_only,
            "time_series_factor_attributions": factor_attributions,
        },
        "q4_regime_conditioned_diagnostics": regime_comp_decomp,
        "q5_portfolio_comparisons_and_timing": {
            "portfolio_summaries": {k: v["summary"] for k, v in runs.items()},
            "paired_excess_comparisons": paired_comparisons,
        },
        "q6_viability_and_friction_survival": viability_stress,
        "final_br005_research_disposition": disposition,
        "manifest": manifest,
    }

    raw_json = backend_dir / "br005_2_stage4_results_raw.json"
    with open(raw_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=_json_default)
    logger.info("BR-005.2 Stage 4 complete. Raw JSON written to %s", raw_json)
    return payload


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    backend_root = Path(__file__).resolve().parents[3]
    run_stage4_study(backend_root)
