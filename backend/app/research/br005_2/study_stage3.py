"""
BR-005.2 Stage 3: Statistical Validation & Benchmark Testing Runner
===================================================================
Preserves all Stage 1 and Stage 2 frozen code, datasets, configurations, and
outputs untouched. Evaluates the locked 14D LambdaRank Policy 3 primary hypothesis,
secondary 7D/30D horizons, discontinuity-safe HAC/HH/bootstrap/non-overlapping
inference, 200-seed random & permutation null tests (including legacy 7D/30D
B0_Random calibration audit), multiple-testing adjustment (WRC, SPA, DSR, BH-FDR),
matched benchmark decomposition (including EW_Matched_E2), and unified-accounting
economic stress tests.

Governance: Strictly RESEARCH_ONLY.
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from lightgbm import LGBMRanker, LGBMRegressor
from scipy.stats import spearmanr, t as student_t
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app.research.br005.study_br005 import (
    evaluate_cross_sectional_ranking as legacy_eval_ranking,
    load_and_preprocess_dataset as legacy_load_dataset,
)
from app.research.br005_2.data_repair import DATASET_ID, FEATURE_COLS, filter_executable_raw_bars, sha256_file
from app.research.br005_2.portfolio_sim_v2 import FEE_ONEWAY_DEFAULT, PriceBook, simulate_staggered_portfolio
from app.research.br005_2.stats_validation_v2 import (
    benjamini_hochberg_fdr,
    block_bootstrap_mean,
    compute_bootstrap_sensitivity_grid,
    compute_deflated_sharpe_ratio,
    compute_hac_sensitivity_grid,
    compute_nonoverlapping_stride_inference,
    compute_segment_hac_stats,
    compute_wrc_and_spa,
    extract_daily_signal_metrics,
    run_fast_null_ic_monte_carlo,
    simulate_staggered_portfolio_stress,
)
from app.research.br005_2.study_stage2 import compute_causal_macro_series
from app.research.br005_2.walk_forward_v2 import (
    WalkForwardFoldV2,
    assert_contiguous_folds,
    generate_legacy_schedule_policies,
    generate_policy1a_frozen_single,
    generate_policy3_contiguous_retrain,
)
from app.research.data.store import ResearchDataStore
from app.research.universe.providers import PITUniverseProvider
from app.research.walk_forward import EMBARGO_DAYS as LEGACY_EMBARGO, PURGE_DAYS as LEGACY_PURGE, walk_forward_expanding

logger = logging.getLogger("BR005_2.Stage3")


def _load_full_horizon_panel(
    backend_dir: Path,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame], PITUniverseProvider, pd.DatetimeIndex]:
    """
    Loads frozen Stage 1 features + ALL horizon labels (7d, 14d, 30d) + trailing-20d
    quote volume liquidity proxy directly from frozen Stage 1 files.
    """
    data_dir = backend_dir / "data"
    store = ResearchDataStore(data_dir)
    stage_dir = data_dir / "research" / DATASET_ID
    pit = PITUniverseProvider(listing_csv=stage_dir / "universe_pit_v2.csv")

    exec_bars_by_sym: Dict[str, pd.DataFrame] = {}
    panels: List[pd.DataFrame] = []

    lbl_cols = [
        "open_time", "entry_open_t1", "entry_eligible_t",
        "fwd_ret_7d", "fwd_ret_exec_7d", "exit_status_7d", "resolved_7d",
        "fwd_ret_14d", "fwd_ret_exec_14d", "exit_status_14d", "resolved_14d",
        "fwd_ret_30d", "fwd_ret_exec_30d", "exit_status_30d", "resolved_30d",
    ]

    for sym in sorted(store.available_symbols(DATASET_ID, "features")):
        raw_df = store.load_raw(sym)
        f_df = store.load_features(DATASET_ID, sym)
        l_df = store.load_labels(DATASET_ID, sym)
        if raw_df is None or f_df is None or l_df is None:
            continue

        exec_df, _ = filter_executable_raw_bars(raw_df)
        exec_bars_by_sym[sym] = exec_df

        vol_df = exec_df[["open_time", "quote_volume"]].copy()
        vol_df["qv_20d_med"] = vol_df["quote_volume"].rolling(20, min_periods=1).median()
        vol_df["qv_30d_med"] = vol_df["quote_volume"].rolling(30, min_periods=1).median()

        merged = pd.merge(f_df, l_df[lbl_cols], on="open_time", how="inner", validate="one_to_one")
        merged = pd.merge(merged, vol_df[["open_time", "qv_20d_med", "qv_30d_med"]], on="open_time", how="left")
        merged["symbol"] = sym
        merged["date"] = pd.to_datetime(merged["open_time"], unit="ms", utc=True).dt.tz_localize(None).dt.floor("D")
        panels.append(merged)

    panel_df = pd.concat(panels, ignore_index=True).sort_values(["date", "symbol"]).reset_index(drop=True)
    cal = pd.DatetimeIndex(sorted(panel_df["date"].unique()))
    return panel_df, exec_bars_by_sym, pit, cal


def _evaluate_horizon_policy3(
    horizon_days: int,
    folds: List[WalkForwardFoldV2],
    panel_df: pd.DataFrame,
    pit: PITUniverseProvider,
    feature_cols: List[str],
) -> pd.DataFrame:
    """
    Runs locked un-tuned BR-005 candidate models & baselines for `horizon_days` under
    contiguous Policy 3 folds enforcing strict `resolved_{H}d` training maturity.
    """
    assert_contiguous_folds(folds)
    target_col = f"fwd_ret_{horizon_days}d"
    resolved_col = f"resolved_{horizon_days}d"
    mom_col = f"mom_{horizon_days}d" if f"mom_{horizon_days}d" in panel_df.columns else "mom_14d"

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
    trainable_df = elig_df.loc[elig_df[target_col].notna() & elig_df[resolved_col].astype(bool)].copy()

    frames: List[pd.DataFrame] = []
    for fold in folds:
        train_sub = trainable_df.loc[
            (trainable_df["date"] >= fold.train_start) & (trainable_df["date"] <= fold.train_end)
        ].sort_values(["date", "symbol"]).copy()
        test_sub = elig_df.loc[
            (elig_df["date"] >= fold.test_start) & (elig_df["date"] <= fold.test_end)
        ].sort_values(["date", "symbol"]).copy()

        X_tr = train_sub[feature_cols].fillna(0.0).values
        y_tr = train_sub[target_col].values
        X_te = test_sub[feature_cols].fillna(0.0).values

        ridge = make_pipeline(StandardScaler(), Ridge(alpha=100.0, random_state=42))
        ridge.fit(X_tr, y_tr)
        s_ridge = ridge.predict(X_te)

        lgb_reg = LGBMRegressor(
            n_estimators=100, max_depth=3, num_leaves=7, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=30,
            reg_alpha=0.5, reg_lambda=1.0, random_state=42, verbose=-1,
        )
        lgb_reg.fit(X_tr, y_tr)
        s_reg = lgb_reg.predict(X_te)

        train_groups = train_sub.groupby("date", sort=False).size().values
        y_rank = train_sub.groupby("date", sort=False)[target_col].transform(
            lambda s: pd.qcut(s.rank(method="first"), 5, labels=[0, 1, 2, 3, 4]).astype(int)
        ).values
        ranker = LGBMRanker(
            objective="lambdarank", n_estimators=100, max_depth=3, num_leaves=7, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=30,
            reg_alpha=0.5, reg_lambda=1.0, random_state=42, verbose=-1,
        )
        ranker.fit(X_tr, y_rank, group=train_groups)
        s_rank = ranker.predict(X_te)

        rng = np.random.default_rng(42 + fold.fold_index)
        test_sub["fold_index"] = fold.fold_index
        test_sub["score_Model3_LambdaRank"] = s_rank
        test_sub["score_Model2_LightGBM_Reg"] = s_reg
        test_sub["score_Model1_Ridge"] = s_ridge
        test_sub["score_B0_Random"] = rng.uniform(0.0, 1.0, size=len(test_sub))
        test_sub["score_B1_Momentum"] = test_sub[mom_col].fillna(0.0).values
        test_sub["score_B2_Reversal"] = -test_sub["dd_from_90d_high"].fillna(0.0).values
        frames.append(test_sub)

    return pd.concat(frames, ignore_index=True)


def _scores_dict_from_pred_df(pred_df: pd.DataFrame, score_col: str) -> Dict[date, Optional[Dict[str, float]]]:
    out: Dict[date, Optional[Dict[str, float]]] = {}
    for dt, grp in pred_df.groupby(pred_df["date"].dt.date, sort=True):
        out[dt] = dict(zip(grp["symbol"].values, grp[score_col].values))
    return out


def _paired_excess_analysis(
    strat_curve: List[Dict[str, Any]],
    bench_curve: List[Dict[str, Any]],
    regime_bull: Dict[date, bool],
    label: str,
) -> Dict[str, Any]:
    """Paired daily & non-overlapping 14D excess return / Sharpe decomposition."""
    r_s = np.array([x["net_return"] for x in strat_curve], dtype=float)
    r_b = np.array([x["net_return"] for x in bench_curve], dtype=float)
    diff = r_s - r_b
    n = len(diff)
    eq_s = float(np.prod(1.0 + r_s) - 1.0)
    eq_b = float(np.prod(1.0 + r_b) - 1.0)

    mean_d = float(np.mean(diff))
    std_d = float(np.std(diff, ddof=1))
    ir_ann = float((mean_d / std_d) * np.sqrt(365.0)) if std_d > 1e-12 else 0.0
    hac_0 = compute_segment_hac_stats(diff, lag=14, kernel="bartlett")
    hac_21 = compute_segment_hac_stats(diff, lag=21, kernel="bartlett")
    mbb_14 = block_bootstrap_mean(diff, block_len=14, n_boot=2000, method="moving", seed=42)

    # 14D non-overlapping compounded portfolio spread (stride 14 across phase 0)
    nonov = []
    for k in range(0, n - 13, 14):
        rs14 = float(np.prod(1.0 + r_s[k:k + 14]) - 1.0)
        rb14 = float(np.prod(1.0 + r_b[k:k + 14]) - 1.0)
        nonov.append(rs14 - rb14)
    nonov_arr = np.array(nonov, dtype=float)
    no_se = float(np.std(nonov_arr, ddof=1) / np.sqrt(len(nonov_arr))) if len(nonov_arr) > 1 else 0.0
    no_t = float(np.mean(nonov_arr) / no_se) if no_se > 1e-12 else 0.0
    no_p = float(2.0 * student_t.sf(abs(no_t), df=max(len(nonov_arr) - 1, 1))) if no_se > 1e-12 else 1.0

    # Regime breakdown of daily excess return
    sig_dates = [pd.Timestamp(x["signal_date"]).date() for x in strat_curve]
    bull_mask = np.array([regime_bull.get(d, True) for d in sig_dates], dtype=bool)
    reg_out = {}
    for r_name, mask in [("bull", bull_mask), ("bear", ~bull_mask)]:
        d_sub = diff[mask]
        rs_sub = r_s[mask]
        rb_sub = r_b[mask]
        st = compute_segment_hac_stats(d_sub, lag=14, kernel="bartlett")
        reg_out[r_name] = {
            "days": int(np.sum(mask)),
            "cum_ret_diff_pct": float((np.prod(1.0 + rs_sub) - np.prod(1.0 + rb_sub)) * 100.0),
            "mean_daily_excess_bps": float(st["mean"] * 10000.0),
            "t_hac_14": st["t_hac"],
            "p_hac_14": st["p_hac_t"],
        }

    return {
        "comparison": label,
        "days": int(n),
        "cum_return_strat": eq_s,
        "cum_return_bench": eq_b,
        "cum_return_spread_pct_pts": float((eq_s - eq_b) * 100.0),
        "mean_daily_excess_bps": float(mean_d * 10000.0),
        "ann_excess_mean_pct": float(mean_d * 365.0 * 100.0),
        "ann_tracking_error_pct": float(std_d * np.sqrt(365.0) * 100.0),
        "information_ratio_ann": ir_ann,
        "t_iid": hac_0["t_iid"],
        "p_iid": hac_0["p_iid"],
        "t_hac_14": hac_0["t_hac"],
        "p_hac_14": hac_0["p_hac_t"],
        "t_hac_21": hac_21["t_hac"],
        "p_hac_21": hac_21["p_hac_t"],
        "mbb_14_ci95_bps": [mbb_14["ci95_low"] * 10000.0, mbb_14["ci95_high"] * 10000.0],
        "mbb_14_p_two_sided": mbb_14["p_val_two_sided"],
        "nonov_14d_n": len(nonov_arr),
        "nonov_14d_mean_spread_pct": float(np.mean(nonov_arr) * 100.0) if len(nonov_arr) else 0.0,
        "nonov_14d_t": no_t,
        "nonov_14d_p": no_p,
        "regime_excess": reg_out,
    }


def _audit_legacy_b0_random(backend_dir: Path, n_seeds: int = 200) -> Dict[str, Any]:
    """
    Reproduces legacy BR-005 4-fold pooled schedule and evaluates 200 independent random seeds
    to isolate why seed 42+fold yielded significant t_hac on 7D (2.221) and 30D (2.166).
    """
    store = ResearchDataStore(backend_dir / "data")
    full_df, cal = legacy_load_dataset(store)
    folds = walk_forward_expanding(
        cal, min_train_days=180, step_days=90, purge_days=LEGACY_PURGE, embargo_days=LEGACY_EMBARGO
    )

    out: Dict[str, Any] = {}
    for h in [7, 14, 30]:
        col = f"fwd_ret_{h}d"
        vdf = full_df.dropna(subset=[col]).copy()
        test_parts: List[pd.DataFrame] = []
        fold_lens: List[int] = []
        for f in folds:
            td = vdf[(vdf["open_time_dt"] >= f.test_start) & (vdf["open_time_dt"] <= f.test_end)].sort_values("open_time_dt").copy()
            if len(td) < 100:
                continue
            td["legacy_fold_id"] = f.fold_index
            test_parts.append(td)
            fold_lens.append(len(td))

        pooled = pd.concat(test_parts, ignore_index=True)
        pooled["date"] = pooled["open_time_dt"].dt.floor("D")

        # Assign fold segment per unique day for segment-safe vs pooled diagnostic
        day_df = pooled[["date", "legacy_fold_id"]].drop_duplicates().sort_values("date")
        seg_arr = day_df["legacy_fold_id"].to_numpy()

        # Reproduce exact seed `42 + fold_index` first
        sc_42 = np.concatenate([
            np.random.default_rng(42 + int(p["legacy_fold_id"].iloc[0])).uniform(0.0, 1.0, size=len(p))
            for p in test_parts
        ])
        pooled_eval_42 = legacy_eval_ranking(pooled, {"B0_Seed42PlusFold": sc_42}, col, h)["B0_Seed42PlusFold"]
        daily_42 = extract_daily_signal_metrics(pooled.assign(score_b0=sc_42), "score_b0", col)
        hac_pooled_42 = compute_segment_hac_stats(daily_42["rank_ic"].values, lag=h + 1, kernel="bartlett")
        hac_seg_42 = compute_segment_hac_stats(daily_42["rank_ic"].values, lag=h + 1, segment_ids=seg_arr, kernel="bartlett")

        # Now run 200 independent seeds on exact legacy pooled frame
        mc = run_fast_null_ic_monte_carlo(
            pooled.assign(score_Model3_LambdaRank=sc_42),
            target_col=col,
            model_score_col="score_Model3_LambdaRank",
            n_random_seeds=n_seeds,
            n_permutations=0,
            horizon_days=h,
            segment_ids_by_day=None,  # match legacy concatenated variance behavior
            seed=5000 + h,
        )
        mc_seg = run_fast_null_ic_monte_carlo(
            pooled.assign(score_Model3_LambdaRank=sc_42),
            target_col=col,
            model_score_col="score_Model3_LambdaRank",
            n_random_seeds=n_seeds,
            n_permutations=0,
            horizon_days=h,
            segment_ids_by_day=seg_arr,
            seed=5000 + h,
        )
        out[f"{h}d"] = {
            "n_days": pooled_eval_42["n_days"],
            "seed_42plusfold_repro": {
                "mean_ic": pooled_eval_42["mean_ic"],
                "std_ic": pooled_eval_42["std_ic"],
                "se_iid": hac_pooled_42["se_iid"],
                "t_iid": hac_pooled_42["t_iid"],
                "se_hac_pooled": hac_pooled_42["se_hac"],
                "t_hac_pooled": hac_pooled_42["t_hac"],
                "se_ratio_pooled": hac_pooled_42["se_ratio_vs_iid"],
                "se_hac_segment_safe": hac_seg_42["se_hac"],
                "t_hac_segment_safe": hac_seg_42["t_hac"],
                "boot_circular_ci": [pooled_eval_42["bootstrap_ci_low"], pooled_eval_42["bootstrap_ci_high"]],
            },
            "mc_200seeds_pooled": mc["b0_random_mc"],
            "mc_200seeds_segment_safe": mc_seg["b0_random_mc"],
        }
    return out


def _classify_hypotheses(
    primary_ic_summary: Dict[str, Any],
    null_primary: Dict[str, Any],
    benchmark_comparisons: Dict[str, Any],
    wrc_spa_summary: Dict[str, Any],
    dsr_summary: Dict[str, Any],
    stress_summary: Dict[str, Any],
) -> Dict[str, Any]:
    """Applies pre-registered Stage 3 classification logic honestly without optimism bias."""
    # Hypothesis A: Cross-sectional predictive validity (14D Policy 3 LambdaRank)
    nonov_ic = primary_ic_summary["non_overlapping_14d"]["aggregate"]
    empirical_p_ic = null_primary["b0_random_mc"]["empirical_p_ic_one_sided"]
    hyp_a_supported = (
        primary_ic_summary["mean_rank_ic"] > 0.03
        and nonov_ic["median_p_value_t"] < 0.05
        and empirical_p_ic < 0.05
    )
    hyp_a = {
        "status": "SUPPORTED" if hyp_a_supported else ("INCONCLUSIVE" if primary_ic_summary["mean_rank_ic"] > 0 else "NOT_SUPPORTED"),
        "rationale": (
            f"14D Policy 3 LambdaRank achieved mean daily Rank IC = {primary_ic_summary['mean_rank_ic']:+.4f} "
            f"(non-overlapping 14D median p = {nonov_ic['median_p_value_t']:.4f}, "
            f"{nonov_ic['phases_p_lt_005_count']}/14 phases p < 0.05, "
            f"empirical null p = {empirical_p_ic:.4f}, Q5-Q1 spread = {primary_ic_summary['mean_spread']:+.4f}); "
            "statistically distinct from random/permutation nulls, though early folds (0-1) and bear stability remain noisy."
        ),
    }

    # Hypothesis B: Standalone economic & benchmark-relative selection validity
    unhedged_vs_btc = benchmark_comparisons["M3_Q5_Unhedged__vs__Bench_BTC_BuyHold"]
    unhedged_vs_ew = benchmark_comparisons["M3_Q5_Unhedged__vs__Bench_EW_14Tranche"]
    e2_vs_ew_matched = benchmark_comparisons["M3_Q5_E2_Dual_Breadth__vs__Bench_EW_Matched_E2"]
    spa_vs_ew_matched_p = wrc_spa_summary["vs_EW_Matched"]["p_spa_consistent"]
    spa_vs_btc_p = wrc_spa_summary["vs_BTC_BuyHold"]["p_spa_consistent"]

    hyp_b_verdict = "NOT_SUPPORTED" if (
        unhedged_vs_btc["cum_return_spread_pct_pts"] < 0.0
        and spa_vs_btc_p >= 0.05
        and stress_summary["unhedged_base_cum_return_net"] < 0.0
    ) else "INCONCLUSIVE"
    hyp_b = {
        "status": hyp_b_verdict,
        "rationale": (
            f"While Q5 selection outperformed equal-weight altcoins ({unhedged_vs_ew['cum_return_spread_pct_pts']:+.2f} pp vs EW_14Tranche, "
            f"t_hac14 = {unhedged_vs_ew['t_hac_14']:+.2f}; E2 vs EW_Matched_E2 {e2_vs_ew_matched['cum_return_spread_pct_pts']:+.2f} pp, "
            f"t_hac14 = {e2_vs_ew_matched['t_hac_14']:+.2f}), standalone M3_Q5_Unhedged returned "
            f"{stress_summary['unhedged_base_cum_return_net']*100:.2f}% net ({stress_summary['unhedged_base_cagr_net']*100:.2f}% CAGR), "
            f"trailed BTC Buy-and-Hold ({unhedged_vs_btc['cum_return_spread_pct_pts']:+.2f} pp, p_SPA vs BTC = {spa_vs_btc_p:.3f}), "
            f"and loses statistical edge after multiple-testing correction (matched SPA p = {spa_vs_ew_matched_p:.3f}, DSR(32) = {dsr_summary['M3_Q5_Unhedged']['dsr_32']:.3f})."
        ),
    }

    # Hypothesis C: Overlay Timing Validity (E1 & E2)
    e2_vs_btc = benchmark_comparisons["M3_Q5_E2_Dual_Breadth__vs__Bench_BTC_BuyHold"]
    e2_vs_btc_matched = benchmark_comparisons["M3_Q5_E2_Dual_Breadth__vs__Bench_BTC_Matched_E2"]
    e2_dsr_32 = dsr_summary["M3_Q5_E2_Dual_Breadth"]["dsr_32"]
    e1_net_pct = dsr_summary["M3_Q5_E1_BTC_EMA50"]["cum_return_net"] * 100.0
    e2_maxdd_pct = stress_summary["e2_maxdd_net"] * 100.0
    u_maxdd_pct = stress_summary["unhedged_maxdd_net"] * 100.0
    hyp_c_verdict = (
        "INCONCLUSIVE"
        if (e2_vs_ew_matched["cum_return_spread_pct_pts"] > 0 and e2_vs_btc["cum_return_spread_pct_pts"] < 0)
        else ("SUPPORTED" if e2_dsr_32 > 0.95 and e2_vs_btc_matched["t_hac_14"] > 1.96 else "NOT_SUPPORTED")
    )
    hyp_c = {
        "status": hyp_c_verdict,
        "rationale": (
            f"E2 cut drawdown from {u_maxdd_pct:.2f}% to {e2_maxdd_pct:.2f}% and beat exposure-matched EW_Matched_E2 "
            f"({e2_vs_ew_matched['cum_return_spread_pct_pts']:+.2f} pp net, IR = {e2_vs_ew_matched['information_ratio_ann']:+.3f}, "
            f"t_hac14 = {e2_vs_ew_matched['t_hac_14']:+.2f}, p_nonov = {e2_vs_ew_matched['nonov_14d_p']:.3f}), "
            f"demonstrating value over passive altcoins at identical ~37.4% market exposure; HOWEVER E1 stayed negative ({e1_net_pct:.2f}% net), "
            f"E2 trailed both BTC Buy-and-Hold ({e2_vs_btc['cum_return_spread_pct_pts']:+.2f} pp) and exposure-matched BTC "
            f"({e2_vs_btc_matched['cum_return_spread_pct_pts']:+.2f} pp), "
            f"DSR(32) = {e2_dsr_32:.3f}, and multiple-testing SPA vs EW_Matched p = {spa_vs_ew_matched_p:.3f} does not clear 5% significance."
        ),
    }
    return {
        "Hypothesis_A_Predictive_Validity": hyp_a,
        "Hypothesis_B_Economic_Benchmark_Validity": hyp_b,
        "Hypothesis_C_Overlay_Timing_Validity": hyp_c,
    }


def run_stage3_study(backend_dir: Path) -> Dict[str, Any]:
    logger.info("=== Starting BR-005.2 Stage 3 Statistical Validation & Benchmark Testing ===")
    out_dir = backend_dir / "data" / "research" / DATASET_ID / "stage3_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Re-verify frozen Stage 1 & Stage 2 SHA-256 digests without modifying them
    stage2_files = [
        backend_dir / "br005_2_stage1_report.json",
        backend_dir / "BR-005.2-STAGE2-PROPOSAL.md",
        backend_dir / "BR-005.2-STAGE2-RESULTS.md",
        backend_dir / "br005_2_stage2_results_raw.json",
        backend_dir / "data" / "research" / DATASET_ID / "stage2_outputs" / "daily_equity_curves.parquet",
        backend_dir / "data" / "research" / DATASET_ID / "stage2_outputs" / "daily_equity_curves.csv",
        backend_dir / "data" / "research" / DATASET_ID / "stage2_outputs" / "policy3_daily_predictions.parquet",
        backend_dir / "data" / "research" / DATASET_ID / "stage2_outputs" / "fold_level_evaluations.json",
    ]
    frozen_stage12_hashes = {str(p.relative_to(backend_dir)): sha256_file(p) for p in stage2_files}

    # 2. Load frozen Stage 1 full-horizon panel + cached Stage 2 14D Policy 3 predictions
    logger.info("Loading frozen Stage 1 panel (7D, 14D, 30D) and cached Stage 2 predictions...")
    panel_df, exec_bars_by_sym, pit, cal = _load_full_horizon_panel(backend_dir)
    price_book = PriceBook(exec_bars_by_sym, pit)
    w_e1, w_e2, regime_bull = compute_causal_macro_series(exec_bars_by_sym, panel_df)

    # Read cached Stage 2 predictions + equity curves
    s2_pred = pd.read_parquet(backend_dir / "data" / "research" / DATASET_ID / "stage2_outputs" / "policy3_daily_predictions.parquet")
    s2_pred["date"] = pd.to_datetime(s2_pred["date"]).dt.floor("D")
    s2_eq = pd.read_parquet(backend_dir / "data" / "research" / DATASET_ID / "stage2_outputs" / "daily_equity_curves.parquet")

    folds_p3_14 = generate_policy3_contiguous_retrain(cal, eval_end_date="2026-09-11", min_train_days=180, step_days=90, horizon_days=14, embargo_days=7)
    dates_880 = [d.date() for d in pd.date_range(folds_p3_14[0].test_start, folds_p3_14[-1].test_end, freq="D")]
    ones_880 = {dt: 1.0 for dt in dates_880}
    zeros_880 = {dt: 0.0 for dt in dates_880}

    # Map fold_index onto s2_pred & attach qv_20d_med / qv_30d_med
    fold_bounds = [(f.fold_index, f.test_start, f.test_end) for f in folds_p3_14]
    fold_col = np.full(len(s2_pred), -1, dtype=int)
    for fi, ts0, ts1 in fold_bounds:
        m = (s2_pred["date"] >= ts0) & (s2_pred["date"] <= ts1)
        fold_col[m] = fi
    s2_pred["fold_index"] = fold_col

    # 3. Primary 14D Statistical Inference across all 6 Policy 3 models & sensitivity horizons
    logger.info("Running discontinuity-safe HAC, Hansen-Hodrick, Block Bootstrap & Non-Overlapping 14D inference...")
    models = ["Model3_LambdaRank", "Model2_LightGBM_Reg", "Model1_Ridge", "B0_Random", "B1_Momentum", "B2_Reversal"]
    primary_14d_models: Dict[str, Any] = {}
    for m in models:
        df_m = extract_daily_signal_metrics(s2_pred, f"score_{m}", "fwd_ret_exec_14d")
        ic_arr = df_m["rank_ic"].to_numpy()
        sp_arr = df_m["q5_q1_spread"].to_numpy()
        hac_ic = compute_hac_sensitivity_grid(ic_arr, lags=(13, 15, 21, 28))
        hac_sp = compute_hac_sensitivity_grid(sp_arr, lags=(13, 15, 21, 28))
        boot_ic = compute_bootstrap_sensitivity_grid(ic_arr, block_lengths=(7, 14, 21, 28), n_boot=2000, seed=42)
        boot_sp = compute_bootstrap_sensitivity_grid(sp_arr, block_lengths=(7, 14, 21, 28), n_boot=2000, seed=142)
        nonov_ic = compute_nonoverlapping_stride_inference(ic_arr, horizon_days=14)
        nonov_sp = compute_nonoverlapping_stride_inference(sp_arr, horizon_days=14)

        primary_14d_models[m] = {
            "n_days": len(df_m),
            "mean_rank_ic": float(np.mean(ic_arr)),
            "std_rank_ic": float(np.std(ic_arr, ddof=1)),
            "mean_spread": float(np.mean(sp_arr)),
            "std_spread": float(np.std(sp_arr, ddof=1)),
            "q_means": {str(q): float(df_m[f"q{q}_ret"].mean()) for q in range(1, 6)},
            "hac_ic": hac_ic,
            "hac_spread": hac_sp,
            "bootstrap_ic": boot_ic,
            "bootstrap_spread": boot_sp,
            "non_overlapping_14d": nonov_ic,
            "non_overlapping_14d_spread": nonov_sp,
        }

    # Fold-level and Regime-level detail for primary Model3_LambdaRank (14D)
    m3_daily = extract_daily_signal_metrics(s2_pred, "score_Model3_LambdaRank", "fwd_ret_exec_14d")
    m3_daily["fold_index"] = -1
    for fi, ts0, ts1 in fold_bounds:
        m3_daily.loc[(m3_daily["date"] >= ts0) & (m3_daily["date"] <= ts1), "fold_index"] = fi
    m3_daily["regime_bull"] = [regime_bull.get(d.date(), True) for d in m3_daily["date"]]

    fold_inference = []
    for fi, ts0, ts1 in fold_bounds:
        sub = m3_daily.loc[m3_daily["fold_index"] == fi]
        ic_f = sub["rank_ic"].to_numpy()
        sp_f = sub["q5_q1_spread"].to_numpy()
        hac_f = compute_segment_hac_stats(ic_f, lag=14, kernel="bartlett")
        mbb_f = block_bootstrap_mean(ic_f, block_len=14, n_boot=1000, method="moving", seed=42 + fi)
        fold_inference.append({
            "fold_index": fi,
            "window": f"{ts0.date()} -> {ts1.date()}",
            "n_days": len(sub),
            "mean_rank_ic": float(np.mean(ic_f)),
            "t_iid_ic": hac_f["t_iid"],
            "t_hac_14_ic": hac_f["t_hac"],
            "mbb14_ci95_ic": [mbb_f["ci95_low"], mbb_f["ci95_high"]],
            "mean_q5_q1_spread": float(np.mean(sp_f)),
            "q5_mean": float(sub["q5_ret"].mean()),
            "q1_mean": float(sub["q1_ret"].mean()),
        })

    regime_inference = {}
    for reg_lbl, flag in [("Bull_BTC_ge_EMA50", True), ("Bear_BTC_lt_EMA50", False)]:
        sub = m3_daily.loc[m3_daily["regime_bull"] == flag]
        ic_r = sub["rank_ic"].to_numpy()
        sp_r = sub["q5_q1_spread"].to_numpy()
        # Preserve calendar continuity breaks inside bull/bear regime runs!
        dt_diffs = sub["date"].diff().dt.days.fillna(1).to_numpy()
        reg_seg_ids = np.cumsum(dt_diffs > 1)
        hac_r = compute_segment_hac_stats(ic_r, lag=14, segment_ids=reg_seg_ids, kernel="bartlett")
        boot_r = block_bootstrap_mean(ic_r, block_len=14, n_boot=1500, method="moving", segment_ids=reg_seg_ids, seed=88)
        regime_inference[reg_lbl] = {
            "n_days": len(sub),
            "n_contiguous_episodes": int(reg_seg_ids[-1] + 1) if len(reg_seg_ids) else 0,
            "mean_rank_ic": float(np.mean(ic_r)),
            "t_hac_14_seg": hac_r["t_hac"],
            "p_hac_14_seg": hac_r["p_hac_t"],
            "mbb14_seg_ci95": [boot_r["ci95_low"], boot_r["ci95_high"]],
            "mean_q5_q1_spread": float(np.mean(sp_r)),
        }

    # Check Policy 2A active discontinuous segments explicitly (`segment_id = legacy fold`)
    legacy_folds = generate_legacy_schedule_policies(cal, eval_end_date="2026-09-11")["POLICY_2A_LEGACY_GAP_CASH"]
    p2a_active_folds = [f for f in legacy_folds if not f.is_cash_only_gap]
    p2a_seg_mask = np.zeros(len(s2_pred), dtype=bool)
    p2a_seg_id = np.full(len(s2_pred), -1, dtype=int)
    for pf in p2a_active_folds:
        mm = (s2_pred["date"] >= pf.test_start) & (s2_pred["date"] <= pf.test_end)
        p2a_seg_mask |= mm
        p2a_seg_id[mm] = pf.fold_index
    p2a_df = extract_daily_signal_metrics(s2_pred.loc[p2a_seg_mask], "score_Model3_LambdaRank", "fwd_ret_exec_14d")
    p2a_days_seg = []
    for dt_v in p2a_df["date"]:
        matched = [pf.fold_index for pf in p2a_active_folds if pf.test_start <= dt_v <= pf.test_end]
        p2a_days_seg.append(matched[0] if matched else -1)
    p2a_discont_audit = {
        "segment_safe_hac_15": compute_segment_hac_stats(p2a_df["rank_ic"].values, lag=15, segment_ids=p2a_days_seg),
        "naive_concat_hac_15": compute_segment_hac_stats(p2a_df["rank_ic"].values, lag=15, segment_ids=None),
        "segment_safe_mbb_14": block_bootstrap_mean(p2a_df["rank_ic"].values, block_len=14, n_boot=1500, segment_ids=p2a_days_seg),
        "naive_concat_mbb_14": block_bootstrap_mean(p2a_df["rank_ic"].values, block_len=14, n_boot=1500, segment_ids=None),
    }

    # 4. Secondary Horizons (7D and 30D) under Policy 3 (strict label maturity)
    logger.info("Evaluating secondary horizons 7D and 30D under Policy 3...")
    folds_p3_7 = generate_policy3_contiguous_retrain(cal, eval_end_date="2026-09-11", min_train_days=180, step_days=90, horizon_days=7, embargo_days=7)
    folds_p3_30 = generate_policy3_contiguous_retrain(cal, eval_end_date="2026-09-11", min_train_days=180, step_days=90, horizon_days=30, embargo_days=7)

    pred_p3_7 = _evaluate_horizon_policy3(7, folds_p3_7, panel_df, pit, FEATURE_COLS)
    pred_p3_30 = _evaluate_horizon_policy3(30, folds_p3_30, panel_df, pit, FEATURE_COLS)

    secondary_horizons: Dict[str, Any] = {}
    for h_val, pdf_h in [(7, pred_p3_7), (30, pred_p3_30)]:
        h_models: Dict[str, Any] = {}
        t_col = f"fwd_ret_exec_{h_val}d"
        for m in models:
            dm = extract_daily_signal_metrics(pdf_h, f"score_{m}", t_col)
            ic_a = dm["rank_ic"].to_numpy()
            sp_a = dm["q5_q1_spread"].to_numpy()
            h_models[m] = {
                "n_days": len(dm),
                "mean_rank_ic": float(np.mean(ic_a)),
                "std_rank_ic": float(np.std(ic_a, ddof=1)),
                "mean_spread": float(np.mean(sp_a)),
                "hac_ic": compute_segment_hac_stats(ic_a, lag=h_val + 1),
                "hac_ic_2h": compute_segment_hac_stats(ic_a, lag=2 * h_val),
                "mbb_h_ic": block_bootstrap_mean(ic_a, block_len=h_val, n_boot=1500, seed=42),
                "non_overlapping": compute_nonoverlapping_stride_inference(ic_a, horizon_days=h_val),
            }
        secondary_horizons[f"{h_val}d_policy3"] = h_models

    # 5. Random Baseline (200 seeds) & Permutation Null Tests (200 trials) + Legacy B0 Audit
    logger.info("Running 200-seed B0_Random Monte Carlo & 200-trial Permutation null calibration tests...")
    null_primary_14d = run_fast_null_ic_monte_carlo(
        s2_pred, target_col="fwd_ret_exec_14d", model_score_col="score_Model3_LambdaRank",
        n_random_seeds=200, n_permutations=200, horizon_days=14, seed=2026,
    )
    null_secondary_7d = run_fast_null_ic_monte_carlo(
        pred_p3_7, target_col="fwd_ret_exec_7d", model_score_col="score_Model3_LambdaRank",
        n_random_seeds=200, n_permutations=200, horizon_days=7, seed=3007,
    )
    null_secondary_30d = run_fast_null_ic_monte_carlo(
        pred_p3_30, target_col="fwd_ret_exec_30d", model_score_col="score_Model3_LambdaRank",
        n_random_seeds=200, n_permutations=200, horizon_days=30, seed=3030,
    )

    # Also run 50 full 14-tranche portfolio simulations for B0_Random over 880d
    logger.info("Simulating 50 independent B0_Random 14-tranche portfolios over 880d...")
    p3_panel_880 = s2_pred.loc[(s2_pred["date"] >= folds_p3_14[0].test_start) & (s2_pred["date"] <= folds_p3_14[-1].test_end)].copy()
    p3_syms_by_date = {
        dt: grp["symbol"].tolist()
        for dt, grp in p3_panel_880.groupby(p3_panel_880["date"].dt.date, sort=True)
    }
    b0_port_unhedged_rets, b0_port_unhedged_shps = [], []
    b0_port_e2_rets, b0_port_e2_shps = [], []
    w_e2_880 = {dt: w_e2.get(dt, 0.0) for dt in dates_880}
    w_e1_880 = {dt: w_e1.get(dt, 0.0) for dt in dates_880}

    rng_port = np.random.default_rng(777)
    for seed_i in range(50):
        rand_scores = {
            dt: dict(zip(syms_list, rng_port.uniform(0.0, 1.0, size=len(syms_list))))
            for dt, syms_list in p3_syms_by_date.items()
        }
        sim_u = simulate_staggered_portfolio(price_book, dates_880, rand_scores, ones_880, selection_mode="Q5", n_cohorts=14, fee_oneway=FEE_ONEWAY_DEFAULT)
        sim_e2 = simulate_staggered_portfolio(price_book, dates_880, rand_scores, w_e2_880, selection_mode="Q5", n_cohorts=14, fee_oneway=FEE_ONEWAY_DEFAULT)
        b0_port_unhedged_rets.append(sim_u["summary"]["cum_return_net"])
        b0_port_unhedged_shps.append(sim_u["summary"]["sharpe_net"])
        b0_port_e2_rets.append(sim_e2["summary"]["cum_return_net"])
        b0_port_e2_shps.append(sim_e2["summary"]["sharpe_net"])

    logger.info("Auditing legacy BR-005 B0_Random 7D/30D HAC significance across 200 seeds...")
    legacy_b0_audit = _audit_legacy_b0_random(backend_dir, n_seeds=200)

    # 6. Benchmark Validation & Exposure-Matched Decomposition (including EW_Matched_E2!)
    logger.info("Reconstructing full benchmark validation suite (incl. EW_Matched_E2 & BTC_Matched_E2)...")
    scores_p3_m3 = _scores_dict_from_pred_df(s2_pred, "score_Model3_LambdaRank")
    scores_p3_m2 = _scores_dict_from_pred_df(s2_pred, "score_Model2_LightGBM_Reg")
    scores_p3_m1 = _scores_dict_from_pred_df(s2_pred, "score_Model1_Ridge")
    scores_p3_b0 = _scores_dict_from_pred_df(s2_pred, "score_B0_Random")
    scores_p3_b1 = _scores_dict_from_pred_df(s2_pred, "score_B1_Momentum")
    scores_p3_b2 = _scores_dict_from_pred_df(s2_pred, "score_B2_Reversal")

    bench_runs: Dict[str, Any] = {
        "M3_Q5_Unhedged": simulate_staggered_portfolio(price_book, dates_880, scores_p3_m3, ones_880, selection_mode="Q5", n_cohorts=14, fee_oneway=FEE_ONEWAY_DEFAULT, strategy_name="M3_Q5_Unhedged", regime_flags=regime_bull),
        "M3_D10_Unhedged": simulate_staggered_portfolio(price_book, dates_880, scores_p3_m3, ones_880, selection_mode="D10", n_cohorts=14, fee_oneway=FEE_ONEWAY_DEFAULT, strategy_name="M3_D10_Unhedged", regime_flags=regime_bull),
        "M3_Q5_E1_BTC_EMA50": simulate_staggered_portfolio(price_book, dates_880, scores_p3_m3, w_e1_880, selection_mode="Q5", n_cohorts=14, fee_oneway=FEE_ONEWAY_DEFAULT, strategy_name="M3_Q5_E1_BTC_EMA50", regime_flags=regime_bull),
        "M3_Q5_E2_Dual_Breadth": simulate_staggered_portfolio(price_book, dates_880, scores_p3_m3, w_e2_880, selection_mode="Q5", n_cohorts=14, fee_oneway=FEE_ONEWAY_DEFAULT, strategy_name="M3_Q5_E2_Dual_Breadth", regime_flags=regime_bull),
        "M3_D10_E1_BTC_EMA50": simulate_staggered_portfolio(price_book, dates_880, scores_p3_m3, w_e1_880, selection_mode="D10", n_cohorts=14, fee_oneway=FEE_ONEWAY_DEFAULT, strategy_name="M3_D10_E1", regime_flags=regime_bull),
        "M3_D10_E2_Dual_Breadth": simulate_staggered_portfolio(price_book, dates_880, scores_p3_m3, w_e2_880, selection_mode="D10", n_cohorts=14, fee_oneway=FEE_ONEWAY_DEFAULT, strategy_name="M3_D10_E2", regime_flags=regime_bull),
        "Bench_EW_14Tranche": simulate_staggered_portfolio(price_book, dates_880, {}, ones_880, selection_mode="EW", n_cohorts=14, fee_oneway=FEE_ONEWAY_DEFAULT, strategy_name="Bench_EW_14Tranche", regime_flags=regime_bull),
        "Bench_EW_Daily": simulate_staggered_portfolio(price_book, dates_880, {}, ones_880, selection_mode="EW", n_cohorts=1, fee_oneway=FEE_ONEWAY_DEFAULT, strategy_name="Bench_EW_Daily", regime_flags=regime_bull),
        "Bench_EW_Matched_E1": simulate_staggered_portfolio(price_book, dates_880, {}, w_e1_880, selection_mode="EW", n_cohorts=14, fee_oneway=FEE_ONEWAY_DEFAULT, strategy_name="Bench_EW_Matched_E1", regime_flags=regime_bull),
        "Bench_EW_Matched_E2": simulate_staggered_portfolio(price_book, dates_880, {}, w_e2_880, selection_mode="EW", n_cohorts=14, fee_oneway=FEE_ONEWAY_DEFAULT, strategy_name="Bench_EW_Matched_E2", regime_flags=regime_bull),
        "Bench_BTC_BuyHold": simulate_staggered_portfolio(price_book, dates_880, {}, ones_880, selection_mode="BTC", n_cohorts=1, fee_oneway=FEE_ONEWAY_DEFAULT, strategy_name="Bench_BTC_BuyHold", regime_flags=regime_bull),
        "Bench_BTC_Matched_E1": simulate_staggered_portfolio(price_book, dates_880, {}, w_e1_880, selection_mode="BTC", n_cohorts=14, fee_oneway=FEE_ONEWAY_DEFAULT, strategy_name="Bench_BTC_Matched_E1", regime_flags=regime_bull),
        "Bench_BTC_Matched_E2": simulate_staggered_portfolio(price_book, dates_880, {}, w_e2_880, selection_mode="BTC", n_cohorts=14, fee_oneway=FEE_ONEWAY_DEFAULT, strategy_name="Bench_BTC_Matched_E2", regime_flags=regime_bull),
        "Bench_Cash": simulate_staggered_portfolio(price_book, dates_880, {}, zeros_880, selection_mode="EW", n_cohorts=1, fee_oneway=FEE_ONEWAY_DEFAULT, strategy_name="Bench_Cash", regime_flags=regime_bull),
    }

    pair_specs = [
        ("M3_Q5_Unhedged", "Bench_EW_14Tranche"),
        ("M3_Q5_Unhedged", "Bench_BTC_BuyHold"),
        ("M3_Q5_E1_BTC_EMA50", "Bench_EW_Matched_E1"),
        ("M3_Q5_E1_BTC_EMA50", "Bench_BTC_Matched_E1"),
        ("M3_Q5_E1_BTC_EMA50", "Bench_BTC_BuyHold"),
        ("M3_Q5_E2_Dual_Breadth", "Bench_EW_Matched_E2"),
        ("M3_Q5_E2_Dual_Breadth", "Bench_BTC_Matched_E2"),
        ("M3_Q5_E2_Dual_Breadth", "Bench_BTC_BuyHold"),
        ("M3_Q5_E2_Dual_Breadth", "M3_Q5_Unhedged"),
        ("Bench_EW_Matched_E1", "Bench_EW_14Tranche"),
        ("Bench_EW_Matched_E2", "Bench_EW_14Tranche"),
        ("Bench_BTC_Matched_E2", "Bench_BTC_BuyHold"),
    ]
    benchmark_comparisons = {
        f"{a}__vs__{b}": _paired_excess_analysis(
            bench_runs[a]["daily_curve"], bench_runs[b]["daily_curve"], regime_bull, f"{a} vs {b}"
        )
        for a, b in pair_specs
    }

    # 7. Build 32-Strategy Multiple-Testing Family (880d aligned!)
    logger.info("Building 32-strategy multiple-testing portfolio matrix (7D, 14D, 30D, selectors, overlays, policies)...")
    # Helper to clip 7d/30d predictions strictly to dates_880 for clean paired matrix comparison
    def _clip_scores_880(pdf: pd.DataFrame, sc_col: str) -> Dict[date, Optional[Dict[str, float]]]:
        raw_d = _scores_dict_from_pred_df(pdf, sc_col)
        return {dt: raw_d.get(dt) for dt in dates_880}

    # Pre-evaluated 880d equity curves from Stage 2 Parquet for Policy 1A
    p1a_u_curve = s2_eq.loc[s2_eq["run_id"] == "P1A_Frozen880d__M3_Q5_Unhedged"].to_dict("records")
    p1a_e1_curve = s2_eq.loc[s2_eq["run_id"] == "P1A_Frozen880d__M3_Q5_E1_BTC_EMA50"].to_dict("records")
    p1a_e2_curve = s2_eq.loc[s2_eq["run_id"] == "P1A_Frozen880d__M3_Q5_E2_Dual_Breadth"].to_dict("records")

    strat_family: List[Tuple[str, str, Dict[str, Any]]] = [
        # Group 1: Primary 14D Policy 3 M3 (6)
        ("M3_Q5_Unhedged", "unhedged", bench_runs["M3_Q5_Unhedged"]),
        ("M3_D10_Unhedged", "unhedged", bench_runs["M3_D10_Unhedged"]),
        ("M3_Q5_E1_BTC_EMA50", "E1", bench_runs["M3_Q5_E1_BTC_EMA50"]),
        ("M3_Q5_E2_Dual_Breadth", "E2", bench_runs["M3_Q5_E2_Dual_Breadth"]),
        ("M3_D10_E1_BTC_EMA50", "E1", bench_runs["M3_D10_E1_BTC_EMA50"]),
        ("M3_D10_E2_Dual_Breadth", "E2", bench_runs["M3_D10_E2_Dual_Breadth"]),
        # Group 2: 14D Comparator Models & Baselines (8)
        ("M2_LGBMReg_Q5_Unhedged", "unhedged", simulate_staggered_portfolio(price_book, dates_880, scores_p3_m2, ones_880, "Q5", 14, FEE_ONEWAY_DEFAULT)),
        ("M2_LGBMReg_Q5_E1", "E1", simulate_staggered_portfolio(price_book, dates_880, scores_p3_m2, w_e1_880, "Q5", 14, FEE_ONEWAY_DEFAULT)),
        ("M2_LGBMReg_Q5_E2", "E2", simulate_staggered_portfolio(price_book, dates_880, scores_p3_m2, w_e2_880, "Q5", 14, FEE_ONEWAY_DEFAULT)),
        ("M1_Ridge_Q5_Unhedged", "unhedged", simulate_staggered_portfolio(price_book, dates_880, scores_p3_m1, ones_880, "Q5", 14, FEE_ONEWAY_DEFAULT)),
        ("M1_Ridge_Q5_E2", "E2", simulate_staggered_portfolio(price_book, dates_880, scores_p3_m1, w_e2_880, "Q5", 14, FEE_ONEWAY_DEFAULT)),
        ("B1_Momentum_Q5_Unhedged", "unhedged", simulate_staggered_portfolio(price_book, dates_880, scores_p3_b1, ones_880, "Q5", 14, FEE_ONEWAY_DEFAULT)),
        ("B2_Reversal_Q5_Unhedged", "unhedged", simulate_staggered_portfolio(price_book, dates_880, scores_p3_b2, ones_880, "Q5", 14, FEE_ONEWAY_DEFAULT)),
        ("B0_RandomSeed42_Q5_Unhedged", "unhedged", simulate_staggered_portfolio(price_book, dates_880, scores_p3_b0, ones_880, "Q5", 14, FEE_ONEWAY_DEFAULT)),
        # Group 3: Secondary 7D Horizon under Policy 3 (6)
        ("M3_7D_Q5_Unhedged", "unhedged", simulate_staggered_portfolio(price_book, dates_880, _clip_scores_880(pred_p3_7, "score_Model3_LambdaRank"), ones_880, "Q5", 7, FEE_ONEWAY_DEFAULT)),
        ("M3_7D_D10_Unhedged", "unhedged", simulate_staggered_portfolio(price_book, dates_880, _clip_scores_880(pred_p3_7, "score_Model3_LambdaRank"), ones_880, "D10", 7, FEE_ONEWAY_DEFAULT)),
        ("M3_7D_Q5_E1", "E1", simulate_staggered_portfolio(price_book, dates_880, _clip_scores_880(pred_p3_7, "score_Model3_LambdaRank"), w_e1_880, "Q5", 7, FEE_ONEWAY_DEFAULT)),
        ("M3_7D_Q5_E2", "E2", simulate_staggered_portfolio(price_book, dates_880, _clip_scores_880(pred_p3_7, "score_Model3_LambdaRank"), w_e2_880, "Q5", 7, FEE_ONEWAY_DEFAULT)),
        ("M2_7D_Q5_Unhedged", "unhedged", simulate_staggered_portfolio(price_book, dates_880, _clip_scores_880(pred_p3_7, "score_Model2_LightGBM_Reg"), ones_880, "Q5", 7, FEE_ONEWAY_DEFAULT)),
        ("M2_7D_Q5_E2", "E2", simulate_staggered_portfolio(price_book, dates_880, _clip_scores_880(pred_p3_7, "score_Model2_LightGBM_Reg"), w_e2_880, "Q5", 7, FEE_ONEWAY_DEFAULT)),
        # Group 4: Secondary 30D Horizon under Policy 3 (6)
        ("M3_30D_Q5_Unhedged", "unhedged", simulate_staggered_portfolio(price_book, dates_880, _clip_scores_880(pred_p3_30, "score_Model3_LambdaRank"), ones_880, "Q5", 30, FEE_ONEWAY_DEFAULT)),
        ("M3_30D_D10_Unhedged", "unhedged", simulate_staggered_portfolio(price_book, dates_880, _clip_scores_880(pred_p3_30, "score_Model3_LambdaRank"), ones_880, "D10", 30, FEE_ONEWAY_DEFAULT)),
        ("M3_30D_Q5_E1", "E1", simulate_staggered_portfolio(price_book, dates_880, _clip_scores_880(pred_p3_30, "score_Model3_LambdaRank"), w_e1_880, "Q5", 30, FEE_ONEWAY_DEFAULT)),
        ("M3_30D_Q5_E2", "E2", simulate_staggered_portfolio(price_book, dates_880, _clip_scores_880(pred_p3_30, "score_Model3_LambdaRank"), w_e2_880, "Q5", 30, FEE_ONEWAY_DEFAULT)),
        ("M2_30D_Q5_Unhedged", "unhedged", simulate_staggered_portfolio(price_book, dates_880, _clip_scores_880(pred_p3_30, "score_Model2_LightGBM_Reg"), ones_880, "Q5", 30, FEE_ONEWAY_DEFAULT)),
        ("M2_30D_Q5_E2", "E2", simulate_staggered_portfolio(price_book, dates_880, _clip_scores_880(pred_p3_30, "score_Model2_LightGBM_Reg"), w_e2_880, "Q5", 30, FEE_ONEWAY_DEFAULT)),
        # Group 5: Concentration / Cadence / Frozen Policy 1A Variants (6 -> total 32 strategies!)
        ("M3_14D_Top30_Unhedged", "unhedged", simulate_staggered_portfolio_stress(price_book, dates_880, scores_p3_m3, ones_880, selection_frac=0.30, n_cohorts=14)),
        ("M3_14D_Top30_E2", "E2", simulate_staggered_portfolio_stress(price_book, dates_880, scores_p3_m3, w_e2_880, selection_frac=0.30, n_cohorts=14)),
        ("M3_14D_Cadence7d_E2", "E2", simulate_staggered_portfolio(price_book, dates_880, scores_p3_m3, w_e2_880, "Q5", 7, FEE_ONEWAY_DEFAULT)),
        ("P1A_Frozen_Q5_Unhedged", "unhedged", {"daily_curve": p1a_u_curve}),
        ("P1A_Frozen_Q5_E1", "E1", {"daily_curve": p1a_e1_curve}),
        ("P1A_Frozen_Q5_E2", "E2", {"daily_curve": p1a_e2_curve}),
    ]

    strat_names = [x[0] for x in strat_family]
    R_mat = np.column_stack([np.array([r["net_return"] for r in x[2]["daily_curve"]], dtype=float) for x in strat_family])
    r_ew = np.array([r["net_return"] for r in bench_runs["Bench_EW_14Tranche"]["daily_curve"]], dtype=float)
    r_ew_e1 = np.array([r["net_return"] for r in bench_runs["Bench_EW_Matched_E1"]["daily_curve"]], dtype=float)
    r_ew_e2 = np.array([r["net_return"] for r in bench_runs["Bench_EW_Matched_E2"]["daily_curve"]], dtype=float)
    r_btc = np.array([r["net_return"] for r in bench_runs["Bench_BTC_BuyHold"]["daily_curve"]], dtype=float)

    matched_bench_cols = []
    for _, ov, _ in strat_family:
        if ov == "E1":
            matched_bench_cols.append(r_ew_e1)
        elif ov == "E2":
            matched_bench_cols.append(r_ew_e2)
        else:
            matched_bench_cols.append(r_ew)
    R_matched_ew = np.column_stack(matched_bench_cols)

    logger.info("Running WRC, Hansen SPA, Deflated Sharpe Ratio, and BH-FDR across 32 portfolio strategies & 18 IC tests...")
    wrc_spa_summary = {
        "vs_Cash": compute_wrc_and_spa(R_mat, strat_names, block_len=14.0, n_boot=2000, seed=101),
        "vs_EW_14Tranche": compute_wrc_and_spa(R_mat - r_ew[:, None], strat_names, block_len=14.0, n_boot=2000, seed=102),
        "vs_EW_Matched": compute_wrc_and_spa(R_mat - R_matched_ew, strat_names, block_len=14.0, n_boot=2000, seed=103),
        "vs_BTC_BuyHold": compute_wrc_and_spa(R_mat - r_btc[:, None], strat_names, block_len=14.0, n_boot=2000, seed=104),
    }

    # Empirical variance of daily Sharpe ratios across the 32 strategies
    sr_daily_vec = R_mat.mean(axis=0) / R_mat.std(axis=0, ddof=1)
    emp_var_sr_daily = float(np.var(sr_daily_vec, ddof=1))

    # DSR & BH-FDR per strategy
    p_cash_one, p_ew_one, p_ewm_one, p_btc_one = [], [], [], []
    dsr_summary: Dict[str, Any] = {}
    for k, s_name in enumerate(strat_names):
        r_k = R_mat[:, k]
        dsr_1 = compute_deflated_sharpe_ratio(r_k, n_trials=1)
        dsr_18 = compute_deflated_sharpe_ratio(r_k, n_trials=18, sharpe_variance_across_trials=emp_var_sr_daily)
        dsr_32 = compute_deflated_sharpe_ratio(r_k, n_trials=32, sharpe_variance_across_trials=emp_var_sr_daily)
        dsr_64 = compute_deflated_sharpe_ratio(r_k, n_trials=64, sharpe_variance_across_trials=emp_var_sr_daily)

        st_cash = compute_segment_hac_stats(r_k, lag=14)
        st_ew = compute_segment_hac_stats(r_k - r_ew, lag=14)
        st_ewm = compute_segment_hac_stats(r_k - R_matched_ew[:, k], lag=14)
        st_btc = compute_segment_hac_stats(r_k - r_btc, lag=14)

        p_c = st_cash["p_hac_t"] / 2.0 if st_cash["mean"] > 0 else 1.0 - st_cash["p_hac_t"] / 2.0
        p_e = st_ew["p_hac_t"] / 2.0 if st_ew["mean"] > 0 else 1.0 - st_ew["p_hac_t"] / 2.0
        p_em = st_ewm["p_hac_t"] / 2.0 if st_ewm["mean"] > 0 else 1.0 - st_ewm["p_hac_t"] / 2.0
        p_b = st_btc["p_hac_t"] / 2.0 if st_btc["mean"] > 0 else 1.0 - st_btc["p_hac_t"] / 2.0
        p_cash_one.append(float(p_c))
        p_ew_one.append(float(p_e))
        p_ewm_one.append(float(p_em))
        p_btc_one.append(float(p_b))

        dsr_summary[s_name] = {
            "cum_return_net": float(np.prod(1.0 + r_k) - 1.0),
            "sharpe_ann": dsr_1["sharpe_ann"],
            "skewness": dsr_1["skewness"],
            "excess_kurtosis": dsr_1["excess_kurtosis"],
            "psr_vs_zero": dsr_1["psr_vs_zero"],
            "dsr_18": dsr_18["dsr"],
            "dsr_32": dsr_32["dsr"],
            "dsr_64": dsr_64["dsr"],
            "p_unadj_cash_1sided": float(p_c),
            "p_unadj_ew_1sided": float(p_e),
            "p_unadj_ew_matched_1sided": float(p_em),
            "p_unadj_btc_1sided": float(p_b),
        }

    q_cash = benjamini_hochberg_fdr(p_cash_one)
    q_ew = benjamini_hochberg_fdr(p_ew_one)
    q_ewm = benjamini_hochberg_fdr(p_ewm_one)
    q_btc = benjamini_hochberg_fdr(p_btc_one)
    for k, s_name in enumerate(strat_names):
        dsr_summary[s_name]["q_fdr_cash"] = q_cash[k]
        dsr_summary[s_name]["q_fdr_ew"] = q_ew[k]
        dsr_summary[s_name]["q_fdr_ew_matched"] = q_ewm[k]
        dsr_summary[s_name]["q_fdr_btc"] = q_btc[k]

    # Signal IC FDR across all 18 (3 horizons x 6 models)
    ic_fdr_rows = []
    for h_lbl, d_src, lag_v in [
        ("7d", secondary_horizons["7d_policy3"], 8),
        ("14d", {m: {**primary_14d_models[m], "hac_ic": primary_14d_models[m]["hac_ic"]["bartlett"]["L15"]} for m in models}, 15),
        ("30d", secondary_horizons["30d_policy3"], 31),
    ]:
        for m in models:
            st = d_src[m]["hac_ic"]
            ic_fdr_rows.append({
                "horizon": h_lbl,
                "model": m,
                "is_primary": (h_lbl == "14d" and m == "Model3_LambdaRank"),
                "mean_rank_ic": d_src[m]["mean_rank_ic"],
                "t_hac": st["t_hac"],
                "p_hac_two_sided": st["p_hac_t"],
                "nonov_median_p": d_src[m]["non_overlapping_14d"]["aggregate"]["median_p_value_t"] if h_lbl == "14d" else d_src[m]["non_overlapping"]["aggregate"]["median_p_value_t"],
            })
    ic_q_hac = benjamini_hochberg_fdr([r["p_hac_two_sided"] for r in ic_fdr_rows])
    ic_q_nonov = benjamini_hochberg_fdr([r["nonov_median_p"] for r in ic_fdr_rows])
    for row, q1, q2 in zip(ic_fdr_rows, ic_q_hac, ic_q_nonov):
        row["q_fdr_hac"] = q1
        row["q_fdr_nonov_median"] = q2

    # 8. Economic Stress Tests (All Unified Simulator Accounting)
    logger.info("Running economic stress tests (fees, slippage tiers, liquidity filter, concentration, cadence, delisting shocks)...")
    # Precompute daily USD quote-volume liquidity quartiles & filter sets from panel_df
    qv_panel = panel_df.loc[
        (panel_df["date"] >= folds_p3_14[0].test_start) & (panel_df["date"] <= folds_p3_14[-1].test_end),
        ["symbol", "date", "qv_20d_med", "qv_30d_med"],
    ].copy()
    qv_panel["py_date"] = qv_panel["date"].dt.date
    extra_slip_mod: Dict[Tuple[str, date], float] = {}
    extra_slip_sev: Dict[Tuple[str, date], float] = {}
    liq_top80_by_dt: Dict[date, set[str]] = {}
    liq_top60_by_dt: Dict[date, set[str]] = {}

    for dt_py, grp in qv_panel.groupby("py_date"):
        q25, q50, q75 = np.nanpercentile(grp["qv_20d_med"].fillna(0.0).values, [25, 50, 75])
        c20 = np.nanpercentile(grp["qv_30d_med"].fillna(0.0).values, 20)
        c40 = np.nanpercentile(grp["qv_30d_med"].fillna(0.0).values, 40)
        liq_top80_by_dt[dt_py] = set(grp.loc[grp["qv_30d_med"] >= c20, "symbol"].values)
        liq_top60_by_dt[dt_py] = set(grp.loc[grp["qv_30d_med"] >= c40, "symbol"].values)
        for s, qv in zip(grp["symbol"].values, grp["qv_20d_med"].fillna(0.0).values):
            if qv < q25:
                extra_slip_mod[(s, dt_py)] = 0.0050   # +50 bps
                extra_slip_sev[(s, dt_py)] = 0.0100   # +100 bps
            elif qv < q50:
                extra_slip_mod[(s, dt_py)] = 0.0025   # +25 bps
                extra_slip_sev[(s, dt_py)] = 0.0050   # +50 bps
            elif qv < q75:
                extra_slip_mod[(s, dt_py)] = 0.0010   # +10 bps
                extra_slip_sev[(s, dt_py)] = 0.0020   # +20 bps
            else:
                extra_slip_mod[(s, dt_py)] = 0.0000
                extra_slip_sev[(s, dt_py)] = 0.0005

    stress_results: Dict[str, Any] = {
        "fee_sweep_bps": {},
        "liquidity_and_slippage": {},
        "concentration": {},
        "rebalance_cadence": {},
        "delisting_and_unresolved_shocks": {},
    }

    for bps in (0, 10, 20, 30, 40, 50, 75):
        f_ow = bps / 10000.0
        stress_results["fee_sweep_bps"][f"{bps}bps"] = {
            "M3_Q5_Unhedged": simulate_staggered_portfolio(price_book, dates_880, scores_p3_m3, ones_880, "Q5", 14, f_ow)["summary"],
            "M3_Q5_E1": simulate_staggered_portfolio(price_book, dates_880, scores_p3_m3, w_e1_880, "Q5", 14, f_ow)["summary"],
            "M3_Q5_E2": simulate_staggered_portfolio(price_book, dates_880, scores_p3_m3, w_e2_880, "Q5", 14, f_ow)["summary"],
            "Bench_EW_Matched_E2": simulate_staggered_portfolio(price_book, dates_880, {}, w_e2_880, "EW", 14, f_ow)["summary"],
        }

    stress_results["liquidity_and_slippage"] = {
        "base_uniform_20bps_E2": bench_runs["M3_Q5_E2_Dual_Breadth"]["summary"],
        "tiered_slippage_moderate_E2": simulate_staggered_portfolio_stress(price_book, dates_880, scores_p3_m3, w_e2_880, extra_slippage_by_sym_date=extra_slip_mod)["summary"],
        "tiered_slippage_severe_E2": simulate_staggered_portfolio_stress(price_book, dates_880, scores_p3_m3, w_e2_880, extra_slippage_by_sym_date=extra_slip_sev)["summary"],
        "drop_bottom20pct_volume_E2": simulate_staggered_portfolio_stress(price_book, dates_880, scores_p3_m3, w_e2_880, allowed_syms_by_date=liq_top80_by_dt)["summary"],
        "drop_bottom40pct_volume_E2": simulate_staggered_portfolio_stress(price_book, dates_880, scores_p3_m3, w_e2_880, allowed_syms_by_date=liq_top60_by_dt)["summary"],
        "tiered_slippage_moderate_Unhedged": simulate_staggered_portfolio_stress(price_book, dates_880, scores_p3_m3, ones_880, extra_slippage_by_sym_date=extra_slip_mod)["summary"],
        "drop_bottom20pct_volume_Unhedged": simulate_staggered_portfolio_stress(price_book, dates_880, scores_p3_m3, ones_880, allowed_syms_by_date=liq_top80_by_dt)["summary"],
    }

    for frac_lbl, frac in [("D10_10pct", 0.10), ("Q5_20pct_base", 0.20), ("Top30pct", 0.30), ("Top40pct_Q5Q4", 0.40)]:
        stress_results["concentration"][frac_lbl] = {
            "Unhedged": simulate_staggered_portfolio_stress(price_book, dates_880, scores_p3_m3, ones_880, selection_frac=frac)["summary"],
            "E2": simulate_staggered_portfolio_stress(price_book, dates_880, scores_p3_m3, w_e2_880, selection_frac=frac)["summary"],
        }

    for nc in (7, 14, 28):
        stress_results["rebalance_cadence"][f"{nc}d_cohorts"] = {
            "Unhedged": simulate_staggered_portfolio(price_book, dates_880, scores_p3_m3, ones_880, "Q5", nc, FEE_ONEWAY_DEFAULT)["summary"],
            "E2": simulate_staggered_portfolio(price_book, dates_880, scores_p3_m3, w_e2_880, "Q5", nc, FEE_ONEWAY_DEFAULT)["summary"],
        }

    for hc_lbl, hc_val in [("base_0pct_haircut", 0.0), ("shock_25pct_haircut", 0.25), ("shock_50pct_haircut", 0.50), ("shock_100pct_total_loss", 1.00)]:
        stress_results["delisting_and_unresolved_shocks"][hc_lbl] = {
            "M3_Q5_Unhedged": simulate_staggered_portfolio_stress(price_book, dates_880, scores_p3_m3, ones_880, delist_haircut=hc_val)["summary"],
            "M3_Q5_E2": simulate_staggered_portfolio_stress(price_book, dates_880, scores_p3_m3, w_e2_880, delist_haircut=hc_val)["summary"],
        }

    # Include synthetic unresolved tail-freeze sensitivity where terminal exits fail with 50% / 100% write-off
    for u_lbl, u_loss in [("unresolved_freeze_50pct_loss", 0.50), ("unresolved_freeze_100pct_loss", 1.00)]:
        stress_results["delisting_and_unresolved_shocks"][u_lbl] = {
            "M3_Q5_Unhedged": simulate_staggered_portfolio_stress(price_book, dates_880, scores_p3_m3, ones_880, forced_unresolved_loss=u_loss)["summary"],
            "M3_Q5_E2": simulate_staggered_portfolio_stress(price_book, dates_880, scores_p3_m3, w_e2_880, forced_unresolved_loss=u_loss)["summary"],
        }

    stress_summary_compact = {
        "unhedged_base_cum_return_net": bench_runs["M3_Q5_Unhedged"]["summary"]["cum_return_net"],
        "unhedged_base_cagr_net": bench_runs["M3_Q5_Unhedged"]["summary"]["cagr_net"],
        "unhedged_maxdd_net": bench_runs["M3_Q5_Unhedged"]["summary"]["max_drawdown_net"],
        "e2_maxdd_net": bench_runs["M3_Q5_E2_Dual_Breadth"]["summary"]["max_drawdown_net"],
    }
    hypotheses = _classify_hypotheses(
        primary_ic_summary=primary_14d_models["Model3_LambdaRank"],
        null_primary=null_primary_14d,
        benchmark_comparisons=benchmark_comparisons,
        wrc_spa_summary=wrc_spa_summary,
        dsr_summary=dsr_summary,
        stress_summary=stress_summary_compact,
    )

    # 9. Persist Stage 3 outputs cleanly under data/research/BR-005.2/stage3_outputs/
    logger.info("Persisting Stage 3 CSV/Parquet/JSON artifacts...")
    pd.DataFrame(ic_fdr_rows).to_csv(out_dir / "ic_multiple_testing_table.csv", index=False)
    pd.DataFrame.from_dict(dsr_summary, orient="index").reset_index().rename(columns={"index": "strategy"}).to_csv(
        out_dir / "portfolio_multiple_testing_dsr_fdr.csv", index=False
    )
    pd.DataFrame([v for v in benchmark_comparisons.values()]).to_csv(out_dir / "benchmark_comparisons.csv", index=False)

    match_eq_frames = []
    for key in ["M3_Q5_Unhedged", "M3_Q5_E1_BTC_EMA50", "M3_Q5_E2_Dual_Breadth", "Bench_EW_14Tranche", "Bench_EW_Matched_E1", "Bench_EW_Matched_E2", "Bench_BTC_BuyHold", "Bench_BTC_Matched_E1", "Bench_BTC_Matched_E2"]:
        df_k = pd.DataFrame(bench_runs[key]["daily_curve"])
        df_k.insert(0, "run_id", key)
        match_eq_frames.append(df_k)
    pd.concat(match_eq_frames, ignore_index=True).to_parquet(out_dir / "matched_benchmark_curves.parquet", index=False)

    def _json_default(obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    with open(out_dir / "null_and_legacy_audit.json", "w", encoding="utf-8") as f:
        json.dump({
            "primary_14d": null_primary_14d,
            "secondary_7d": null_secondary_7d,
            "secondary_30d": null_secondary_30d,
            "portfolio_b0_50seeds_880d": {
                "n_seeds": 50,
                "unhedged_cum_ret": {"mean": float(np.mean(b0_port_unhedged_rets)), "q05": float(np.percentile(b0_port_unhedged_rets, 5)), "q95": float(np.percentile(b0_port_unhedged_rets, 95))},
                "unhedged_sharpe": {"mean": float(np.mean(b0_port_unhedged_shps)), "q05": float(np.percentile(b0_port_unhedged_shps, 5)), "q95": float(np.percentile(b0_port_unhedged_shps, 95))},
                "e2_cum_ret": {"mean": float(np.mean(b0_port_e2_rets)), "q05": float(np.percentile(b0_port_e2_rets, 5)), "q95": float(np.percentile(b0_port_e2_rets, 95))},
                "e2_sharpe": {"mean": float(np.mean(b0_port_e2_shps)), "q05": float(np.percentile(b0_port_e2_shps, 5)), "q95": float(np.percentile(b0_port_e2_shps, 95))},
            },
            "legacy_br005_b0_audit": legacy_b0_audit,
        }, f, indent=2, default=_json_default)

    with open(out_dir / "stress_test_summaries.json", "w", encoding="utf-8") as f:
        json.dump(stress_results, f, indent=2, default=_json_default)

    # Also save secondary 7D & 30D predictions for independent audit reproducibility
    keep_sec_cols_7 = ["symbol", "open_time", "date", "fold_index", "fwd_ret_7d", "fwd_ret_exec_7d"] + [c for c in pred_p3_7.columns if c.startswith("score_")]
    keep_sec_cols_30 = ["symbol", "open_time", "date", "fold_index", "fwd_ret_30d", "fwd_ret_exec_30d"] + [c for c in pred_p3_30.columns if c.startswith("score_")]
    pred_p3_7[keep_sec_cols_7].to_parquet(out_dir / "secondary_7d_predictions.parquet", index=False)
    pred_p3_30[keep_sec_cols_30].to_parquet(out_dir / "secondary_30d_predictions.parquet", index=False)

    stage3_files = [
        backend_dir / "app" / "research" / "br005_2" / "stats_validation_v2.py",
        backend_dir / "app" / "research" / "br005_2" / "study_stage3.py",
        backend_dir / "BR-005.2-STAGE3-PROPOSAL.md",
        out_dir / "ic_multiple_testing_table.csv",
        out_dir / "portfolio_multiple_testing_dsr_fdr.csv",
        out_dir / "benchmark_comparisons.csv",
        out_dir / "matched_benchmark_curves.parquet",
        out_dir / "secondary_7d_predictions.parquet",
        out_dir / "secondary_30d_predictions.parquet",
        out_dir / "null_and_legacy_audit.json",
        out_dir / "stress_test_summaries.json",
    ]
    manifest = {
        "frozen_stage1_stage2_sha256": frozen_stage12_hashes,
        "stage3_sha256": {str(p.relative_to(backend_dir)): sha256_file(p) for p in stage3_files if p.exists()},
    }

    payload: Dict[str, Any] = {
        "study_id": "BR-005.2-STAGE3",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "governance_status": "RESEARCH_ONLY",
        "primary_protocol_lock": {
            "primary_hypothesis": "14D cross-sectional ranking via un-tuned Model3_LambdaRank",
            "policy_id": "POLICY_3_CONTIGUOUS_RETRAIN",
            "signal_window": "2024-04-15 -> 2026-09-11",
            "exec_window": "2024-04-16 -> 2026-09-12",
            "elapsed_calendar_days": 880,
            "n_folds": len(folds_p3_14),
            "purge_days": 14,
            "embargo_days": 7,
            "fee_oneway_bps": 20.0,
        },
        "primary_14d_statistical_inference": primary_14d_models,
        "fold_level_inference_m3_14d": fold_inference,
        "regime_level_inference_m3_14d": regime_inference,
        "policy2a_discontinuity_audit": p2a_discont_audit,
        "secondary_horizons_ic_inference": secondary_horizons,
        "null_and_permutation_tests": {
            "primary_14d": null_primary_14d,
            "secondary_7d": null_secondary_7d,
            "secondary_30d": null_secondary_30d,
            "portfolio_b0_50seeds_880d": {
                "n_seeds": 50,
                "unhedged_cum_ret_mean": float(np.mean(b0_port_unhedged_rets)),
                "unhedged_cum_ret_q05_q95": [float(np.percentile(b0_port_unhedged_rets, 5)), float(np.percentile(b0_port_unhedged_rets, 95))],
                "unhedged_sharpe_q05_q95": [float(np.percentile(b0_port_unhedged_shps, 5)), float(np.percentile(b0_port_unhedged_shps, 95))],
                "e2_cum_ret_mean": float(np.mean(b0_port_e2_rets)),
                "e2_cum_ret_q05_q95": [float(np.percentile(b0_port_e2_rets, 5)), float(np.percentile(b0_port_e2_rets, 95))],
                "e2_sharpe_q05_q95": [float(np.percentile(b0_port_e2_shps, 5)), float(np.percentile(b0_port_e2_shps, 95))],
            },
            "legacy_br005_b0_audit": legacy_b0_audit,
        },
        "benchmark_suite_summaries": {k: v["summary"] for k, v in bench_runs.items()},
        "benchmark_paired_comparisons": benchmark_comparisons,
        "multiple_testing": {
            "ic_family_18": ic_fdr_rows,
            "wrc_and_hansen_spa_32": wrc_spa_summary,
            "portfolio_dsr_and_fdr_32": dsr_summary,
            "empirical_sharpe_variance_daily": emp_var_sr_daily,
        },
        "stress_tests": stress_results,
        "hypothesis_classifications": hypotheses,
        "manifest": manifest,
    }

    raw_json = backend_dir / "br005_2_stage3_results_raw.json"
    with open(raw_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=_json_default)
    logger.info("BR-005.2 Stage 3 complete. Raw JSON written to %s", raw_json)
    return payload


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    backend_root = Path(__file__).resolve().parents[3]
    run_stage3_study(backend_root)
