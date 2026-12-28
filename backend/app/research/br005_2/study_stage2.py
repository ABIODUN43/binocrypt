"""
BR-005.2 Stage 2: Contiguous Walk-Forward & 14-Tranche Daily Simulation Runner
==============================================================================
Consumes frozen Stage 1 inputs (`BR-005.2/features` and `BR-005.2/labels`)
without modifying Stage 1 artifacts, original BR-002/BR-005/BR-005.1 code, or
raw JSON results. Evaluates Deployment Policies 1A, 1B, 2A, 2B, and 3 separately
using the 14-cohort daily staggered spot simulator (20 bps one-way fee on net
external spot notional traded, Open[d+1] execution, daily MTM equity curves).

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
from lightgbm import LGBMRanker, LGBMRegressor
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app.research.data.store import ResearchDataStore
from app.research.universe.providers import PITUniverseProvider
from app.research.br005_2.data_repair import (
    DATASET_ID,
    FEATURE_COLS,
    filter_executable_raw_bars,
    sha256_file,
)
from app.research.br005_2.stage1_followup import run_stage1_followup_audit
from app.research.br005_2.walk_forward_v2 import (
    WalkForwardFoldV2,
    assert_contiguous_folds,
    generate_legacy_schedule_policies,
    generate_policy1a_frozen_single,
    generate_policy2b_inception_cash,
    generate_policy3_contiguous_retrain,
)
from app.research.br005_2.portfolio_sim_v2 import (
    FEE_ONEWAY_DEFAULT,
    PriceBook,
    simulate_staggered_portfolio,
)

logger = logging.getLogger("BR005_2.Stage2")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_frozen_stage1_panel(
    backend_dir: Path,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame], PITUniverseProvider, pd.DatetimeIndex]:
    """
    Loads frozen Stage 1 BR-005.2 features & labels via explicit `open_time`
    inner joins alongside executable raw OHLCV bars and PITUniverseProvider.
    """
    data_dir = backend_dir / "data"
    store = ResearchDataStore(data_dir)
    stage_dir = data_dir / "research" / DATASET_ID
    pit = PITUniverseProvider(listing_csv=stage_dir / "universe_pit_v2.csv")

    exec_bars_by_sym: Dict[str, pd.DataFrame] = {}
    panels: List[pd.DataFrame] = []

    for sym in sorted(store.available_symbols(DATASET_ID, "features")):
        raw_df = store.load_raw(sym)
        f_df = store.load_features(DATASET_ID, sym)
        l_df = store.load_labels(DATASET_ID, sym)
        if raw_df is None or f_df is None or l_df is None:
            continue

        exec_df, _ = filter_executable_raw_bars(raw_df)
        exec_bars_by_sym[sym] = exec_df

        lbl_cols = [
            "open_time", "entry_open_t1", "entry_eligible_t",
            "fwd_ret_14d", "fwd_ret_exec_14d", "exit_status_14d", "resolved_14d",
        ]
        merged = pd.merge(
            f_df,
            l_df[lbl_cols],
            on="open_time",
            how="inner",
            validate="one_to_one",
        )
        merged["symbol"] = sym
        merged["date"] = pd.to_datetime(merged["open_time"], unit="ms", utc=True).dt.tz_localize(None).dt.floor("D")
        panels.append(merged)

    panel_df = pd.concat(panels, ignore_index=True).sort_values(["date", "symbol"]).reset_index(drop=True)
    cal = pd.DatetimeIndex(sorted(panel_df["date"].unique()))
    return panel_df, exec_bars_by_sym, pit, cal


def compute_causal_macro_series(
    exec_bars_by_sym: Dict[str, pd.DataFrame],
    panel_df: pd.DataFrame,
) -> Tuple[Dict[date, float], Dict[date, float], Dict[date, bool]]:
    """
    Computes strictly causal daily macro overlay weights (E1 BTC EMA50 and
    E2 Dual Trend & Breadth) indexed by Python date, plus Bull/Bear regime flags.
    """
    btc_df = exec_bars_by_sym["BTCUSDT"].sort_values("open_time").copy()
    btc_df["date"] = pd.to_datetime(btc_df["open_time"], unit="ms", utc=True).dt.tz_localize(None).dt.date
    btc_df["ema50"] = btc_df["close"].ewm(span=50, adjust=False).mean()
    btc_df["above_ema50"] = btc_df["close"] >= btc_df["ema50"]

    breadth_by_date = panel_df.groupby(panel_df["date"].dt.date)["market_breadth_proxy"].mean().to_dict()

    w_e1: Dict[date, float] = {}
    w_e2: Dict[date, float] = {}
    regime_bull: Dict[date, bool] = {}

    for row in btc_df.itertuples(index=False):
        dt = row.date
        above = bool(row.above_ema50)
        br = float(breadth_by_date.get(dt, 0.5))
        regime_bull[dt] = above
        w_e1[dt] = 1.0 if above else 0.0
        if above and br >= 0.40:
            w_e2[dt] = 1.0
        elif above:
            w_e2[dt] = 0.50
        else:
            w_e2[dt] = 0.0

    return w_e1, w_e2, regime_bull


def _fit_and_predict_fold_models(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = "fwd_ret_14d",
    fold_seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], Dict[str, str], str]:
    """
    Fits canonical un-tuned BR-005 models strictly on `train_df` and predicts `test_df`.
    Returns predictions dict, model hashes, and UTC training timestamp.
    """
    train_sorted = train_df.sort_values(["date", "symbol"]).copy()
    X_train = train_sorted[feature_cols].fillna(0.0).values
    y_train = train_sorted[target_col].values

    X_test = test_df[feature_cols].fillna(0.0).values

    # Model 1: Cross-Sectional Ridge
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=100.0, random_state=42))
    ridge.fit(X_train, y_train)
    s_ridge = ridge.predict(X_test)

    # Model 2: LightGBM Regressor (un-tuned BR-005 params)
    lgb_reg = LGBMRegressor(
        n_estimators=100, max_depth=3, num_leaves=7, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=30,
        reg_alpha=0.5, reg_lambda=1.0, random_state=42, verbose=-1,
    )
    lgb_reg.fit(X_train, y_train)
    s_reg = lgb_reg.predict(X_test)

    # Model 3: LightGBM Pairwise LambdaRank (un-tuned BR-005 params)
    train_groups = train_sorted.groupby("date", sort=False).size().values
    train_sorted["rel_rank"] = train_sorted.groupby("date", sort=False)[target_col].transform(
        lambda s: pd.qcut(s.rank(method="first"), 5, labels=[0, 1, 2, 3, 4]).astype(int)
    )
    y_rank = train_sorted["rel_rank"].values

    ranker = LGBMRanker(
        objective="lambdarank",
        n_estimators=100, max_depth=3, num_leaves=7, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=30,
        reg_alpha=0.5, reg_lambda=1.0, random_state=42, verbose=-1,
    )
    ranker.fit(X_train, y_rank, group=train_groups)
    s_rank = ranker.predict(X_test)

    # Baselines
    rng = np.random.default_rng(fold_seed)
    s_b0 = rng.uniform(0.0, 1.0, size=len(test_df))
    s_b1 = test_df["mom_14d"].fillna(0.0).values
    s_b2 = -test_df["dd_from_90d_high"].fillna(0.0).values

    train_ts_utc = datetime.now(timezone.utc).isoformat()
    model_hashes = {
        "Model3_LambdaRank": _sha256_text(ranker.booster_.model_to_string()),
        "Model2_LightGBM_Reg": _sha256_text(lgb_reg.booster_.model_to_string()),
        "Model1_Ridge": _sha256_text(np.array2string(ridge.named_steps["ridge"].coef_, precision=12)),
    }

    preds = {
        "Model3_LambdaRank": s_rank,
        "Model2_LightGBM_Reg": s_reg,
        "Model1_Ridge": s_ridge,
        "B0_Random": s_b0,
        "B1_Momentum": s_b1,
        "B2_Reversal": s_b2,
    }
    return preds, model_hashes, train_ts_utc


def _daily_spearman_summary(df_pred: pd.DataFrame, score_col: str, target_col: str) -> Dict[str, Any]:
    """Quick descriptive Rank IC & quintile summary per fold / continuous window."""
    ics = []
    q_lists = {q: [] for q in range(1, 6)}
    for _, grp in df_pred.groupby("date"):
        sub = grp.dropna(subset=[score_col, target_col])
        if len(sub) < 15:
            continue
        sc = sub[score_col].values
        tg = sub[target_col].values
        if np.std(sc) < 1e-12 or np.std(tg) < 1e-12:
            continue
        ic, _ = spearmanr(sc, tg)
        if np.isfinite(ic):
            ics.append(float(ic))
        q_idx = pd.qcut(pd.Series(sc).rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).values
        for q in range(1, 6):
            q_lists[q].append(float(np.mean(tg[q_idx == q])))

    q_means = {str(q): (float(np.mean(q_lists[q])) if q_lists[q] else 0.0) for q in range(1, 6)}
    return {
        "n_days": len(ics),
        "mean_rank_ic": float(np.mean(ics)) if ics else 0.0,
        "std_rank_ic": float(np.std(ics)) if ics else 0.0,
        "q_means": q_means,
        "q5_q1_spread": float(q_means["5"] - q_means["1"]),
        "is_strictly_monotonic": all(q_means[str(q)] < q_means[str(q + 1)] for q in range(1, 5)),
    }


def evaluate_policy(
    policy_name: str,
    folds: List[WalkForwardFoldV2],
    panel_df: pd.DataFrame,
    pit: PITUniverseProvider,
    feature_cols: List[str],
    dataset_hash: str,
    min_history_bars: int = 1,
    fit_all_models: bool = True,
) -> Dict[str, Any]:
    """
    Runs training and daily OOS prediction across `folds` with strict PIT
    eligibility filtering and label-maturity isolation (`train_end`).
    """
    assert_contiguous_folds(folds)

    # Strict PIT eligibility filter per row on prediction date d (`open_time_dt` date)
    pit_eligible_cache: Dict[date, frozenset] = {}
    panel_dates_py = panel_df["date"].dt.date.values
    syms = panel_df["symbol"].values
    pit_mask = np.zeros(len(panel_df), dtype=bool)
    for idx, (dt, sym) in enumerate(zip(panel_dates_py, syms)):
        elig = pit_eligible_cache.get(dt)
        if elig is None:
            elig = pit.eligible_symbols(dt)
            pit_eligible_cache[dt] = elig
        pit_mask[idx] = sym in elig

    eligible_df = panel_df.loc[pit_mask].copy()
    if min_history_bars > 1:
        eligible_df = eligible_df.loc[eligible_df["history_bars"] >= min_history_bars].copy()

    # Valid training rows require matured 14D outcomes (`fwd_ret_14d` finite & resolved)
    trainable_df = eligible_df.loc[
        eligible_df["fwd_ret_14d"].notna() & eligible_df["resolved_14d"].astype(bool)
    ].copy()

    fold_artifacts: List[Dict[str, Any]] = []
    daily_scores_m3: Dict[date, Optional[Dict[str, float]]] = {}
    pred_frames: List[pd.DataFrame] = []

    # Cache fitted models when multiple segments reuse the same source fold (e.g., Policy 1B / 2A)
    model_cache: Dict[Tuple[int, pd.Timestamp], Dict[str, Any]] = {}

    for fold in folds:
        test_sub = eligible_df.loc[
            (eligible_df["date"] >= fold.test_start) & (eligible_df["date"] <= fold.test_end)
        ].sort_values(["date", "symbol"]).copy()

        if fold.is_cash_only_gap:
            for dt in pd.date_range(fold.test_start, fold.test_end, freq="D").date:
                daily_scores_m3[dt] = None
            meta = fold.to_metadata_dict()
            meta.update({
                "n_train": 0,
                "n_test": len(test_sub),
                "model_train_timestamp_utc": None,
                "prediction_timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "dataset_sha256": dataset_hash,
                "model_hashes": {},
                "fold_eval_exec_14d": {},
            })
            fold_artifacts.append(meta)
            continue

        train_sub = trainable_df.loc[
            (trainable_df["date"] >= fold.train_start) & (trainable_df["date"] <= fold.train_end)
        ].sort_values(["date", "symbol"]).copy()

        # Fit or reuse cached predictions for `test_sub`
        if fit_all_models:
            preds, model_hashes, train_ts_utc = _fit_and_predict_fold_models(
                train_sub, test_sub, feature_cols, target_col="fwd_ret_14d", fold_seed=42 + fold.fold_index
            )
            for m_name, arr in preds.items():
                test_sub[f"score_{m_name}"] = arr
        else:
            # Fast LambdaRank-only path for sensitivity sweeps
            train_sorted = train_sub.copy()
            train_groups = train_sorted.groupby("date", sort=False).size().values
            train_sorted["rel_rank"] = train_sorted.groupby("date", sort=False)["fwd_ret_14d"].transform(
                lambda s: pd.qcut(s.rank(method="first"), 5, labels=[0, 1, 2, 3, 4]).astype(int)
            )
            ranker = LGBMRanker(
                objective="lambdarank",
                n_estimators=100, max_depth=3, num_leaves=7, learning_rate=0.03,
                subsample=0.8, colsample_bytree=0.8, min_child_samples=30,
                reg_alpha=0.5, reg_lambda=1.0, random_state=42, verbose=-1,
            )
            ranker.fit(
                train_sorted[feature_cols].fillna(0.0).values,
                train_sorted["rel_rank"].values,
                group=train_groups,
            )
            test_sub["score_Model3_LambdaRank"] = ranker.predict(test_sub[feature_cols].fillna(0.0).values)
            train_ts_utc = datetime.now(timezone.utc).isoformat()
            model_hashes = {"Model3_LambdaRank": _sha256_text(ranker.booster_.model_to_string())}

        pred_ts_utc = datetime.now(timezone.utc).isoformat()
        for dt, grp in test_sub.groupby(test_sub["date"].dt.date):
            daily_scores_m3[dt] = dict(zip(grp["symbol"].values, grp["score_Model3_LambdaRank"].values))

        fold_eval = _daily_spearman_summary(test_sub, "score_Model3_LambdaRank", "fwd_ret_exec_14d")
        pred_frames.append(test_sub)

        meta = fold.to_metadata_dict()
        meta.update({
            "n_train": len(train_sub),
            "n_test": len(test_sub),
            "model_train_timestamp_utc": train_ts_utc,
            "prediction_timestamp_utc": pred_ts_utc,
            "dataset_sha256": dataset_hash,
            "model_hashes": model_hashes,
            "fold_eval_exec_14d": fold_eval,
        })
        fold_artifacts.append(meta)

    pred_df = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()
    model_names = (
        ["Model3_LambdaRank", "Model2_LightGBM_Reg", "Model1_Ridge", "B0_Random", "B1_Momentum", "B2_Reversal"]
        if fit_all_models else ["Model3_LambdaRank"]
    )
    ic_summary_exec = {
        m: _daily_spearman_summary(pred_df, f"score_{m}", "fwd_ret_exec_14d")
        for m in model_names if not pred_df.empty
    }
    ic_summary_close = {
        m: _daily_spearman_summary(pred_df, f"score_{m}", "fwd_ret_14d")
        for m in model_names if not pred_df.empty
    }

    return {
        "policy_id": policy_name,
        "folds": fold_artifacts,
        "ic_summary_exec_14d": ic_summary_exec,
        "ic_summary_close_14d": ic_summary_close,
        "daily_scores_m3": daily_scores_m3,
        "pred_df": pred_df,
    }


def _simulate_suite_on_window(
    price_book: PriceBook,
    signal_dates: List[date],
    daily_scores_m3: Dict[date, Optional[Dict[str, float]]],
    w_e1: Dict[date, float],
    w_e2: Dict[date, float],
    regime_bull: Dict[date, bool],
    prefix: str,
) -> Dict[str, Any]:
    """Run all strategies and benchmarks identically across `signal_dates`."""
    ones_macro = {dt: 1.0 for dt in signal_dates}
    zeros_macro = {dt: 0.0 for dt in signal_dates}

    runs = {
        f"{prefix}__M3_Q5_Unhedged": simulate_staggered_portfolio(
            price_book, signal_dates, daily_scores_m3, ones_macro,
            selection_mode="Q5", n_cohorts=14, fee_oneway=FEE_ONEWAY_DEFAULT,
            strategy_name=f"{prefix}_M3_Q5_Unhedged", regime_flags=regime_bull,
        ),
        f"{prefix}__M3_D10_Unhedged": simulate_staggered_portfolio(
            price_book, signal_dates, daily_scores_m3, ones_macro,
            selection_mode="D10", n_cohorts=14, fee_oneway=FEE_ONEWAY_DEFAULT,
            strategy_name=f"{prefix}_M3_D10_Unhedged", regime_flags=regime_bull,
        ),
        f"{prefix}__M3_Q5_E1_BTC_EMA50": simulate_staggered_portfolio(
            price_book, signal_dates, daily_scores_m3, w_e1,
            selection_mode="Q5", n_cohorts=14, fee_oneway=FEE_ONEWAY_DEFAULT,
            strategy_name=f"{prefix}_M3_Q5_E1_BTC_EMA50", regime_flags=regime_bull,
        ),
        f"{prefix}__M3_Q5_E2_Dual_Breadth": simulate_staggered_portfolio(
            price_book, signal_dates, daily_scores_m3, w_e2,
            selection_mode="Q5", n_cohorts=14, fee_oneway=FEE_ONEWAY_DEFAULT,
            strategy_name=f"{prefix}_M3_Q5_E2_Dual_Breadth", regime_flags=regime_bull,
        ),
        f"{prefix}__Bench_EW_14Tranche": simulate_staggered_portfolio(
            price_book, signal_dates, {}, ones_macro,
            selection_mode="EW", n_cohorts=14, fee_oneway=FEE_ONEWAY_DEFAULT,
            strategy_name=f"{prefix}_Bench_EW_14Tranche", regime_flags=regime_bull,
        ),
        f"{prefix}__Bench_EW_Daily": simulate_staggered_portfolio(
            price_book, signal_dates, {}, ones_macro,
            selection_mode="EW", n_cohorts=1, fee_oneway=FEE_ONEWAY_DEFAULT,
            strategy_name=f"{prefix}_Bench_EW_Daily", regime_flags=regime_bull,
        ),
        f"{prefix}__Bench_EW_Matched_E1": simulate_staggered_portfolio(
            price_book, signal_dates, {}, w_e1,
            selection_mode="EW", n_cohorts=14, fee_oneway=FEE_ONEWAY_DEFAULT,
            strategy_name=f"{prefix}_Bench_EW_Matched_E1", regime_flags=regime_bull,
        ),
        f"{prefix}__Bench_BTC_BuyHold": simulate_staggered_portfolio(
            price_book, signal_dates, {}, ones_macro,
            selection_mode="BTC", n_cohorts=1, fee_oneway=FEE_ONEWAY_DEFAULT,
            strategy_name=f"{prefix}_Bench_BTC_BuyHold", regime_flags=regime_bull,
        ),
        f"{prefix}__Bench_Cash": simulate_staggered_portfolio(
            price_book, signal_dates, {}, zeros_macro,
            selection_mode="EW", n_cohorts=1, fee_oneway=FEE_ONEWAY_DEFAULT,
            strategy_name=f"{prefix}_Bench_Cash", regime_flags=regime_bull,
        ),
    }
    return runs


def run_stage2_study(backend_dir: Path) -> Dict[str, Any]:
    logger.info("Loading Stage 1 follow-up audit & frozen Stage 1 dataset...")
    followup = run_stage1_followup_audit(backend_dir)

    with open(backend_dir / "br005_2_stage1_report.json", "r", encoding="utf-8") as f:
        stage1_report = json.load(f)
    dataset_hash = stage1_report["hashes"]["br005_2_features_aggregate_sha256"]

    panel_df, exec_bars_by_sym, pit, cal = load_frozen_stage1_panel(backend_dir)
    price_book = PriceBook(exec_bars_by_sym, pit)
    w_e1, w_e2, regime_bull = compute_causal_macro_series(exec_bars_by_sym, panel_df)

    # 1. Build fold schedules for each policy separately
    folds_p3 = generate_policy3_contiguous_retrain(cal, eval_end_date="2026-09-11", min_train_days=180, step_days=90, horizon_days=14, embargo_days=7)
    folds_p1a = generate_policy1a_frozen_single(cal, eval_start_date=str(folds_p3[0].test_start.date()), eval_end_date="2026-09-11")
    legacy_pair = generate_legacy_schedule_policies(cal, eval_end_date="2026-09-11")
    folds_p1b = legacy_pair["POLICY_1B_LEGACY_BRIDGED"]
    folds_p2a = legacy_pair["POLICY_2A_LEGACY_GAP_CASH"]
    folds_p2b = generate_policy2b_inception_cash(cal, eval_end_date="2026-09-11", min_train_days=180, step_days=90, horizon_days=14, embargo_days=7)

    # 2. Evaluate predictions per policy
    logger.info("Evaluating Policy 3 (Canonical Scheduled Contiguous Retraining)...")
    eval_p3 = evaluate_policy("POLICY_3_CONTIGUOUS_RETRAIN", folds_p3, panel_df, pit, FEATURE_COLS, dataset_hash, min_history_bars=1, fit_all_models=True)

    logger.info("Evaluating Policy 1A (Frozen Single Fold 0 Continuing)...")
    eval_p1a = evaluate_policy("POLICY_1A_FROZEN_SINGLE", folds_p1a, panel_df, pit, FEATURE_COLS, dataset_hash, min_history_bars=1, fit_all_models=True)

    logger.info("Evaluating Policy 1B (Legacy-Lag Bridged Continuing)...")
    eval_p1b = evaluate_policy("POLICY_1B_LEGACY_BRIDGED", folds_p1b, panel_df, pit, FEATURE_COLS, dataset_hash, min_history_bars=1, fit_all_models=False)

    logger.info("Evaluating Policy 2A (Legacy-Schedule Cash When Unavailable)...")
    eval_p2a = evaluate_policy("POLICY_2A_LEGACY_GAP_CASH", folds_p2a, panel_df, pit, FEATURE_COLS, dataset_hash, min_history_bars=1, fit_all_models=False)

    logger.info("Evaluating Policy 2B (Full Inception Warmup Cash -> Policy 3)...")
    eval_p2b = evaluate_policy("POLICY_2B_WARMUP_CASH_TO_P3", folds_p2b, panel_df, pit, FEATURE_COLS, dataset_hash, min_history_bars=1, fit_all_models=False)

    # 3. Date grids for simulation
    dates_880 = [d.date() for d in pd.date_range(folds_p3[0].test_start, folds_p3[-1].test_end, freq="D")]
    dates_766 = [d.date() for d in pd.date_range(pd.Timestamp("2024-08-07"), pd.Timestamp("2026-09-11"), freq="D")]
    dates_1081 = [d.date() for d in pd.date_range(folds_p2b[0].test_start, folds_p2b[-1].test_end, freq="D")]

    # 4. Run portfolio simulations separately per policy (never combined!)
    sim_results: Dict[str, Any] = {}
    sim_results.update(_simulate_suite_on_window(price_book, dates_880, eval_p3["daily_scores_m3"], w_e1, w_e2, regime_bull, "P3_Full880d"))
    sim_results.update(_simulate_suite_on_window(price_book, dates_766, eval_p3["daily_scores_m3"], w_e1, w_e2, regime_bull, "P3_Comp766d"))
    sim_results.update(_simulate_suite_on_window(price_book, dates_880, eval_p1a["daily_scores_m3"], w_e1, w_e2, regime_bull, "P1A_Frozen880d"))
    sim_results.update(_simulate_suite_on_window(price_book, dates_766, eval_p1b["daily_scores_m3"], w_e1, w_e2, regime_bull, "P1B_LegacyBridged766d"))
    sim_results.update(_simulate_suite_on_window(price_book, dates_766, eval_p2a["daily_scores_m3"], w_e1, w_e2, regime_bull, "P2A_LegacyGapCash766d"))
    sim_results.update(_simulate_suite_on_window(price_book, dates_1081, eval_p2b["daily_scores_m3"], w_e1, w_e2, regime_bull, "P2B_Inception1081d"))

    # Also compute P3 fold-by-fold simulation summaries for the P3_Full880d unhedged Q5 and E1 runs
    p3_fold_sim_breakdown = []
    q5_curve_df = pd.DataFrame(sim_results["P3_Full880d__M3_Q5_Unhedged"]["daily_curve"])
    e1_curve_df = pd.DataFrame(sim_results["P3_Full880d__M3_Q5_E1_BTC_EMA50"]["daily_curve"])
    ew_curve_df = pd.DataFrame(sim_results["P3_Full880d__Bench_EW_14Tranche"]["daily_curve"])
    q5_curve_df["sig_ts"] = pd.to_datetime(q5_curve_df["signal_date"])
    e1_curve_df["sig_ts"] = pd.to_datetime(e1_curve_df["signal_date"])
    ew_curve_df["sig_ts"] = pd.to_datetime(ew_curve_df["signal_date"])

    for f_meta in eval_p3["folds"]:
        ts0, ts1 = pd.Timestamp(f_meta["test_start"]), pd.Timestamp(f_meta["test_end"])
        m_q5 = q5_curve_df.loc[(q5_curve_df["sig_ts"] >= ts0) & (q5_curve_df["sig_ts"] <= ts1)]
        m_e1 = e1_curve_df.loc[(e1_curve_df["sig_ts"] >= ts0) & (e1_curve_df["sig_ts"] <= ts1)]
        m_ew = ew_curve_df.loc[(ew_curve_df["sig_ts"] >= ts0) & (ew_curve_df["sig_ts"] <= ts1)]

        def _seg_metrics(df_seg: pd.DataFrame) -> Dict[str, Any]:
            r = df_seg["net_return"].values
            eq = np.concatenate([[1.0], np.cumprod(1.0 + r)])
            rmax = np.maximum.accumulate(eq)
            dd = float(np.max((rmax - eq) / rmax))
            sd = float(np.std(r))
            return {
                "days": len(r),
                "cum_return_net": float(eq[-1] - 1.0),
                "sharpe_net": float((np.mean(r) / sd) * np.sqrt(365.0)) if sd > 1e-12 else 0.0,
                "max_drawdown_net": dd,
                "avg_exposure": float(df_seg["market_exposure"].mean()),
            }

        p3_fold_sim_breakdown.append({
            "fold_index": f_meta["fold_index"],
            "test_window": f"{f_meta['test_start']} -> {f_meta['test_end']}",
            "mean_rank_ic_exec_14d": f_meta["fold_eval_exec_14d"].get("mean_rank_ic", 0.0),
            "q5_unhedged": _seg_metrics(m_q5),
            "q5_e1_btc_ema50": _seg_metrics(m_e1),
            "ew_14tranche": _seg_metrics(m_ew),
        })

    # 5. Stage 1 Follow-Up Sensitivity Sweeps (2D Warmup, 2E Collinear 365d, Embargo=0)
    logger.info("Running Stage 1 follow-up sensitivity sweeps (warmup, 365d collinearity, embargo=0)...")
    ones_880 = {dt: 1.0 for dt in dates_880}

    eval_w30 = evaluate_policy("SENS_WARMUP_30D", folds_p3, panel_df, pit, FEATURE_COLS, dataset_hash, min_history_bars=30, fit_all_models=False)
    sim_w30 = simulate_staggered_portfolio(price_book, dates_880, eval_w30["daily_scores_m3"], ones_880, selection_mode="Q5", n_cohorts=14, fee_oneway=FEE_ONEWAY_DEFAULT, strategy_name="Sens_Warmup30d_Q5", regime_flags=regime_bull)

    eval_w90 = evaluate_policy("SENS_WARMUP_90D", folds_p3, panel_df, pit, FEATURE_COLS, dataset_hash, min_history_bars=90, fit_all_models=False)
    sim_w90 = simulate_staggered_portfolio(price_book, dates_880, eval_w90["daily_scores_m3"], ones_880, selection_mode="Q5", n_cohorts=14, fee_oneway=FEE_ONEWAY_DEFAULT, strategy_name="Sens_Warmup90d_Q5", regime_flags=regime_bull)

    cols_no_365 = [c for c in FEATURE_COLS if c != "up_from_365d_low"]
    eval_no365 = evaluate_policy("SENS_DROP_UP365_LOW", folds_p3, panel_df, pit, cols_no_365, dataset_hash, min_history_bars=1, fit_all_models=False)
    sim_no365 = simulate_staggered_portfolio(price_book, dates_880, eval_no365["daily_scores_m3"], ones_880, selection_mode="Q5", n_cohorts=14, fee_oneway=FEE_ONEWAY_DEFAULT, strategy_name="Sens_Drop365Low_Q5", regime_flags=regime_bull)

    folds_emb0 = generate_policy3_contiguous_retrain(cal, eval_end_date="2026-09-11", min_train_days=180, step_days=90, horizon_days=14, embargo_days=0)
    dates_emb0 = [d.date() for d in pd.date_range(folds_emb0[0].test_start, folds_emb0[-1].test_end, freq="D")]
    eval_emb0 = evaluate_policy("SENS_EMBARGO_0D", folds_emb0, panel_df, pit, FEATURE_COLS, dataset_hash, min_history_bars=1, fit_all_models=False)
    sim_emb0 = simulate_staggered_portfolio(price_book, dates_emb0, eval_emb0["daily_scores_m3"], {dt: 1.0 for dt in dates_emb0}, selection_mode="Q5", n_cohorts=14, fee_oneway=FEE_ONEWAY_DEFAULT, strategy_name="Sens_Embargo0d_Q5", regime_flags=regime_bull)

    # 5B. Verify 14-tranche staggered unified portfolio vs 14 independent unnetted 14d subportfolios (unhedged & E1)
    def _verify_independent_cohorts(macro_map: Dict[date, float], name: str) -> Dict[str, Any]:
        cohort_curves = []
        for phase in range(14):
            phase_scores = {
                dt: eval_p3["daily_scores_m3"].get(dt) if (idx % 14 == phase) else None
                for idx, dt in enumerate(dates_880)
            }
            # Hold previous phase cohort scores between its 14-day rebalances while updating macro weight daily
            held_scores = {}
            last_s = None
            for idx, dt in enumerate(dates_880):
                if idx % 14 == phase:
                    last_s = phase_scores[dt]
                held_scores[dt] = last_s
            res_c = simulate_staggered_portfolio(
                price_book, dates_880, held_scores, macro_map,
                selection_mode="Q5", n_cohorts=1, fee_oneway=FEE_ONEWAY_DEFAULT,
                strategy_name=f"{name}_Cohort_{phase}",
            )
            cohort_curves.append(res_c["daily_curve"])

        # Compare simple average of 14 independent return series vs unified 14-tranche portfolio
        indep_daily_rets = np.mean([[r["net_return"] for r in c] for c in cohort_curves], axis=0)
        indep_traded = np.mean([[r["traded_notional_pct"] for r in c] for c in cohort_curves], axis=0)
        indep_fees = np.mean([[r["fee_drag"] for r in c] for c in cohort_curves], axis=0)
        indep_exp = np.mean([[r["market_exposure"] for r in c] for c in cohort_curves], axis=0)
        indep_cum = float(np.prod(1.0 + indep_daily_rets) - 1.0)
        indep_fee_drag = float(1.0 - np.prod(1.0 - indep_fees))
        return {
            "naive_avg_14_indep_cum_return_net": indep_cum,
            "naive_avg_14_indep_fee_drag_pct": indep_fee_drag * 100.0,
            "naive_avg_14_indep_daily_traded_pct": float(np.mean(indep_traded)),
            "naive_avg_14_indep_exposure": float(np.mean(indep_exp)),
            "single_cohort_max_daily_traded_pct": float(max(r["traded_notional_pct"] for r in cohort_curves[0])),
        }

    tranche_verification = {
        "q5_unhedged": {
            "unified_14tranche": {
                "cum_return_net": sim_results["P3_Full880d__M3_Q5_Unhedged"]["summary"]["cum_return_net"],
                "fee_drag_pct": sim_results["P3_Full880d__M3_Q5_Unhedged"]["summary"]["total_fee_drag_pct"],
                "avg_daily_traded_pct": sim_results["P3_Full880d__M3_Q5_Unhedged"]["summary"]["avg_daily_traded_notional_pct"],
                "avg_exposure": sim_results["P3_Full880d__M3_Q5_Unhedged"]["summary"]["avg_market_exposure"],
                "max_daily_traded_pct": float(max(r["traded_notional_pct"] for r in sim_results["P3_Full880d__M3_Q5_Unhedged"]["daily_curve"])),
            },
            "independent_cohorts": _verify_independent_cohorts(ones_880, "Indep_Q5"),
        },
        "q5_e1_btc_ema50": {
            "unified_14tranche": {
                "cum_return_net": sim_results["P3_Full880d__M3_Q5_E1_BTC_EMA50"]["summary"]["cum_return_net"],
                "fee_drag_pct": sim_results["P3_Full880d__M3_Q5_E1_BTC_EMA50"]["summary"]["total_fee_drag_pct"],
                "avg_daily_traded_pct": sim_results["P3_Full880d__M3_Q5_E1_BTC_EMA50"]["summary"]["avg_daily_traded_notional_pct"],
                "avg_exposure": sim_results["P3_Full880d__M3_Q5_E1_BTC_EMA50"]["summary"]["avg_market_exposure"],
                "max_daily_traded_pct": float(max(r["traded_notional_pct"] for r in sim_results["P3_Full880d__M3_Q5_E1_BTC_EMA50"]["daily_curve"])),
            },
            "independent_cohorts": _verify_independent_cohorts(w_e1, "Indep_E1"),
        },
    }

    # 6. Persist deliverable artifacts under data/research/BR-005.2/stage2_outputs/
    out_dir = backend_dir / "data" / "research" / DATASET_ID / "stage2_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save daily equity curves Parquet + CSV
    equity_frames = []
    for run_key, res in sim_results.items():
        df_c = pd.DataFrame(res["daily_curve"])
        df_c.insert(0, "run_id", run_key)
        equity_frames.append(df_c)
    all_equity_df = pd.concat(equity_frames, ignore_index=True)
    equity_parquet = out_dir / "daily_equity_curves.parquet"
    equity_csv = out_dir / "daily_equity_curves.csv"
    all_equity_df.to_parquet(equity_parquet, index=False)
    all_equity_df.to_csv(equity_csv, index=False)

    # Save canonical Policy 3 daily predictions Parquet
    pred_cols = ["symbol", "open_time", "date", "history_bars", "fwd_ret_14d", "fwd_ret_exec_14d", "exit_status_14d", "resolved_14d"] + [
        c for c in eval_p3["pred_df"].columns if c.startswith("score_")
    ]
    pred_parquet = out_dir / "policy3_daily_predictions.parquet"
    eval_p3["pred_df"][pred_cols].to_parquet(pred_parquet, index=False)

    # Save fold-level evaluations JSON
    fold_eval_json = out_dir / "fold_level_evaluations.json"
    fold_payload = {
        "POLICY_3_CONTIGUOUS_RETRAIN": eval_p3["folds"],
        "POLICY_1A_FROZEN_SINGLE": eval_p1a["folds"],
        "POLICY_1B_LEGACY_BRIDGED": eval_p1b["folds"],
        "POLICY_2A_LEGACY_GAP_CASH": eval_p2a["folds"],
        "POLICY_2B_WARMUP_CASH_TO_P3": eval_p2b["folds"],
        "p3_fold_simulation_breakdown": p3_fold_sim_breakdown,
    }
    with open(fold_eval_json, "w", encoding="utf-8") as f:
        json.dump(fold_payload, f, indent=2)

    # 7. Compute Stage 2 SHA-256 manifest (preserving untouched Stage 1 + BR-005 hashes)
    code_files = [
        backend_dir / "app" / "research" / "br005_2" / "stage1_followup.py",
        backend_dir / "app" / "research" / "br005_2" / "walk_forward_v2.py",
        backend_dir / "app" / "research" / "br005_2" / "portfolio_sim_v2.py",
        backend_dir / "app" / "research" / "br005_2" / "study_stage2.py",
    ]
    artifact_files = [
        equity_parquet,
        equity_csv,
        pred_parquet,
        fold_eval_json,
        backend_dir / "BR-005.2-STAGE2-PROPOSAL.md",
    ]

    manifest = {
        "stage1_frozen_hashes": stage1_report["hashes"],
        "stage2_code_sha256": {str(p.relative_to(backend_dir)): sha256_file(p) for p in code_files if p.exists()},
        "stage2_outputs_sha256": {str(p.relative_to(backend_dir)): sha256_file(p) for p in artifact_files if p.exists()},
    }

    final_results = {
        "study_id": "BR-005.2-STAGE2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "governance_status": "RESEARCH_ONLY",
        "stage1_frozen_report_ref": "br005_2_stage1_report.json",
        "stage1_followup_verification": followup,
        "policy_predictive_summaries": {
            "POLICY_3_CONTIGUOUS_RETRAIN_880d": {
                "ic_exec_14d": eval_p3["ic_summary_exec_14d"],
                "ic_close_14d": eval_p3["ic_summary_close_14d"],
            },
            "POLICY_1A_FROZEN_SINGLE_880d": {
                "ic_exec_14d": eval_p1a["ic_summary_exec_14d"],
                "ic_close_14d": eval_p1a["ic_summary_close_14d"],
            },
            "POLICY_1B_LEGACY_BRIDGED_766d": {
                "ic_exec_14d": eval_p1b["ic_summary_exec_14d"],
            },
            "POLICY_2A_LEGACY_GAP_CASH_active364d": {
                "ic_exec_14d": eval_p2a["ic_summary_exec_14d"],
            },
        },
        "portfolio_simulation_summaries": {k: v["summary"] for k, v in sim_results.items()},
        "p3_fold_simulation_breakdown": p3_fold_sim_breakdown,
        "tranche_architecture_verification": tranche_verification,
        "sensitivity_checks": {
            "warmup_lt1_baseline_880d": {
                "ic_exec_14d": eval_p3["ic_summary_exec_14d"]["Model3_LambdaRank"],
                "sim_q5": sim_results["P3_Full880d__M3_Q5_Unhedged"]["summary"],
            },
            "warmup_ge_30d": {
                "ic_exec_14d": eval_w30["ic_summary_exec_14d"]["Model3_LambdaRank"],
                "sim_q5": sim_w30["summary"],
            },
            "warmup_ge_90d": {
                "ic_exec_14d": eval_w90["ic_summary_exec_14d"]["Model3_LambdaRank"],
                "sim_q5": sim_w90["summary"],
            },
            "drop_up_from_365d_low_44features": {
                "ic_exec_14d": eval_no365["ic_summary_exec_14d"]["Model3_LambdaRank"],
                "sim_q5": sim_no365["summary"],
            },
            "embargo_0d_pure_purge_14d": {
                "ic_exec_14d": eval_emb0["ic_summary_exec_14d"]["Model3_LambdaRank"],
                "sim_q5": sim_emb0["summary"],
            },
        },
        "manifest": manifest,
    }

    raw_json_path = backend_dir / "br005_2_stage2_results_raw.json"
    with open(raw_json_path, "w", encoding="utf-8") as f:
        json.dump(final_results, f, indent=2)
    logger.info("BR-005.2 Stage 2 complete. Output written to %s", raw_json_path)
    return final_results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    backend_root = Path(__file__).resolve().parents[3]
    run_stage2_study(backend_root)
