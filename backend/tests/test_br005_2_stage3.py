"""
Automated Verification Suite for BR-005.2 Stage 3
=================================================
Validates:
  1. Discontinuity-safe HAC (Bartlett/Parzen/Hansen-Hodrick) and Moving/Stationary block bootstrap.
  2. Non-overlapping stride inference across all H phase offsets.
  3. Null-calibration behavior (multi-seed B0_Random & within-date permutation Monte Carlo).
  4. Multiple-testing mechanics: WRC, Hansen SPA (bounds & poor-strategy invariance), DSR monotonicity, BH-FDR.
  5. Exact accounting parity between `simulate_staggered_portfolio_stress` and frozen Stage 2 `simulate_staggered_portfolio`,
     plus economic stress monotonicity (fees, slippage, delisting haircuts).
  6. Stage 1 & Stage 2 frozen artifact integrity preservation.
"""

from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ttest_1samp

from app.research.br005_2.data_repair import sha256_file
from app.research.br005_2.portfolio_sim_v2 import FEE_ONEWAY_DEFAULT, PriceBook, simulate_staggered_portfolio
from app.research.br005_2.stats_validation_v2 import (
    benjamini_hochberg_fdr,
    block_bootstrap_mean,
    compute_deflated_sharpe_ratio,
    compute_nonoverlapping_stride_inference,
    compute_segment_hac_stats,
    compute_wrc_and_spa,
    run_fast_null_ic_monte_carlo,
    simulate_staggered_portfolio_stress,
)
from app.research.universe.providers import PITUniverseProvider


class _MockPIT(PITUniverseProvider):
    def __init__(self, records: Dict[str, Dict]):
        self._records = records
        self._df = pd.DataFrame(list(records.values())) if records else pd.DataFrame()

    def eligible_symbols(self, as_of_date) -> set[str]:
        ts = pd.Timestamp(as_of_date)
        out = set()
        for sym, rec in self._records.items():
            ls = pd.Timestamp(rec["listed_date"])
            dl = pd.Timestamp(rec["delisted_date"]) if pd.notna(rec.get("delisted_date")) else None
            if ts >= ls and (dl is None or ts <= dl):
                out.add(sym)
        return out

    def terminal_info(self, symbol: str):
        return self._records.get(symbol)


def _make_exec_df(dates: List[date], opens: List[float], closes: List[float] | None = None) -> pd.DataFrame:
    if closes is None:
        closes = list(opens)
    open_ms = [int(pd.Timestamp(d, tz="UTC").timestamp() * 1000) for d in dates]
    return pd.DataFrame({
        "open_time": open_ms,
        "open": opens,
        "close": closes,
        "trade_count": [100] * len(dates),
    })


def test_segment_hac_respects_discontinuities_and_lag0():
    # Two disconnected segments separated by a discontinuity boundary (idx 2 -> idx 3)
    series = np.array([1.0, 2.0, 3.0, 10.0, 20.0, 30.0])
    segs = np.array([0, 0, 0, 1, 1, 1])

    # Lag 0 must equal MLE std / sqrt(T) across all kernels
    res_l0 = compute_segment_hac_stats(series, lag=0, segment_ids=segs, kernel="bartlett")
    assert res_l0["se_hac"] == pytest.approx(np.std(series, ddof=0) / np.sqrt(len(series)), abs=1e-10)

    # Exact manual Bartlett lag=1 excluding cross-boundary pair (3.0 -> 10.0)
    dev = series - np.mean(series)
    T = len(series)
    gamma0 = np.sum(dev ** 2) / T
    # Within-segment pairs only: (0,1), (1,2) in seg 0 and (3,4), (4,5) in seg 1 (omits (2,3))
    gamma1_seg = (dev[1] * dev[0] + dev[2] * dev[1] + dev[4] * dev[3] + dev[5] * dev[4]) / T
    expected_se_seg = np.sqrt((gamma0 + 2.0 * 0.5 * gamma1_seg) / T)
    res_seg = compute_segment_hac_stats(series, lag=1, segment_ids=segs, kernel="bartlett")
    res_naive = compute_segment_hac_stats(series, lag=1, segment_ids=None, kernel="bartlett")
    assert res_seg["se_hac"] == pytest.approx(float(expected_se_seg), abs=1e-12)
    assert res_seg["se_hac"] != pytest.approx(res_naive["se_hac"], abs=1e-4)

    # Negative truncated Hansen-Hodrick variance must be flagged explicitly instead of hiding
    alt_wave = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(60)])
    res_hh = compute_segment_hac_stats(alt_wave, lag=1, kernel="hansen_hodrick")
    assert res_hh["raw_lrv_negative"] is True
    assert res_hh["se_hac"] > 0.0


def test_discontinuity_safe_bootstrap_never_crosses_segments():
    # Segment 0 is constant 1.0, Segment 1 is constant 2.0 (lengths >= block_len)
    series = np.array([1.0] * 30 + [2.0] * 30)
    segs = np.array([0] * 30 + [1] * 30)
    res_mbb = block_bootstrap_mean(series, block_len=10, n_boot=200, method="moving", segment_ids=segs, seed=42)
    res_stat = block_bootstrap_mean(series, block_len=10, n_boot=200, method="stationary", segment_ids=segs, seed=42)
    assert 1.0 <= res_mbb["ci95_low"] <= res_mbb["ci95_high"] <= 2.0
    assert 1.0 <= res_stat["ci95_low"] <= res_stat["ci95_high"] <= 2.0


def test_nonoverlapping_stride_covers_all_phases_and_matches_ttest():
    rng = np.random.default_rng(11)
    x = rng.normal(0.05, 0.2, size=145)
    out = compute_nonoverlapping_stride_inference(x, horizon_days=14)
    assert out["n_phases"] == 14
    assert sum(p["n_obs"] for p in out["phases"]) == len(x)

    p0 = out["phases"][0]
    t_exp, pv_exp = ttest_1samp(x[0::14], 0.0)
    assert p0["t_stat"] == pytest.approx(float(t_exp), abs=1e-10)
    assert p0["p_value_t"] == pytest.approx(float(pv_exp), abs=1e-10)


def test_null_calibration_and_permutation_rejection_rate():
    # Build synthetic correlated null return panel with ZERO true predictability
    rng = np.random.default_rng(99)
    n_days, n_syms = 120, 25
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    rows = []
    for d in dates:
        mkt = rng.normal(0.0, 0.02)
        rets = mkt + rng.normal(0.0, 0.04, size=n_syms)
        scores = rng.normal(0.0, 1.0, size=n_syms)
        for i in range(n_syms):
            rows.append({
                "date": d,
                "symbol": f"S{i}USDT",
                "fwd_ret_exec_14d": float(rets[i]),
                "score_Model3_LambdaRank": float(scores[i]),
            })
    df = pd.DataFrame(rows)
    res = run_fast_null_ic_monte_carlo(
        df, target_col="fwd_ret_exec_14d", n_random_seeds=80, n_permutations=80, horizon_days=7, seed=123
    )
    b0 = res["b0_random_mc"]
    wp = res["within_date_perm"]
    assert abs(b0["null_ic_mean"]) < 0.015
    assert abs(wp["null_ic_mean"]) < 0.015
    assert 0.0 <= b0["false_sig_rate_t_iid_005"] <= 0.15
    assert 0.0 < b0["empirical_p_ic_one_sided"] <= 1.0


def test_multiple_testing_wrc_spa_dsr_fdr():
    rng = np.random.default_rng(55)
    T = 250
    # Strategy 0 has weak zero edge, adding an awful losing strategy (-0.01/day) must NOT ruin Hansen SPA
    d_base = rng.normal(0.0012, 0.01, size=(T, 2))
    d_with_loser = np.column_stack([d_base, rng.normal(-0.02, 0.01, size=(T, 3))])

    spa_2 = compute_wrc_and_spa(d_base, ["S1", "S2"], block_len=5, n_boot=400, seed=1)
    spa_5 = compute_wrc_and_spa(d_with_loser, ["S1", "S2", "Bad1", "Bad2", "Bad3"], block_len=5, n_boot=400, seed=1)

    assert 0.0 <= spa_5["p_spa_lower"] <= spa_5["p_spa_consistent"] <= spa_5["p_spa_upper"] <= 1.0
    assert spa_2["t_spa_obs"] == pytest.approx(spa_5["t_spa_obs"], abs=1e-10)
    assert spa_2["p_spa_lower"] == pytest.approx(spa_5["p_spa_lower"], abs=0.05)

    # Deflated Sharpe Ratio strictly decreases as trial count increases for positive Sharpe
    r_pos = rng.normal(0.002, 0.015, size=300)
    dsr1 = compute_deflated_sharpe_ratio(r_pos, n_trials=1)
    dsr18 = compute_deflated_sharpe_ratio(r_pos, n_trials=18)
    dsr64 = compute_deflated_sharpe_ratio(r_pos, n_trials=64)
    assert dsr1["dsr"] >= dsr18["dsr"] >= dsr64["dsr"]
    assert dsr1["psr_vs_zero"] == pytest.approx(dsr1["dsr"], abs=1e-10)

    # Benjamini-Hochberg exact check
    q = benjamini_hochberg_fdr([0.001, 0.04, 0.03, 0.80])
    # Sorted p: 0.001 (idx1 -> 0.004), 0.03 (idx2 -> 0.06), 0.04 (idx3 -> 0.05333), 0.80 (idx4 -> 0.80)
    # Monotone backward cap: [0.004, 0.053333, 0.053333, 0.80] mapped back to original positions
    assert q[0] == pytest.approx(0.004, abs=1e-12)
    assert q[1] == pytest.approx(0.04 * 4 / 3, abs=1e-12)
    assert q[2] == pytest.approx(0.04 * 4 / 3, abs=1e-12)
    assert q[3] == pytest.approx(0.80, abs=1e-12)


def test_stress_simulator_matches_stage2_and_monotonic_stress():
    all_dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(45)]
    sig_dates = all_dates[:30]
    syms = ["DELUSDT"] + [f"A{i}USDT" for i in range(9)]
    # DELUSDT delists on day 12 (`2024-01-13`) with verified last close = 50.0 (from Open=100.0)
    delist_d = date(2024, 1, 13)
    records = {}
    exec_bars = {}
    rng = np.random.default_rng(77)

    for s in syms:
        if s == "DELUSDT":
            d_sub = [d for d in all_dates if d <= delist_d]
            opens = [100.0] * len(d_sub)
            closes = [100.0] * (len(d_sub) - 1) + [50.0]
            records[s] = {
                "symbol": s, "listed_date": "2024-01-01", "delisted_date": str(delist_d),
                "last_executable_close": 50.0, "terminal_price_verified": True,
            }
            exec_bars[s] = _make_exec_df(d_sub, opens, closes)
        else:
            opens = list(100.0 * np.cumprod(1.0 + rng.normal(0.001, 0.015, size=len(all_dates))))
            records[s] = {"symbol": s, "listed_date": "2024-01-01", "delisted_date": None, "terminal_price_verified": False}
            exec_bars[s] = _make_exec_df(all_dates, opens, opens)

    pb = PriceBook(exec_bars, _MockPIT(records))
    scores = {
        d: {s: (100.0 if s in ("DELUSDT", "A0USDT") else float(i)) for i, s in enumerate(syms)}
        for d in sig_dates
    }
    macro = {d: 1.0 for d in sig_dates}

    # 1. Exact parity against Stage 2 `simulate_staggered_portfolio`
    ref = simulate_staggered_portfolio(pb, sig_dates, scores, macro, selection_mode="Q5", n_cohorts=14, fee_oneway=FEE_ONEWAY_DEFAULT)
    st0 = simulate_staggered_portfolio_stress(pb, sig_dates, scores, macro, selection_mode="Q5", selection_frac=0.20, n_cohorts=14, fee_oneway=FEE_ONEWAY_DEFAULT)
    assert st0["summary"]["cum_return_net"] == pytest.approx(ref["summary"]["cum_return_net"], abs=1e-12)
    for r1, r2 in zip(ref["daily_curve"], st0["daily_curve"]):
        assert r1["net_equity"] == pytest.approx(r2["net_equity"], abs=1e-12)
        assert r1["fee_paid"] == pytest.approx(r2["fee_paid"], abs=1e-12)

    # 2. Monotonic fee stress (0 < 20 < 50 bps fee drag)
    st_free = simulate_staggered_portfolio_stress(pb, sig_dates, scores, macro, fee_oneway=0.0)
    st_hi = simulate_staggered_portfolio_stress(pb, sig_dates, scores, macro, fee_oneway=0.0050)
    assert st_free["summary"]["cum_return_net"] > st0["summary"]["cum_return_net"] > st_hi["summary"]["cum_return_net"]

    # 3. Delisting haircut stress reduces final net return monotonically
    st_hc50 = simulate_staggered_portfolio_stress(pb, sig_dates, scores, macro, delist_haircut=0.50)
    st_hc100 = simulate_staggered_portfolio_stress(pb, sig_dates, scores, macro, delist_haircut=1.00)
    assert st0["summary"]["cum_return_net"] > st_hc50["summary"]["cum_return_net"] > st_hc100["summary"]["cum_return_net"]


def test_frozen_stage1_stage2_files_remain_untouched():
    backend_dir = Path(__file__).resolve().parents[1]
    assert sha256_file(backend_dir / "br005_2_stage1_report.json") == "e0ef083eb538a8570c05d891def1177ae3673ec42af236d0dc429495bac7b5c2"
    assert sha256_file(backend_dir / "BR-005.2-STAGE2-PROPOSAL.md") == "63b3a99115a28a5d68877a50ec9675074d4645a577fcc9b6a11c00ffae65da04"
    assert sha256_file(backend_dir / "BR-005.2-STAGE2-RESULTS.md") == "b232674111bc47af2b39e9992de25a74f1ac332fad2db536b81f6fefbb54f365"
    assert sha256_file(backend_dir / "br005_2_stage2_results_raw.json") == "1bc67cfcb00217afd1a9d4adf8d55d667eb941c44cd7d0c3255d0c5d35298b8c"
