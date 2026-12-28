"""
Automated Verification Suite for BR-005.2 Stage 2
=================================================
Verifies all Stage 2 methodological, simulation, accounting, causality,
delisting, equity-curve, and reproducibility guarantees:
  1. Contiguous calendar coverage across walk-forward policies.
  2. Zero training-label overlap with the prediction period (`maturity_cutoff < test_start`).
  3. Zero future-data contamination across expanding walk-forward folds and macro signals.
  4. Correct 14-day cohort entry/exit rotation cadence (`n_cohorts=14`).
  5. Aggregate cohort weights summing accurately (`spot <= 1.0`, `spot + cash == 1.0`).
  6. Exact cash accounting and gap-cash behavior (`Policy 2A`/`2B` zero fee & zero return in cash gaps).
  7. Exact single 20 bps (`0.0020`) one-way fee deduction (no double-counting on cash transitions).
  8. Verified exchange delisting liquidation (`last_executable_close`) vs unresolved terminal freeze.
  9. Daily mark-to-market equity-curve construction, actual elapsed-calendar CAGR, and regime breakdown.
 10. End-to-end determinism / reproducibility of Stage 2 predictions and simulations.
"""

from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import pytest

from app.research.br005_2.portfolio_sim_v2 import (
    FEE_ONEWAY_DEFAULT,
    PriceBook,
    _solve_post_fee_equity,
    compute_daily_metrics,
    simulate_staggered_portfolio,
)
from app.research.br005_2.study_stage2 import (
    compute_causal_macro_series,
    evaluate_policy,
)
from app.research.br005_2.walk_forward_v2 import (
    WalkForwardFoldV2,
    assert_contiguous_folds,
    generate_legacy_schedule_policies,
    generate_policy1a_frozen_single,
    generate_policy2b_inception_cash,
    generate_policy3_contiguous_retrain,
)
from app.research.universe.providers import PITUniverseProvider


class _MockPIT(PITUniverseProvider):
    """Lightweight in-memory PIT provider for isolated deterministic tests."""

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


def test_contiguous_calendar_coverage_and_no_label_overlap():
    cal = pd.date_range("2023-09-27", "2026-09-11", freq="D")

    folds_p3 = generate_policy3_contiguous_retrain(cal, eval_end_date="2026-09-11")
    folds_p1a = generate_policy1a_frozen_single(cal, eval_start_date=str(folds_p3[0].test_start.date()), eval_end_date="2026-09-11")
    legacy = generate_legacy_schedule_policies(cal, eval_end_date="2026-09-11")
    folds_p1b = legacy["POLICY_1B_LEGACY_BRIDGED"]
    folds_p2a = legacy["POLICY_2A_LEGACY_GAP_CASH"]
    folds_p2b = generate_policy2b_inception_cash(cal, eval_end_date="2026-09-11")

    for name, f_list in [
        ("P3", folds_p3),
        ("P1A", folds_p1a),
        ("P1B", folds_p1b),
        ("P2A", folds_p2a),
        ("P2B", folds_p2b),
    ]:
        assert len(f_list) >= 1, f"{name} produced no folds"
        assert_contiguous_folds(f_list)

        for f in f_list:
            if not f.is_cash_only_gap:
                # Forward target horizon (e.g. 14d) must strictly mature before test_start - embargo
                assert f.label_maturity_cutoff < f.test_start
                gap_days = (f.test_start - f.train_end).days - 1
                assert gap_days >= f.max_horizon_days + f.embargo_days

    assert sum(int((f.test_end - f.test_start).days + 1) for f in folds_p3) == 880
    assert sum(int((f.test_end - f.test_start).days + 1) for f in folds_p2b) == 1081


def test_assert_contiguous_rejects_gaps():
    bad = [
        WalkForwardFoldV2("TEST", 0, pd.Timestamp("2023-09-27"), pd.Timestamp("2024-03-24"), pd.Timestamp("2024-04-07"), pd.Timestamp("2024-04-15"), pd.Timestamp("2024-05-01"), 14, 14, 7),
        WalkForwardFoldV2("TEST", 1, pd.Timestamp("2023-09-27"), pd.Timestamp("2024-04-10"), pd.Timestamp("2024-04-24"), pd.Timestamp("2024-05-03"), pd.Timestamp("2024-06-01"), 14, 14, 7),
    ]
    with pytest.raises(AssertionError):
        assert_contiguous_folds(bad)


def test_no_future_data_contamination_in_walk_forward_and_macro():
    rng = np.random.default_rng(123)
    dates = pd.date_range("2023-09-27", "2024-09-01", freq="D")
    syms = ["BTCUSDT", "ETHUSDT", "A1USDT", "A2USDT", "A3USDT", "A4USDT", "A5USDT", "A6USDT"]

    rows = []
    exec_bars = {}
    records = {}
    for s in syms:
        px = 100.0 + np.cumsum(rng.normal(0.05, 1.0, len(dates)))
        px = np.maximum(5.0, px)
        records[s] = {"symbol": s, "listed_date": "2023-09-27", "delisted_date": None, "terminal_price_verified": False}
        exec_bars[s] = _make_exec_df([d.date() for d in dates], px.tolist(), px.tolist())
        for d, p in zip(dates, px):
            rows.append({
                "symbol": s,
                "open_time": int(d.tz_localize("UTC").timestamp() * 1000),
                "date": d,
                "history_bars": 60,
                "f1": float(rng.normal()),
                "f2": float(rng.normal()),
                "f3": float(rng.normal()),
                "fwd_ret_14d": float(rng.normal(0.0, 0.05)),
                "fwd_ret_exec_14d": float(rng.normal(0.0, 0.05)),
                "exit_status_14d": "MATURED",
                "resolved_14d": True,
                "btc_close": float(p),
                "market_breadth_proxy": float(rng.uniform(0.1, 0.9)),
            })

    panel_base = pd.DataFrame(rows)
    panel_corrupt = panel_base.copy()
    cutoff_ts = pd.Timestamp("2024-06-15")
    mask_future = panel_corrupt["date"] >= cutoff_ts
    panel_corrupt.loc[mask_future, "f1"] *= 500.0
    panel_corrupt.loc[mask_future, "fwd_ret_14d"] = 9.99

    exec_corrupt = {k: v.copy() for k, v in exec_bars.items()}
    btc_df = exec_corrupt["BTCUSDT"]
    fut_ms = int(cutoff_ts.tz_localize("UTC").timestamp() * 1000)
    btc_df.loc[btc_df["open_time"] >= fut_ms, ["open", "close"]] = 1.0

    pit = _MockPIT(records)
    folds = generate_policy3_contiguous_retrain(dates, eval_end_date="2024-09-01", min_train_days=120, step_days=45, horizon_days=14, embargo_days=7)

    eval_base = evaluate_policy("TEST_BASE", [folds[0]], panel_base, pit, ["f1", "f2", "f3"], "hash0", fit_all_models=False)
    eval_corrupt = evaluate_policy("TEST_CORR", [folds[0]], panel_corrupt, pit, ["f1", "f2", "f3"], "hash0", fit_all_models=False)

    # Fold 0 ends before cutoff_ts; future labels/features must leave Fold 0 predictions bit-identical
    assert folds[0].test_end < cutoff_ts
    for dt, scores in eval_base["daily_scores_m3"].items():
        assert scores == eval_corrupt["daily_scores_m3"][dt]

    w_e1_b, w_e2_b, reg_b = compute_causal_macro_series(exec_bars, panel_base)
    w_e1_c, w_e2_c, reg_c = compute_causal_macro_series(exec_corrupt, panel_corrupt)
    for dt in w_e1_b:
        if dt < cutoff_ts.date():
            assert w_e1_b[dt] == w_e1_c[dt]
            assert w_e2_b[dt] == w_e2_c[dt]
            assert reg_b[dt] == reg_c[dt]


def test_14_cohort_cadence_and_weight_conservation():
    # 10 assets, rotate winner each 14-day block vs constant open=100; verify cohort transition step = 1/14
    all_dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(35)]
    sig_dates = all_dates[:25]
    syms = [f"S{i}USDT" for i in range(10)]
    records = {s: {"symbol": s, "listed_date": "2024-01-01", "delisted_date": None, "terminal_price_verified": False} for s in syms}
    pit = _MockPIT(records)
    exec_bars = {s: _make_exec_df(all_dates, [100.0] * len(all_dates)) for s in syms}
    pb = PriceBook(exec_bars, pit)

    # For days 0..13 pick S8, S9 (top 20% = 2 coins). Starting day 14 pick S0, S1 instead.
    daily_scores = {}
    for idx, d in enumerate(sig_dates):
        if idx < 14:
            daily_scores[d] = {s: (10.0 if s in ("S8USDT", "S9USDT") else 1.0) for s in syms}
        else:
            daily_scores[d] = {s: (10.0 if s in ("S0USDT", "S1USDT") else 1.0) for s in syms}

    res = simulate_staggered_portfolio(
        pb, sig_dates, daily_scores, {d: 1.0 for d in sig_dates},
        selection_mode="Q5", n_cohorts=14, fee_oneway=FEE_ONEWAY_DEFAULT,
    )
    curve = res["daily_curve"]

    # Day 0 deploys cohort 0 (1/14 exposure = 7.1428%), day 13 reaches 14/14 = 1.0, stays 1.0 afterward
    assert curve[0]["market_exposure"] == pytest.approx(1.0 / 14.0, abs=1e-9)
    assert curve[13]["market_exposure"] == pytest.approx(1.0, abs=1e-9)

    # Every day has market_exposure <= 1.0 and spot + cash == 1.0
    for rec in curve:
        assert rec["market_exposure"] <= 1.0 + 1e-9
        assert rec["market_exposure"] + rec["cash_exposure"] == pytest.approx(1.0, abs=1e-9)

    # On day 14+k (k=0..10), 1 cohort rotates {S8,S9}->{S0,S1}: exact post-fee net swap
    for k, rec in enumerate(curve[14:]):
        f_ratio = rec["fee_paid"] / rec["v_pre"]
        expected_swap = (2.0 / 14.0) + ((12.0 - 2.0 * k) / 14.0) * f_ratio
        assert rec["traded_notional_pct"] == pytest.approx(expected_swap, abs=1e-10)


def test_single_20bps_fee_no_double_counting_and_cash_accounting():
    # Closed-form test: Buy 100% Spot Day 0 -> Hold Day 1 (cash policy Day 2 -> exit to 100% cash)
    all_dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(6)]
    sig_dates = all_dates[:4]
    records = {"BTCUSDT": {"symbol": "BTCUSDT", "listed_date": "2024-01-01", "delisted_date": None, "terminal_price_verified": False}}
    pb = PriceBook({"BTCUSDT": _make_exec_df(all_dates, [100.0] * len(all_dates))}, _MockPIT(records))

    # Day 0: buy 100% BTC -> Day 1: hold -> Day 2: macro=0 -> Cash -> Day 3: Cash
    macro = {sig_dates[0]: 1.0, sig_dates[1]: 1.0, sig_dates[2]: 0.0, sig_dates[3]: 0.0}
    res = simulate_staggered_portfolio(
        pb, sig_dates, {}, macro,
        selection_mode="BTC", n_cohorts=1, fee_oneway=0.0020,
    )
    curve = res["daily_curve"]

    # Day 0: Cash->BTC pays 20 bps ONCE on post-fee equity: V_post = 1 / (1 + 0.0020)
    expected_vpost_0 = 1.0 / 1.0020
    assert curve[0]["v_post_fee"] == pytest.approx(expected_vpost_0, abs=1e-12)
    assert curve[0]["fee_paid"] == pytest.approx(1.0 - expected_vpost_0, abs=1e-12)

    # Day 1: Zero trades, zero fee
    assert curve[1]["fee_paid"] == pytest.approx(0.0, abs=1e-12)
    assert curve[1]["traded_notional_pct"] == pytest.approx(0.0, abs=1e-12)

    # Day 2: Exit BTC -> Cash pays 20 bps ONCE on Spot notional held (`expected_vpost_0`), NOT 40 bps!
    assert curve[2]["market_exposure"] == 0.0
    assert curve[2]["cash_exposure"] == 1.0
    assert curve[2]["fee_paid"] == pytest.approx(0.0020 * expected_vpost_0, abs=1e-12)

    # Day 3: Pure cash holding -> 0.0 return, 0.0 fee
    assert curve[3]["net_return"] == 0.0
    assert curve[3]["fee_paid"] == 0.0

    # Also verify Policy 2A/2B missing prediction (`daily_scores=None`) forces Q5 into 100% cash
    syms_6 = [f"A{i}USDT" for i in range(6)]
    rec_6 = {s: {"symbol": s, "listed_date": "2024-01-01", "delisted_date": None, "terminal_price_verified": False} for s in syms_6}
    pb_6 = PriceBook({s: _make_exec_df(all_dates, [100.0] * len(all_dates)) for s in syms_6}, _MockPIT(rec_6))
    sc_6 = {sig_dates[0]: {s: float(i) for i, s in enumerate(syms_6)}, sig_dates[1]: None}
    res_q5 = simulate_staggered_portfolio(pb_6, sig_dates[:2], sc_6, {d: 1.0 for d in sig_dates[:2]}, selection_mode="Q5", n_cohorts=1, fee_oneway=0.0020)
    assert res_q5["daily_curve"][0]["market_exposure"] == pytest.approx(1.0, abs=1e-9)
    assert res_q5["daily_curve"][1]["market_exposure"] == 0.0
    assert res_q5["daily_curve"][1]["cash_exposure"] == 1.0

    # Verify solver directly matches exact fixed-point identity
    v_p, fee, tr = _solve_post_fee_equity(100.0, {"A": 50.0}, {"B": 1.0}, 0.0020)
    assert v_p == pytest.approx(100.0 - fee, abs=1e-12)
    assert fee == pytest.approx(0.0020 * tr, abs=1e-12)


def test_verified_delisting_liquidation_and_unresolved_terminal():
    # Part A: Verified delisting on 2024-01-03 liquidates at last_executable_close=40.0 minus 20 bps
    dates_full = [date(2024, 1, 1) + timedelta(days=i) for i in range(6)]
    dates_short = dates_full[:3]  # Last Open is 2024-01-03; 2024-01-04 Open is missing
    pit_ver = _MockPIT({
        "DEADUSDT": {
            "symbol": "DEADUSDT",
            "listed_date": "2024-01-01",
            "delisted_date": "2024-01-03",
            "last_executable_close": 40.0,
            "terminal_price_verified": True,
        }
    })
    df_dead = _make_exec_df(dates_short, [100.0, 100.0, 80.0], [100.0, 80.0, 40.0])
    pb_ver = PriceBook({"DEADUSDT": df_dead}, pit_ver)

    res_ver = simulate_staggered_portfolio(
        pb_ver, dates_full[:3], {d: {"DEADUSDT": 1.0} for d in dates_full[:3]},
        {d: 1.0 for d in dates_full[:3]}, selection_mode="EW", n_cohorts=1, fee_oneway=0.0020,
    )
    c = res_ver["daily_curve"]
    # Signal 2024-01-01 buys at Open 2024-01-02 = 100 -> MTM at Open 2024-01-03 = 80 (-20%)
    # Signal 2024-01-02 holds at Open 2024-01-03 = 80 -> delists end of 2024-01-03 at 40.0 - 20bps
    assert c[1]["delisting_liquidations"] == 1
    assert c[1]["unresolved_events"] == 0
    assert res_ver["summary"]["delisting_liquidations_count"] == 1
    # Final return reflects drop 100 -> 40 plus buy & liquidation fees (~ -60.16%)
    expected_final = (1.0 / 1.0020) * (40.0 / 100.0) * (1.0 - 0.0020)
    assert c[-1]["net_equity"] == pytest.approx(expected_final, abs=1e-10)

    # Part B: Unresolved terminal asset freezes mark and increments `unresolved_terminal_events`
    pit_unres = _MockPIT({
        "MYSTUSDT": {
            "symbol": "MYSTUSDT",
            "listed_date": "2024-01-01",
            "delisted_date": "2024-01-03",
            "last_executable_close": np.nan,
            "terminal_price_verified": False,
            "unresolved_flag": True,
        }
    })
    pb_unres = PriceBook({"MYSTUSDT": df_dead}, pit_unres)
    res_unres = simulate_staggered_portfolio(
        pb_unres, dates_full[:3], {d: {"MYSTUSDT": 1.0} for d in dates_full[:3]},
        {d: 1.0 for d in dates_full[:3]}, selection_mode="EW", n_cohorts=1, fee_oneway=0.0020,
    )
    assert res_unres["summary"]["unresolved_terminal_events"] >= 1
    assert res_unres["summary"]["delisting_liquidations_count"] == 0


def test_daily_equity_metrics_calendar_cagr_and_regime_breakdown():
    # Two-day curve (+10% then +10% => +21% total across 2 elapsed calendar days)
    recs = [
        {"signal_date": "2024-01-01", "exec_date": "2024-01-02", "net_return": 0.10, "gross_return": 0.10, "fee_drag": 0.0, "fee_paid": 0.0, "traded_notional_pct": 0.0, "unnetted_cohort_traded_pct": 0.0, "market_exposure": 1.0, "cash_exposure": 0.0, "delisting_liquidations": 0, "unresolved_events": 0},
        {"signal_date": "2024-01-02", "exec_date": "2024-01-03", "net_return": 0.10, "gross_return": 0.10, "fee_drag": 0.0, "fee_paid": 0.0, "traded_notional_pct": 0.0, "unnetted_cohort_traded_pct": 0.0, "market_exposure": 1.0, "cash_exposure": 0.0, "delisting_liquidations": 0, "unresolved_events": 0},
    ]
    # Pass datetime.date keys to verify normalized lookup populates both bull & bear regimes
    flags = {date(2024, 1, 1): True, date(2024, 1, 2): False}
    m = compute_daily_metrics(recs, "TEST", regime_flags=flags)

    assert m["elapsed_calendar_days"] == 2
    assert m["cum_return_net"] == pytest.approx(0.21, abs=1e-12)
    assert m["cagr_net"] == pytest.approx((1.21 ** (365.0 / 2.0)) - 1.0, rel=1e-9)
    assert "bull_btc_ge_ema50" in m["regime_breakdown"]
    assert "bear_btc_lt_ema50" in m["regime_breakdown"]
    assert m["regime_breakdown"]["bull_btc_ge_ema50"]["days"] == 1
    assert m["regime_breakdown"]["bear_btc_lt_ema50"]["days"] == 1


def test_reproducibility_deterministic_sim_and_stage2_manifest():
    # Two independent simulation calls produce bit-identical equity curves & metrics
    all_dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(25)]
    syms = [f"R{i}USDT" for i in range(6)]
    rec = {s: {"symbol": s, "listed_date": "2024-01-01", "delisted_date": None, "terminal_price_verified": False} for s in syms}
    rng = np.random.default_rng(99)
    bars = {s: _make_exec_df(all_dates, (10.0 + np.cumsum(rng.normal(0.01, 0.3, len(all_dates)))).clip(1.0).tolist()) for s in syms}
    pb = PriceBook(bars, _MockPIT(rec))
    scores = {d: {s: float(rng.normal()) for s in syms} for d in all_dates[:20]}
    macro = {d: 1.0 for d in all_dates[:20]}
    r1 = simulate_staggered_portfolio(pb, all_dates[:20], scores, macro, selection_mode="Q5", n_cohorts=14, fee_oneway=0.0020)
    r2 = simulate_staggered_portfolio(pb, all_dates[:20], scores, macro, selection_mode="Q5", n_cohorts=14, fee_oneway=0.0020)
    assert r1["summary"] == r2["summary"]
    assert r1["daily_curve"] == r2["daily_curve"]

    backend_dir = Path(__file__).resolve().parents[1]
    raw_json = backend_dir / "br005_2_stage2_results_raw.json"
    if not raw_json.exists():
        pytest.skip("Stage 2 outputs not present in lightweight test environment")
    import hashlib
    import json
    with open(raw_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["governance_status"] == "RESEARCH_ONLY"
    assert "P3_Full880d__M3_Q5_Unhedged" in data["portfolio_simulation_summaries"]
    p3_q5 = data["portfolio_simulation_summaries"]["P3_Full880d__M3_Q5_Unhedged"]
    assert p3_q5["elapsed_calendar_days"] == 880
    assert len(p3_q5.get("regime_breakdown", {})) == 2
    for rel_path, expected_sha in data["manifest"]["stage2_outputs_sha256"].items():
        fp = backend_dir / rel_path
        assert fp.exists(), f"Missing Stage 2 artifact: {rel_path}"
        actual_sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"SHA-256 mismatch for {rel_path}"
