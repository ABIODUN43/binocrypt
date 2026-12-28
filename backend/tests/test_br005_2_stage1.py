"""
Unit & Integration Tests for BR-005.2 Stage 1: Data, Universe & Feature-Store Repair
====================================================================================
Tests:
  - Fixed `higher_low_count_20d` uses causal `local_low_20` and preserves causality.
  - Timestamp-aligned BTC/ETH relative strength prevents future-date negative slicing
    on delisted assets (`btc_klines[-len(klines):]` regression guard).
  - Timestamp-aligned causal `breadth_series` mapping and future invariance.
  - Exclusion of non-executable zero-trade halt candles (`KLAYUSDT` regression).
  - `PITUniverseProvider` point-in-time listing/delisting eligibility and verified vs
    unresolved terminal settlement (zero fabricated returns).
  - Automated QA verification on rebuilt `BR-005.2` Parquet store when present.
"""

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.research.br005_2.data_repair import (
    DATASET_ID,
    FEATURE_COLS,
    filter_executable_raw_bars,
    run_stage1_integrity_checks,
    compute_causal_market_breadth,
    raw_df_to_klines,
)
from app.research.data.store import ResearchDataStore
from app.research.features import FeatureExtractor
from app.research.universe.providers import PITUniverseProvider


def _make_klines(n: int = 80, start_ts: int = 1695772800000, seed: int = 1, drift: float = 0.002):
    rng = np.random.default_rng(seed)
    day_ms = 86_400_000
    rows = []
    price = 100.0
    for i in range(n):
        ts = start_ts + i * day_ms
        c = max(0.5, price * (1.0 + drift + float(rng.normal(0.0, 0.015))))
        h = max(price, c) * 1.02
        l = min(price, c) * 0.98
        v = float(rng.uniform(1000, 3000))
        rows.append([ts, price, h, l, c, v, ts + day_ms - 1, v * c, 500, v * 0.5, v * c * 0.5, "0"])
        price = c
    return rows


def test_higher_low_count_uses_local_low_and_is_causal():
    klines = _make_klines(n=80, seed=7)
    feat_base = FeatureExtractor.extract_features(klines)

    # Perturb only historical lows inside bars 25..45 while keeping highs/closes fixed
    mod_klines = [list(k) for k in klines]
    for idx in range(25, 45):
        mod_klines[idx][3] = mod_klines[idx][3] * (0.90 if idx % 2 == 0 else 1.01)
    feat_mod = FeatureExtractor.extract_features(mod_klines)

    assert not np.allclose(
        feat_base["higher_low_count_20d"].values,
        feat_mod["higher_low_count_20d"].values,
    ), "higher_low_count_20d ignored low-price structure (reverted to local_high bug)!"

    # Append extreme low crash in future bar and verify causality <= original length
    ext_klines = [list(k) for k in klines] + [
        [klines[-1][0] + 86_400_000, 100.0, 105.0, 0.001, 50.0, 2000.0, klines[-1][6] + 86_400_000, 100000.0, 500, 1000.0, 50000.0, "0"]
    ]
    feat_ext = FeatureExtractor.extract_features(ext_klines)
    np.testing.assert_allclose(
        feat_base["higher_low_count_20d"].values,
        feat_ext["higher_low_count_20d"].iloc[: len(klines)].values,
        rtol=1e-9,
        atol=1e-9,
    )


def test_benchmark_alignment_prevents_future_slice_on_delisted_asset():
    # Simulate asset delisting after 60 days while BTC/ETH continue for 140 days with massive future rally
    btc_full = _make_klines(n=140, seed=11, drift=0.003)
    eth_full = _make_klines(n=140, seed=12, drift=0.001)
    asset_short = _make_klines(n=60, seed=13, drift=0.000)

    # Corrupt future BTC/ETH bars (idx >= 60) with extreme prices
    btc_corrupt = [list(k) for k in btc_full]
    eth_corrupt = [list(k) for k in eth_full]
    for idx in range(60, 140):
        btc_corrupt[idx][4] *= 50.0
        eth_corrupt[idx][4] *= 0.02

    f_clean = FeatureExtractor.extract_features(asset_short, btc_klines=btc_full[:60], eth_klines=eth_full[:60])
    f_against_full = FeatureExtractor.extract_features(asset_short, btc_klines=btc_corrupt, eth_klines=eth_corrupt)

    np.testing.assert_allclose(
        f_clean["rel_strength_btc_7d"].values,
        f_against_full["rel_strength_btc_7d"].values,
        rtol=1e-9,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        f_clean["rel_strength_eth_14d"].values,
        f_against_full["rel_strength_eth_14d"].values,
        rtol=1e-9,
        atol=1e-9,
    )
    # Self-benchmark test: BTC vs BTC must equal 0.0 after initial bar
    f_btc_self = FeatureExtractor.extract_features(btc_full[:60], btc_klines=btc_full, eth_klines=eth_full)
    assert np.max(np.abs(f_btc_self["rel_strength_btc_7d"].values)) < 1e-12


def test_causal_breadth_series_mapping_and_future_invariance():
    klines = _make_klines(n=50, seed=21)
    timestamps = [int(k[0]) for k in klines]
    breadth = pd.Series(np.linspace(0.1, 0.9, len(timestamps)), index=timestamps)
    feat_orig = FeatureExtractor.extract_features(klines, breadth_series=breadth)

    np.testing.assert_allclose(feat_orig["market_breadth_proxy"].values, breadth.values, rtol=1e-9)

    future_ts = timestamps[-1] + 86_400_000
    ext_klines = [list(k) for k in klines] + [
        [future_ts, 100.0, 101.0, 99.0, 100.0, 1000.0, future_ts + 86_399_999, 100000.0, 500, 500.0, 50000.0, "0"]
    ]
    ext_breadth = pd.concat([breadth, pd.Series([0.05], index=[future_ts])])
    feat_ext = FeatureExtractor.extract_features(ext_klines, breadth_series=ext_breadth)
    np.testing.assert_allclose(
        feat_orig["market_breadth_proxy"].values,
        feat_ext["market_breadth_proxy"].iloc[: len(klines)].values,
        rtol=1e-9,
    )


def test_filter_executable_zero_trade_halt_bars():
    raw = pd.DataFrame({
        "open_time": [1000, 2000, 3000],
        "close": [1.0, 1.0, 1.0],
        "volume": [100.0, 0.0, 0.0],
        "trade_count": [50, 0, 0],
    })
    cleaned, excluded = filter_executable_raw_bars(raw)
    assert len(cleaned) == 1
    assert excluded == [2000, 3000]


def test_pit_universe_eligibility_and_terminal_settlement():
    records = pd.DataFrame([
        {
            "symbol": "DELISTED_OK",
            "listed_date": "2023-09-27",
            "delisted_date": "2024-06-17",
            "last_executable_date": "2024-06-17",
            "last_executable_close": 1.076,
            "has_local_raw": True,
            "terminal_price_verified": True,
            "unresolved_flag": False,
        },
        {
            "symbol": "DELISTED_UNVERIFIED",
            "listed_date": "2023-09-27",
            "delisted_date": "2024-07-01",
            "last_executable_date": "2024-07-01",
            "last_executable_close": np.nan,
            "has_local_raw": True,
            "terminal_price_verified": False,
            "unresolved_flag": True,
        },
        {
            "symbol": "LATE_LIST",
            "listed_date": "2023-10-31",
            "delisted_date": pd.NaT,
            "last_executable_date": "2026-09-25",
            "last_executable_close": np.nan,
            "has_local_raw": True,
            "terminal_price_verified": False,
            "unresolved_flag": False,
        },
    ])
    pit = PITUniverseProvider.from_records(records)

    assert "LATE_LIST" not in pit.eligible_symbols(date(2023, 10, 30))
    assert "LATE_LIST" in pit.eligible_symbols(date(2023, 10, 31))
    assert "DELISTED_OK" in pit.eligible_symbols(date(2024, 6, 16))
    assert "DELISTED_OK" not in pit.eligible_symbols(date(2024, 6, 17))

    # Verified terminal liquidation settles at verified exchange close, never invented
    res_ok = pit.resolve_exit("DELISTED_OK", date(2024, 6, 20), target_bar_close=None)
    assert res_ok["resolved"] is True
    assert res_ok["exit_status"] == "TERMINAL_LIQUIDATION_VERIFIED"
    assert res_ok["exit_price"] == pytest.approx(1.076)

    # Unverified terminal price remains NaN and flagged unresolved
    res_bad = pit.resolve_exit("DELISTED_UNVERIFIED", date(2024, 7, 10), target_bar_close=None)
    assert res_bad["resolved"] is False
    assert res_bad["exit_status"] == "UNRESOLVED_TERMINAL_PRICE"
    assert np.isnan(res_bad["exit_price"])
    assert "DELISTED_UNVERIFIED" in pit.unresolved_symbols()


def test_br005_2_rebuilt_store_automated_qa():
    backend_dir = Path(__file__).resolve().parents[1]
    stage_dir = backend_dir / "data" / "research" / DATASET_ID
    pit_csv = stage_dir / "universe_pit_v2.csv"
    if not pit_csv.exists():
        pytest.skip("BR-005.2 Stage 1 feature store not built on disk")

    store = ResearchDataStore(backend_dir / "data")
    pit = PITUniverseProvider(listing_csv=pit_csv)

    exec_bars_by_sym = {}
    for sym in sorted(store.available_symbols(DATASET_ID, "features")):
        raw_df = store.load_raw(sym)
        assert raw_df is not None
        cleaned, _ = filter_executable_raw_bars(raw_df)
        exec_bars_by_sym[sym] = cleaned

    breadth = compute_causal_market_breadth(exec_bars_by_sym, pit)
    btc_klines = raw_df_to_klines(exec_bars_by_sym["BTCUSDT"])
    eth_klines = raw_df_to_klines(exec_bars_by_sym["ETHUSDT"])

    qa = run_stage1_integrity_checks(store, pit, exec_bars_by_sym, breadth, btc_klines, eth_klines)
    assert qa["n_feature_symbols"] == 88
    assert qa["constant_columns"] == []
    assert qa["exact_duplicate_pairs"] == []
    assert qa["perfect_collinear_pairs_ge_0999999"] == []
    assert qa["nan_feature_columns"] == {}
    assert qa["inf_feature_columns"] == {}
    assert qa["duplicate_symbol_timestamp_keys"] == 0
    assert qa["timestamp_alignment_mismatches"] == []
    assert qa["btc_self_rel_strength_7d_max_abs"] < 1e-12
    assert qa["future_contamination_passed"] is True
    assert qa["market_breadth_summary"]["nunique"] > 100
    assert len(FEATURE_COLS) == 45
