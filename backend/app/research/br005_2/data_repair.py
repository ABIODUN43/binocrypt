"""
BR-005.2 Stage 1: Data, Universe, and Feature-Store Repair
===========================================================
Repairs confirmed Stage 1 integrity defects without mutating raw Binance Spot
files or original BR-002 / BR-005 / BR-005.1 research artifacts:
  1. Removes non-executable zero-trade halt bars (e.g., KLAYUSDT 2024-10-29/30).
  2. Builds verifiable PIT universe metadata (`PIT_V2`) from immutable raw bars
     and Binance exchangeInfo / final-hour trade checks, without fabricating
     returns for missing or unresolved assets.
  3. Computes point-in-time cross-sectional market breadth (`Close >= EMA50`)
     across active executable assets on each timestamp t.
  4. Re-extracts all 45 BR-005 features with timestamp-aligned BTC/ETH relative
     strength, causal market breadth, and repaired `higher_low_count_20d`.
  5. Builds horizon labels (7D, 14D, 30D) under BR-005.2 (`data/research/BR-005.2`)
     tracking verified terminal delisting liquidation outcomes and flagging any
     unverifiable terminal prices as unresolved.
  6. Executes automated dataset QA checks and writes SHA-256 manifests.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx
import numpy as np
import pandas as pd

from app.research.data.store import ResearchDataStore
from app.research.features import FeatureExtractor
from app.research.universe.providers import PITUniverseProvider, SBRU_V1_SYMBOLS

logger = logging.getLogger("BR005_2.Stage1")

DATASET_ID = "BR-005.2"
FEATURE_VERSION = "FV2.0_BR005_2"
LABEL_VERSION = "LV2.0_BR005_2"
HORIZONS = [7, 14, 30]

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


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def filter_executable_raw_bars(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, List[int]]:
    """
    Sort raw bars deterministically, deduplicate `open_time`, and exclude
    non-executable zero-trade halt candles (`trade_count <= 0` or `volume <= 0`).
    """
    df = raw_df.sort_values("open_time").drop_duplicates(subset=["open_time"]).reset_index(drop=True)
    exec_mask = (df["trade_count"] > 0) & (df["volume"] > 0) & (df["close"] > 0)
    excluded_ts = df.loc[~exec_mask, "open_time"].astype("int64").tolist()
    cleaned = df.loc[exec_mask].sort_values("open_time").reset_index(drop=True)
    return cleaned, excluded_ts


def raw_df_to_klines(raw_df: pd.DataFrame) -> List[List[Any]]:
    """Convert normalized OHLCV DataFrame rows into Binance kline list format."""
    if raw_df.empty:
        return []
    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trade_count",
        "taker_buy_base_volume", "taker_buy_quote_volume",
    ]
    rows = raw_df[cols].itertuples(index=False, name=None)
    return [
        [
            int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]),
            int(r[6]), float(r[7]), int(r[8]), float(r[9]), float(r[10]), "0",
        ]
        for r in rows
    ]


def fetch_or_load_exchange_verification(
    cache_path: Path,
    universe_symbols: Sequence[str],
    exec_bars_by_sym: Dict[str, pd.DataFrame],
    refresh_remote: bool = False,
) -> Dict[str, Any]:
    """
    Loads cached Binance exchange verification JSON or queries Binance public Spot
    REST API (`exchangeInfo` + `1h` terminal bars for BREAK symbols) to verify
    listing status and last executable liquidation prices.
    """
    if cache_path.exists() and not refresh_remote:
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    resp = httpx.get("https://api.binance.com/api/v3/exchangeInfo", timeout=10.0)
    resp.raise_for_status()
    info_map = {s["symbol"]: s["status"] for s in resp.json()["symbols"]}

    symbol_checks: Dict[str, Dict[str, Any]] = {}
    for sym in sorted(universe_symbols):
        st = info_map.get(sym, "NOT_IN_EXCHANGE_INFO")
        df = exec_bars_by_sym.get(sym)
        entry: Dict[str, Any] = {
            "symbol": sym,
            "binance_status": st,
            "has_local_raw": df is not None and not df.empty,
        }
        if df is not None and not df.empty:
            last_open_ms = int(df["open_time"].iloc[-1])
            last_close = float(df["close"].iloc[-1])
            last_trades = int(df["trade_count"].iloc[-1])
            entry["raw_exec_last_open_time"] = last_open_ms
            entry["raw_exec_last_date"] = str(pd.to_datetime(last_open_ms, unit="ms", utc=True).date())
            entry["raw_exec_last_close"] = last_close
            entry["raw_exec_last_trades"] = last_trades

            if st != "TRADING":
                h_resp = httpx.get(
                    "https://api.binance.com/api/v3/klines",
                    params={"symbol": sym, "interval": "1h", "startTime": last_open_ms, "limit": 48},
                    timeout=10.0,
                )
                h_bars = [b for b in h_resp.json() if int(b[8]) > 0] if h_resp.status_code == 200 else []
                if h_bars:
                    last_1h = h_bars[-1]
                    last_1h_close = float(last_1h[4])
                    entry["last_1h_open_utc"] = str(pd.to_datetime(int(last_1h[0]), unit="ms", utc=True))
                    entry["last_1h_close"] = last_1h_close
                    entry["last_1h_trades"] = int(last_1h[8])
                    entry["terminal_price_verified"] = bool(
                        st == "BREAK" and abs(last_1h_close - last_close) <= 1e-9 and int(last_1h[8]) > 0
                    )
                    entry["terminal_price_source"] = "binance_spot_1d_and_1h_last_trade"
                else:
                    entry["terminal_price_verified"] = False
                    entry["terminal_price_source"] = "unverified_missing_1h"
            else:
                entry["terminal_price_verified"] = False
                entry["terminal_price_source"] = "active_trading"
        else:
            entry["terminal_price_verified"] = False
            entry["terminal_price_source"] = "no_local_raw_data"
        symbol_checks[sym] = entry

    payload = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "https://api.binance.com/api/v3/exchangeInfo",
        "symbol_count": len(symbol_checks),
        "symbols": symbol_checks,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def build_pit_universe_records(
    universe_symbols: Sequence[str],
    exec_bars_by_sym: Dict[str, pd.DataFrame],
    excluded_halt_ts: Dict[str, List[int]],
    exchange_verification: Dict[str, Any],
) -> pd.DataFrame:
    """
    Construct the PIT_V2 universe table for all `universe_symbols`, explicitly
    recording delisted/broken pairs, halt exclusions, verified terminal prices,
    and unresolved missing-data symbols rather than silently dropping them.
    """
    ver_map = exchange_verification.get("symbols", {})
    global_max_ms = max(int(df["open_time"].iloc[-1]) for df in exec_bars_by_sym.values() if not df.empty)

    rows = []
    for sym in sorted(universe_symbols):
        df = exec_bars_by_sym.get(sym)
        v = ver_map.get(sym, {})
        st = v.get("binance_status", "UNKNOWN")
        halt_dates = [
            str(pd.to_datetime(ts, unit="ms", utc=True).date())
            for ts in excluded_halt_ts.get(sym, [])
        ]

        if df is None or df.empty:
            rows.append({
                "symbol": sym,
                "listed_date": pd.NaT,
                "delisted_date": pd.NaT,
                "last_executable_date": pd.NaT,
                "last_executable_close": np.nan,
                "binance_status": st,
                "executable_bars": 0,
                "excluded_zero_trade_bars": len(halt_dates),
                "has_local_raw": False,
                "terminal_price_verified": False,
                "terminal_price_source": v.get("terminal_price_source", "no_local_raw_data"),
                "unresolved_flag": True,
                "notes": f"Absent from local raw Binance store (exchange status={st})",
            })
            continue

        first_ms = int(df["open_time"].iloc[0])
        last_ms = int(df["open_time"].iloc[-1])
        first_dt = str(pd.to_datetime(first_ms, unit="ms", utc=True).date())
        last_dt = str(pd.to_datetime(last_ms, unit="ms", utc=True).date())
        last_close = float(df["close"].iloc[-1])

        is_ended_early = (last_ms < global_max_ms) or (st != "TRADING")
        if is_ended_early:
            verified = bool(v.get("terminal_price_verified", False))
            delisted_dt = last_dt
            unresolved = not verified
            note_parts = []
            if halt_dates:
                note_parts.append(f"Excluded zero-trade halt bars: {','.join(halt_dates)}")
            if verified:
                note_parts.append(f"Verified delisting/break on {last_dt} at {v.get('last_1h_open_utc', '')}")
            else:
                note_parts.append("Ended mid-sample without verified terminal 1h match")
            notes = "; ".join(note_parts)
        else:
            verified = False
            delisted_dt = pd.NaT
            unresolved = False
            notes = "Active through dataset end"

        rows.append({
            "symbol": sym,
            "listed_date": first_dt,
            "delisted_date": delisted_dt,
            "last_executable_date": last_dt,
            "last_executable_close": last_close if is_ended_early else np.nan,
            "binance_status": st,
            "executable_bars": len(df),
            "excluded_zero_trade_bars": len(halt_dates),
            "has_local_raw": True,
            "terminal_price_verified": verified,
            "terminal_price_source": v.get("terminal_price_source", "unknown"),
            "unresolved_flag": unresolved,
            "notes": notes,
        })

    return pd.DataFrame(rows)


def compute_causal_market_breadth(
    exec_bars_by_sym: Dict[str, pd.DataFrame],
    pit_provider: PITUniverseProvider,
) -> pd.Series:
    """
    Compute point-in-time cross-sectional market breadth at every UTC day `open_time`:
    fraction of active executable assets trading at `Close_{i,t} >= EMA50_{i,t}`.
    Uses strictly causal information at or before `t` and excludes pre-listing or
    halted/post-delisting bars.
    """
    records = []
    for sym, df in exec_bars_by_sym.items():
        if df.empty:
            continue
        rec = pit_provider.terminal_info(sym)
        if rec is None or not rec.get("has_local_raw", True):
            continue
        listed_ts = pd.Timestamp(rec["listed_date"])
        delist_ts = rec["delisted_date"]
        dts = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.tz_localize(None)
        valid_mask = dts >= listed_ts
        if pd.notna(delist_ts):
            valid_mask &= dts <= pd.Timestamp(delist_ts)

        ema50 = df["close"].ewm(span=50, adjust=False).mean()
        above_ema50 = (df["close"] >= ema50).astype(float)
        sub = pd.DataFrame({
            "open_time": df.loc[valid_mask, "open_time"].astype("int64"),
            "above": above_ema50.loc[valid_mask],
        })
        records.append(sub)

    all_df = pd.concat(records, ignore_index=True)
    breadth = all_df.groupby("open_time")["above"].mean().sort_index()
    breadth.name = "market_breadth_proxy"
    return breadth


def compute_horizon_labels_with_delisting(
    sym: str,
    exec_df: pd.DataFrame,
    pit_provider: PITUniverseProvider,
    horizons: Sequence[int] = HORIZONS,
) -> pd.DataFrame:
    """
    Compute forward return labels strictly anchored by `open_time` timestamps.
    When a position entered at t < delisted_date has a target horizon past
    delisting, settles at the verified exchange terminal liquidation price or flags
    the row unresolved (`resolved=False`, return=`NaN`).
    """
    n = len(exec_df)
    open_times = exec_df["open_time"].astype("int64").values
    dates = pd.to_datetime(exec_df["open_time"], unit="ms", utc=True).dt.tz_localize(None).dt.date.values
    opens = exec_df["open"].astype(float).values
    closes = exec_df["close"].astype(float).values

    rec = pit_provider.terminal_info(sym) or {}
    delist_dt = rec.get("delisted_date")
    delist_date_val = pd.Timestamp(delist_dt).date() if pd.notna(delist_dt) else None

    labels = pd.DataFrame({
        "symbol": sym,
        "open_time": open_times,
        "open_time_dt": pd.to_datetime(open_times, unit="ms", utc=True),
        "signal_close": closes,
        "entry_open_t1": np.nan,
        "entry_open_time_t1": pd.Series(pd.NA, index=range(n), dtype="Int64"),
        "entry_eligible_t": False,
    })

    if n > 1:
        labels.loc[: n - 2, "entry_open_t1"] = opens[1:]
        labels.loc[: n - 2, "entry_open_time_t1"] = open_times[1:]
        for i in range(n - 1):
            sig_dt = dates[i]
            labels.loc[i, "entry_eligible_t"] = bool(
                delist_date_val is None or sig_dt < delist_date_val
            )

    ts_to_idx = {int(ts): idx for idx, ts in enumerate(open_times)}
    day_ms = 86_400_000

    for h in horizons:
        ret_close = np.full(n, np.nan, dtype=float)
        ret_open_t1 = np.full(n, np.nan, dtype=float)
        exit_open_time = pd.Series(pd.NA, index=range(n), dtype="Int64")
        exit_status = [""] * n
        resolved = np.ones(n, dtype=bool)

        for i in range(n):
            sig_ts = int(open_times[i])
            sig_dt = dates[i]
            target_ts = sig_ts + h * day_ms
            target_dt = pd.to_datetime(target_ts, unit="ms", utc=True).date()
            target_idx = ts_to_idx.get(target_ts)

            if i >= n - 1 or (delist_date_val is not None and sig_dt >= delist_date_val):
                exit_status[i] = "NOT_ENTRY_ELIGIBLE"
                resolved[i] = True
                continue

            if target_idx is not None:
                res = pit_provider.resolve_exit(sym, target_dt, target_bar_close=float(closes[target_idx]))
                exit_open_time.iloc[i] = int(open_times[target_idx])
            else:
                res = pit_provider.resolve_exit(sym, target_dt, target_bar_close=None)
                if res["exit_status"] == "TERMINAL_LIQUIDATION_VERIFIED" and delist_date_val is not None:
                    exit_open_time.iloc[i] = int(open_times[-1])

            exit_status[i] = str(res["exit_status"])
            resolved[i] = bool(res["resolved"])
            ex_price = res["exit_price"]
            if np.isfinite(ex_price) and closes[i] > 0:
                ret_close[i] = (ex_price / closes[i]) - 1.0
                if np.isfinite(opens[i + 1]) and opens[i + 1] > 0:
                    ret_open_t1[i] = (ex_price / opens[i + 1]) - 1.0

        labels[f"fwd_ret_{h}d"] = ret_close
        labels[f"fwd_ret_exec_{h}d"] = ret_open_t1
        labels[f"exit_open_time_{h}d"] = exit_open_time
        labels[f"exit_status_{h}d"] = exit_status
        labels[f"resolved_{h}d"] = resolved

    return labels


def run_stage1_integrity_checks(
    store: ResearchDataStore,
    pit_provider: PITUniverseProvider,
    exec_bars_by_sym: Dict[str, pd.DataFrame],
    breadth_series: pd.Series,
    btc_klines: List[List[Any]],
    eth_klines: List[List[Any]],
) -> Dict[str, Any]:
    """
    Automated QA checks required by BR-005.2 Requirement B:
      - Constant columns
      - Duplicate and perfectly collinear features
      - Missing / infinite values (plus warmup breakdown)
      - Exact timestamp alignment & BTC self-benchmark check
      - Future-data contamination perturbation test on repaired pipeline
    """
    feat_syms = sorted(store.available_symbols(DATASET_ID, "features"))
    feat_frames = []
    label_frames = []
    alignment_mismatches = []
    btc_rel_max_err = None

    for sym in feat_syms:
        f_df = store.load_features(DATASET_ID, sym)
        l_df = store.load_labels(DATASET_ID, sym)
        raw_df = exec_bars_by_sym[sym]

        if f_df is None or l_df is None or len(f_df) != len(raw_df) or len(l_df) != len(raw_df):
            alignment_mismatches.append(sym)
            continue
        if not np.array_equal(f_df["timestamp"].values, raw_df["open_time"].values):
            alignment_mismatches.append(sym)
        if not np.array_equal(l_df["open_time"].values, raw_df["open_time"].values):
            alignment_mismatches.append(sym)

        if sym == "BTCUSDT":
            btc_rel_max_err = float(np.max(np.abs(f_df["rel_strength_btc_7d"].values)))

        f_copy = f_df.copy()
        f_copy["symbol"] = sym
        feat_frames.append(f_copy)
        label_frames.append(l_df)

    panel_feat = pd.concat(feat_frames, ignore_index=True)
    panel_lbl = pd.concat(label_frames, ignore_index=True)

    # 1. Constant columns check
    stds = panel_feat[FEATURE_COLS].std()
    nuniq = panel_feat[FEATURE_COLS].nunique()
    constant_cols = [c for c in FEATURE_COLS if float(stds[c]) <= 1e-12 or int(nuniq[c]) <= 1]

    # 2. Duplicate / collinearity audit:
    #    - exact duplicates or |corr| >= 0.999999 fail structural redundancy gate
    #    - 0.99 <= |corr| < 0.999999 recorded as empirical collinearity monitor
    corr_mat = panel_feat[FEATURE_COLS].corr().abs()
    perfect_collinear_pairs = []
    high_collinear_monitors = []
    exact_duplicate_pairs = []
    for i, c1 in enumerate(FEATURE_COLS):
        for j in range(i + 1, len(FEATURE_COLS)):
            c2 = FEATURE_COLS[j]
            val = float(corr_mat.loc[c1, c2])
            if np.isfinite(val):
                if val >= 0.999999:
                    perfect_collinear_pairs.append({"col1": c1, "col2": c2, "abs_corr": val})
                elif val >= 0.99:
                    high_collinear_monitors.append({"col1": c1, "col2": c2, "abs_corr": val})
            if panel_feat[c1].equals(panel_feat[c2]):
                exact_duplicate_pairs.append([c1, c2])

    # 3. Missing / infinite values + warmup counts
    nan_counts = {c: int(panel_feat[c].isna().sum()) for c in FEATURE_COLS if int(panel_feat[c].isna().sum()) > 0}
    inf_counts = {c: int(np.isinf(panel_feat[c].values).sum()) for c in FEATURE_COLS if int(np.isinf(panel_feat[c].values).sum()) > 0}
    dup_keys = int(panel_feat.duplicated(subset=["symbol", "timestamp"]).sum())

    # 4. Future-data contamination test on real repaired pipeline (WAVESUSDT + BTCUSDT + ETHUSDT + breadth)
    test_sym = "WAVESUSDT" if "WAVESUSDT" in exec_bars_by_sym else feat_syms[0]
    test_klines = raw_df_to_klines(exec_bars_by_sym[test_sym])
    cutoff = len(test_klines) - 10
    cutoff_ts = int(test_klines[cutoff - 1][0])

    orig_slice = FeatureExtractor.extract_features(
        test_klines[:cutoff],
        btc_klines=[k for k in btc_klines if int(k[0]) <= cutoff_ts],
        eth_klines=[k for k in eth_klines if int(k[0]) <= cutoff_ts],
        breadth_series=breadth_series.loc[breadth_series.index <= cutoff_ts],
    )
    perturbed_klines = [list(k) for k in test_klines]
    perturbed_klines[cutoff][4] *= 25.0
    perturbed_klines[cutoff][2] *= 25.0
    perturbed_klines[cutoff][3] *= 0.05
    perturbed_btc = [list(k) for k in btc_klines]
    for k in perturbed_btc:
        if int(k[0]) > cutoff_ts:
            k[4] *= 5.0
    perturbed_eth = [list(k) for k in eth_klines]
    for k in perturbed_eth:
        if int(k[0]) > cutoff_ts:
            k[4] *= 0.2
    perturbed_breadth = breadth_series.copy()
    perturbed_breadth.loc[perturbed_breadth.index > cutoff_ts] = 0.0

    ext_slice = FeatureExtractor.extract_features(
        perturbed_klines,
        btc_klines=perturbed_btc,
        eth_klines=perturbed_eth,
        breadth_series=perturbed_breadth,
    )
    max_future_delta = float(np.max(np.abs(orig_slice[FEATURE_COLS].values - ext_slice[FEATURE_COLS].iloc[:cutoff].values)))

    # 5. Terminal delisting label accounting
    terminal_counts = {
        f"{h}d": panel_lbl[f"exit_status_{h}d"].value_counts().to_dict()
        for h in HORIZONS
    }

    return {
        "n_feature_symbols": len(feat_syms),
        "n_total_observations": len(panel_feat),
        "constant_columns": constant_cols,
        "exact_duplicate_pairs": exact_duplicate_pairs,
        "perfect_collinear_pairs_ge_0999999": perfect_collinear_pairs,
        "high_collinearity_monitors_ge_099": high_collinear_monitors,
        "nan_feature_columns": nan_counts,
        "inf_feature_columns": inf_counts,
        "duplicate_symbol_timestamp_keys": dup_keys,
        "timestamp_alignment_mismatches": alignment_mismatches,
        "btc_self_rel_strength_7d_max_abs": btc_rel_max_err,
        "future_contamination_max_abs_delta": max_future_delta,
        "future_contamination_passed": max_future_delta < 1e-9,
        "warmup_lt_90d_rows": int((panel_feat["history_bars"] < 90).sum()),
        "post_warmup_ge_90d_rows": int((panel_feat["history_bars"] >= 90).sum()),
        "market_breadth_summary": {
            "min": float(panel_feat["market_breadth_proxy"].min()),
            "median": float(panel_feat["market_breadth_proxy"].median()),
            "max": float(panel_feat["market_breadth_proxy"].max()),
            "std": float(panel_feat["market_breadth_proxy"].std()),
            "nunique": int(panel_feat["market_breadth_proxy"].nunique()),
        },
        "rel_strength_vs_mom_correlations": {
            "corr_rel_btc_7d_vs_mom_7d": float(panel_feat["rel_strength_btc_7d"].corr(panel_feat["mom_7d"])),
            "corr_rel_btc_14d_vs_mom_14d": float(panel_feat["rel_strength_btc_14d"].corr(panel_feat["mom_14d"])),
            "corr_rel_eth_7d_vs_mom_7d": float(panel_feat["rel_strength_eth_7d"].corr(panel_feat["mom_7d"])),
            "corr_rel_eth_14d_vs_mom_14d": float(panel_feat["rel_strength_eth_14d"].corr(panel_feat["mom_14d"])),
        },
        "terminal_status_counts": terminal_counts,
        "unresolved_universe_symbols": sorted(pit_provider.unresolved_symbols()),
    }


def _collect_before_after_br002_comparison(
    store: ResearchDataStore,
    br005_2_panel: pd.DataFrame,
) -> Dict[str, Any]:
    """Compare original read-only BR-002 feature stats vs repaired BR-005.2 stats."""
    br002_syms = sorted(store.available_symbols("BR-002", "features"))
    br002_frames = [store.load_features("BR-002", s) for s in br002_syms]
    br002_df = pd.concat([df for df in br002_frames if df is not None], ignore_index=True)

    return {
        "br002_total_rows": len(br002_df),
        "br005_2_total_rows": len(br005_2_panel),
        "excluded_non_executable_bars": len(br002_df) - len(br005_2_panel),
        "br002_market_breadth_std": float(br002_df["market_breadth_proxy"].std()),
        "br005_2_market_breadth_std": float(br005_2_panel["market_breadth_proxy"].std()),
        "br002_corr_rel_btc_14d_vs_mom_14d": float(br002_df["rel_strength_btc_14d"].corr(br002_df["mom_14d"])),
        "br005_2_corr_rel_btc_14d_vs_mom_14d": float(br005_2_panel["rel_strength_btc_14d"].corr(br005_2_panel["mom_14d"])),
        "br002_corr_rel_eth_14d_vs_mom_14d": float(br002_df["rel_strength_eth_14d"].corr(br002_df["mom_14d"])),
        "br005_2_corr_rel_eth_14d_vs_mom_14d": float(br005_2_panel["rel_strength_eth_14d"].corr(br005_2_panel["mom_14d"])),
        "higher_low_count_20d_mean_before": float(br002_df["higher_low_count_20d"].mean()),
        "higher_low_count_20d_mean_after": float(br005_2_panel["higher_low_count_20d"].mean()),
    }


def compute_stage1_manifest(backend_dir: Path, stage_dir: Path) -> Dict[str, Any]:
    """Compute SHA-256 hashes for code, Stage 1 artifacts, and preserved baseline artifacts."""
    code_files = [
        backend_dir / "app" / "research" / "features.py",
        backend_dir / "app" / "research" / "universe" / "providers.py",
        backend_dir / "app" / "research" / "br005_2" / "data_repair.py",
    ]
    preserved_files = [
        backend_dir / "app" / "research" / "br005" / "study_br005.py",
        backend_dir / "app" / "research" / "br005" / "study_br005_1.py",
        backend_dir / "br005_full_results_raw.json",
        backend_dir / "br005_1_results_raw.json",
    ]

    raw_dir = backend_dir / "data" / "raw" / "binance" / "spot"
    raw_hashes = {p.name: sha256_file(p) for p in sorted(raw_dir.glob("*.parquet"))}
    feat_hashes = {p.name: sha256_file(p) for p in sorted((stage_dir / "features").glob("*.parquet"))}
    label_hashes = {p.name: sha256_file(p) for p in sorted((stage_dir / "labels").glob("*.parquet"))}

    def _agg_hash(mapping: Dict[str, str]) -> str:
        joined = "\n".join(f"{k}:{v}" for k, v in sorted(mapping.items()))
        return hashlib.sha256(joined.encode("utf-8")).hexdigest()

    return {
        "code_sha256": {str(p.relative_to(backend_dir)): sha256_file(p) for p in code_files},
        "preserved_originals_sha256": {str(p.relative_to(backend_dir)): sha256_file(p) for p in preserved_files if p.exists()},
        "raw_parquets_count": len(raw_hashes),
        "raw_parquets_aggregate_sha256": _agg_hash(raw_hashes),
        "br005_2_features_count": len(feat_hashes),
        "br005_2_features_aggregate_sha256": _agg_hash(feat_hashes),
        "br005_2_labels_count": len(label_hashes),
        "br005_2_labels_aggregate_sha256": _agg_hash(label_hashes),
        "universe_pit_v2_sha256": sha256_file(stage_dir / "universe_pit_v2.csv"),
        "exchange_verification_sha256": sha256_file(stage_dir / "exchange_verification.json"),
    }


def run_stage1_repair(
    backend_dir: Path,
    refresh_remote_exchange_info: bool = False,
) -> Dict[str, Any]:
    """
    Execute the complete deterministic Stage 1 data and feature-store repair.
    """
    data_dir = backend_dir / "data"
    store = ResearchDataStore(data_dir)
    stage_dir = data_dir / "research" / DATASET_ID
    stage_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & filter executable raw bars
    exec_bars_by_sym: Dict[str, pd.DataFrame] = {}
    excluded_halt_ts: Dict[str, List[int]] = {}
    for sym in sorted(store.raw_symbols()):
        raw_df = store.load_raw(sym)
        if raw_df is None or raw_df.empty:
            continue
        cleaned, halt_ts = filter_executable_raw_bars(raw_df)
        exec_bars_by_sym[sym] = cleaned
        if halt_ts:
            excluded_halt_ts[sym] = halt_ts

    # 2. Verify exchange statuses & construct PIT_V2 universe metadata
    exch_cache = stage_dir / "exchange_verification.json"
    exchange_verification = fetch_or_load_exchange_verification(
        exch_cache, sorted(SBRU_V1_SYMBOLS), exec_bars_by_sym, refresh_remote=refresh_remote_exchange_info
    )
    pit_df = build_pit_universe_records(
        sorted(SBRU_V1_SYMBOLS), exec_bars_by_sym, excluded_halt_ts, exchange_verification
    )
    pit_csv_path = stage_dir / "universe_pit_v2.csv"
    pit_df.to_csv(pit_csv_path, index=False)
    pit_provider = PITUniverseProvider(listing_csv=pit_csv_path)

    # 3. Causal cross-sectional market breadth series
    breadth_series = compute_causal_market_breadth(exec_bars_by_sym, pit_provider)

    # 4. Prepare benchmark klines (BTC & ETH)
    btc_klines = raw_df_to_klines(exec_bars_by_sym["BTCUSDT"])
    eth_klines = raw_df_to_klines(exec_bars_by_sym["ETHUSDT"])

    # 5. Extract repaired causal features & resolved labels for all symbols with raw data
    repaired_feat_panels = []
    for sym, exec_df in sorted(exec_bars_by_sym.items()):
        sym_klines = raw_df_to_klines(exec_df)
        feat_df = FeatureExtractor.extract_features(
            sym_klines,
            btc_klines=btc_klines,
            eth_klines=eth_klines,
            breadth_series=breadth_series,
        )
        feat_df["open_time"] = exec_df["open_time"].astype("int64").values
        feat_df["open_time_dt"] = pd.to_datetime(exec_df["open_time"], unit="ms", utc=True)
        feat_df["is_executable"] = True
        feat_df["history_bars"] = np.arange(1, len(feat_df) + 1, dtype=int)

        store.save_features(
            DATASET_ID,
            sym,
            feat_df,
            feature_version=FEATURE_VERSION,
            universe_type="PIT_V2_SBRU_SEED",
        )
        repaired_feat_panels.append(feat_df.assign(symbol=sym))

        labels_df = compute_horizon_labels_with_delisting(sym, exec_df, pit_provider, horizons=HORIZONS)
        store.save_labels(DATASET_ID, sym, labels_df, label_version=LABEL_VERSION)

    br005_2_panel = pd.concat(repaired_feat_panels, ignore_index=True)

    # 6. Automated QA checks & before/after comparison
    qa = run_stage1_integrity_checks(
        store, pit_provider, exec_bars_by_sym, breadth_series, btc_klines, eth_klines
    )
    comparison = _collect_before_after_br002_comparison(store, br005_2_panel)
    hashes = compute_stage1_manifest(backend_dir, stage_dir)

    report = {
        "stage": "BR-005.2 Stage 1 — Data and Feature-Store Repair",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_id": DATASET_ID,
        "feature_version": FEATURE_VERSION,
        "label_version": LABEL_VERSION,
        "governance_status": "RESEARCH_ONLY",
        "excluded_zero_trade_halt_bars": {
            sym: [str(pd.to_datetime(ts, unit="ms", utc=True).date()) for ts in tss]
            for sym, tss in excluded_halt_ts.items()
        },
        "qa_checks": qa,
        "before_after_comparison": comparison,
        "hashes": hashes,
    }

    report_path = backend_dir / "br005_2_stage1_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info("BR-005.2 Stage 1 complete. Report written to %s", report_path)
    return report


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Run BR-005.2 Stage 1 Data & Feature-Store Repair")
    parser.add_argument(
        "--refresh-exchange-info",
        action="store_true",
        help="Re-fetch Binance exchangeInfo & 1h terminal bars instead of using cached verification JSON",
    )
    args = parser.parse_args()
    backend_root = Path(__file__).resolve().parents[3]
    run_stage1_repair(backend_root, refresh_remote_exchange_info=args.refresh_exchange_info)
