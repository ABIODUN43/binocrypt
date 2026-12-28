"""
BR-005.2 Stage 1 Follow-Up Verification (Requirements 2A - 2E)
==============================================================
Read-only verification of frozen Stage 1 artifacts (`BR-005.2`, `raw`):
  2A. Calendar continuity & zero-trade bar positioning (KLAYUSDT trailing vs internal).
  2B. Exchange verification evidence for listing/delisting & terminal prices.
  2C. Explicit accounting for unresolved symbols (APIUSDT, KASUSDT, NUUSDT).
  2D. Warmup sensitivity inspection (`history_bars` thresholds & early-window stats).
  2E. Empirical divergence & collinearity analysis of `up_from_365d_low` vs `dist_from_atl`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from app.research.data.store import ResearchDataStore
from app.research.br005_2.data_repair import DATASET_ID, filter_executable_raw_bars


def run_stage1_followup_audit(backend_dir: Path) -> Dict[str, Any]:
    data_dir = backend_dir / "data"
    store = ResearchDataStore(data_dir)
    stage_dir = data_dir / "research" / DATASET_ID

    pit_df = pd.read_csv(stage_dir / "universe_pit_v2.csv")
    with open(stage_dir / "exchange_verification.json", "r", encoding="utf-8") as f:
        exch = json.load(f)

    # 2A. Verify calendar continuity across all 88 raw & BR-005.2 symbols
    day_ms = 86_400_000
    internal_gaps: List[Dict[str, Any]] = []
    halt_bar_positions: List[Dict[str, Any]] = []
    feature_row_mismatches: List[str] = []

    collinear_diffs_all = []
    collinear_yr1 = []
    collinear_yr2_3 = []
    up365_vals = []
    atl_vals = []
    warmup_counts = {"lt_30": 0, "ge_30_lt_90": 0, "ge_90": 0, "total": 0}

    for sym in sorted(store.raw_symbols()):
        raw_df = store.load_raw(sym).sort_values("open_time").reset_index(drop=True)
        feat_df = store.load_features(DATASET_ID, sym)
        lbl_df = store.load_labels(DATASET_ID, sym)
        cleaned_df, excluded_ts = filter_executable_raw_bars(raw_df)

        # Check internal gaps in executable series
        diffs = cleaned_df["open_time"].diff().dropna()
        bad_diffs = diffs[diffs != day_ms]
        if len(bad_diffs) > 0:
            internal_gaps.append({"symbol": sym, "gap_count": int(len(bad_diffs))})

        if excluded_ts:
            last_exec_ts = int(cleaned_df["open_time"].iloc[-1])
            is_strictly_trailing = all(ts > last_exec_ts for ts in excluded_ts)
            halt_bar_positions.append({
                "symbol": sym,
                "excluded_timestamps_ms": excluded_ts,
                "excluded_dates_utc": [str(pd.to_datetime(ts, unit="ms", utc=True).date()) for ts in excluded_ts],
                "last_executable_date_utc": str(pd.to_datetime(last_exec_ts, unit="ms", utc=True).date()),
                "strictly_trailing_after_last_trade": is_strictly_trailing,
            })

        if not np.array_equal(feat_df["open_time"].values, cleaned_df["open_time"].values) or not np.array_equal(lbl_df["open_time"].values, cleaned_df["open_time"].values):
            feature_row_mismatches.append(sym)

        # 2D warmup stats
        hb = feat_df["history_bars"].values
        warmup_counts["lt_30"] += int((hb < 30).sum())
        warmup_counts["ge_30_lt_90"] += int(((hb >= 30) & (hb < 90)).sum())
        warmup_counts["ge_90"] += int((hb >= 90).sum())
        warmup_counts["total"] += len(hb)

        # 2E 365d low vs ATL divergence
        diff_365 = np.abs(feat_df["up_from_365d_low"].values - feat_df["dist_from_atl"].values)
        collinear_diffs_all.append(diff_365)
        collinear_yr1.append(diff_365[hb <= 365])
        if np.any(hb > 365):
            collinear_yr2_3.append(diff_365[hb > 365])
        up365_vals.append(feat_df["up_from_365d_low"].values)
        atl_vals.append(feat_df["dist_from_atl"].values)

    all_diff = np.concatenate(collinear_diffs_all)
    yr1_diff = np.concatenate(collinear_yr1)
    yr23_diff = np.concatenate(collinear_yr2_3) if collinear_yr2_3 else np.array([])
    all_up365 = np.concatenate(up365_vals)
    all_atl = np.concatenate(atl_vals)

    # 2B & 2C: Extract verification evidence for BREAK, TIAUSDT, and unresolved missing raw symbols
    delisted_evidence = []
    unresolved_evidence = []
    late_listed_evidence = []
    ver_map = exch.get("symbols", {})

    for _, row in pit_df.iterrows():
        sym = str(row["symbol"])
        v = ver_map.get(sym, {})
        if not bool(row["has_local_raw"]):
            unresolved_evidence.append({
                "symbol": sym,
                "binance_status": str(row["binance_status"]),
                "has_local_raw": False,
                "unresolved_flag": bool(row["unresolved_flag"]),
                "treatment": "Explicitly excluded with unresolved_flag=True; zero invented prices/returns.",
            })
        elif str(row["binance_status"]) != "TRADING":
            delisted_evidence.append({
                "symbol": sym,
                "listed_date": str(row["listed_date"]),
                "delisted_date": str(row["delisted_date"]),
                "last_executable_date": str(row["last_executable_date"]),
                "last_executable_close": float(row["last_executable_close"]),
                "binance_status": str(row["binance_status"]),
                "last_1h_open_utc": v.get("last_1h_open_utc"),
                "last_1h_close": v.get("last_1h_close"),
                "last_1h_trades": v.get("last_1h_trades"),
                "terminal_price_verified": bool(row["terminal_price_verified"]),
                "excluded_zero_trade_bars": int(row["excluded_zero_trade_bars"]),
            })
        elif str(row["listed_date"]) > "2023-09-27":
            late_listed_evidence.append({
                "symbol": sym,
                "listed_date": str(row["listed_date"]),
                "executable_bars": int(row["executable_bars"]),
                "binance_status": str(row["binance_status"]),
            })

    return {
        "check_2a_calendar_continuity": {
            "internal_date_gaps": internal_gaps,
            "zero_trade_halt_bar_positions": halt_bar_positions,
            "feature_label_alignment_mismatches": feature_row_mismatches,
            "calendar_compression_detected": bool(len(internal_gaps) > 0 or any(not h["strictly_trailing_after_last_trade"] for h in halt_bar_positions)),
        },
        "check_2b_delisting_and_listing_evidence": {
            "exchange_info_verified_at_utc": exch.get("verified_at_utc"),
            "active_full_span_count": int(((pit_df["binance_status"] == "TRADING") & (pit_df["executable_bars"] == 1095)).sum()),
            "late_listed_symbols": late_listed_evidence,
            "delisted_break_symbols": delisted_evidence,
        },
        "check_2c_unresolved_symbols": unresolved_evidence,
        "check_2d_warmup_row_distribution": warmup_counts,
        "check_2e_collinear_365d_low_analysis": {
            "overall_pearson_corr": float(np.corrcoef(all_up365, all_atl)[0, 1]),
            "pct_rows_differ_gt_1e6_overall": float(np.mean(all_diff > 1e-6) * 100.0),
            "pct_rows_differ_gt_1e6_bars_le_365": float(np.mean(yr1_diff > 1e-6) * 100.0),
            "pct_rows_differ_gt_1e6_bars_gt_365": float(np.mean(yr23_diff > 1e-6) * 100.0) if len(yr23_diff) else 0.0,
            "corr_bars_gt_365": float(np.corrcoef(
                np.concatenate([store.load_features(DATASET_ID, s).loc[lambda d: d["history_bars"] > 365, "up_from_365d_low"].values for s in sorted(store.raw_symbols()) if (store.load_features(DATASET_ID, s)["history_bars"] > 365).any()]),
                np.concatenate([store.load_features(DATASET_ID, s).loc[lambda d: d["history_bars"] > 365, "dist_from_atl"].values for s in sorted(store.raw_symbols()) if (store.load_features(DATASET_ID, s)["history_bars"] > 365).any()]),
            )[0, 1]),
            "max_abs_diff": float(np.max(all_diff)),
        },
    }


if __name__ == "__main__":
    backend_root = Path(__file__).resolve().parents[3]
    out = run_stage1_followup_audit(backend_root)
    print(json.dumps(out, indent=2))
