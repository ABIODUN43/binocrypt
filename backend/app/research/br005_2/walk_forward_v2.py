"""
BR-005.2 Stage 2: Contiguous Walk-Forward Protocol & Deployment Policies
========================================================================
Eliminates the legacy 135-day test gaps and enforces strict forward-label
maturity (`label_maturity <= test_start - 1 - embargo_days`) across three
separately evaluated deployment policies:
  - POLICY_1A_FROZEN_SINGLE: Fold 0 model frozen for entire OOS period.
  - POLICY_1B_LEGACY_BRIDGED: Legacy 4-fold schedule where prior frozen model
    continues generating daily predictions through the 135d purge/embargo gaps.
  - POLICY_2A_LEGACY_GAP_CASH: Legacy 4-fold schedule holding 100% cash whenever
    no newly matured model is active (all 766 elapsed days accounted for).
  - POLICY_2B_WARMUP_CASH_TO_P3: Full calendar inception (2023-09-27) holding cash
    through initial 201d training+maturity warmup, then Policy 3 continuously.
  - POLICY_3_CONTIGUOUS_RETRAIN: Canonical scheduled expanding retrain every 90d
    using only observations matured >= 7d before test_start (purge=H=14d, embargo=7d).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional
import pandas as pd


@dataclass(frozen=True)
class WalkForwardFoldV2:
    policy_id: str
    fold_index: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    label_maturity_cutoff: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    max_horizon_days: int
    purge_days: int
    embargo_days: int
    is_cash_only_gap: bool = False
    model_source_fold: Optional[int] = None

    def to_metadata_dict(self) -> Dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "fold_index": self.fold_index,
            "train_start": str(self.train_start.date()),
            "train_end": str(self.train_end.date()),
            "label_maturity_cutoff": str(self.label_maturity_cutoff.date()),
            "test_start": str(self.test_start.date()),
            "test_end": str(self.test_end.date()),
            "train_days": int((self.train_end - self.train_start).days + 1),
            "test_days": int((self.test_end - self.test_start).days + 1),
            "max_horizon_days": self.max_horizon_days,
            "purge_days": self.purge_days,
            "embargo_days": self.embargo_days,
            "is_cash_only_gap": self.is_cash_only_gap,
            "model_source_fold": self.model_source_fold if self.model_source_fold is not None else self.fold_index,
        }


def _normalize_calendar(dates: pd.DatetimeIndex | pd.Series) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(pd.to_datetime(dates, utc=True)).tz_localize(None).floor("D")
    return pd.DatetimeIndex(sorted(idx.unique()))


def generate_policy3_contiguous_retrain(
    calendar_dates: pd.DatetimeIndex,
    eval_end_date: str = "2026-09-11",
    min_train_days: int = 180,
    step_days: int = 90,
    horizon_days: int = 14,
    embargo_days: int = 7,
) -> List[WalkForwardFoldV2]:
    """
    Canonical scheduled expanding retraining:
      - `purge_days = horizon_days` prevents training target overlap with [test_start, test_end].
      - `embargo_days` provides post-maturity causal buffer before `test_start`.
      - Test folds are strictly contiguous (`test_start_k = test_end_{k-1} + 1d`).
    """
    cal = _normalize_calendar(calendar_dates)
    origin = cal[0]
    end_cap = min(cal[-1], pd.Timestamp(eval_end_date))
    purge_days = horizon_days
    total_buffer = purge_days + embargo_days

    first_train_end = origin + pd.Timedelta(days=min_train_days - 1)
    test_cursor = first_train_end + pd.Timedelta(days=total_buffer + 1)

    folds: List[WalkForwardFoldV2] = []
    f_idx = 0
    while test_cursor <= end_cap:
        test_end = min(test_cursor + pd.Timedelta(days=step_days - 1), end_cap)
        train_end = test_cursor - pd.Timedelta(days=total_buffer + 1)
        maturity_cutoff = train_end + pd.Timedelta(days=horizon_days)
        assert maturity_cutoff < test_cursor, "Label maturity violates zero-overlap constraint!"

        folds.append(WalkForwardFoldV2(
            policy_id="POLICY_3_CONTIGUOUS_RETRAIN",
            fold_index=f_idx,
            train_start=origin,
            train_end=train_end,
            label_maturity_cutoff=maturity_cutoff,
            test_start=test_cursor,
            test_end=test_end,
            max_horizon_days=horizon_days,
            purge_days=purge_days,
            embargo_days=embargo_days,
            is_cash_only_gap=False,
            model_source_fold=f_idx,
        ))
        test_cursor = test_end + pd.Timedelta(days=1)
        f_idx += 1
    return folds


def generate_policy1a_frozen_single(
    calendar_dates: pd.DatetimeIndex,
    eval_start_date: str = "2024-04-15",
    eval_end_date: str = "2026-09-11",
    min_train_days: int = 180,
    horizon_days: int = 14,
    embargo_days: int = 7,
) -> List[WalkForwardFoldV2]:
    """
    Policy 1A: Train a single model on the initial matured training block and
    keep it frozen across the entire contiguous OOS horizon.
    """
    cal = _normalize_calendar(calendar_dates)
    origin = cal[0]
    test_start = pd.Timestamp(eval_start_date)
    test_end = min(cal[-1], pd.Timestamp(eval_end_date))
    train_end = origin + pd.Timedelta(days=min_train_days - 1)
    maturity_cutoff = train_end + pd.Timedelta(days=horizon_days)
    assert maturity_cutoff <= test_start - pd.Timedelta(days=embargo_days + 1)

    return [WalkForwardFoldV2(
        policy_id="POLICY_1A_FROZEN_SINGLE",
        fold_index=0,
        train_start=origin,
        train_end=train_end,
        label_maturity_cutoff=maturity_cutoff,
        test_start=test_start,
        test_end=test_end,
        max_horizon_days=horizon_days,
        purge_days=horizon_days,
        embargo_days=embargo_days,
        is_cash_only_gap=False,
        model_source_fold=0,
    )]


def generate_legacy_schedule_policies(
    calendar_dates: pd.DatetimeIndex,
    eval_end_date: str = "2026-09-11",
    min_train_days: int = 180,
    step_days: int = 90,
    legacy_purge_days: int = 90,
    legacy_embargo_days: int = 45,
    horizon_days: int = 14,
) -> Dict[str, List[WalkForwardFoldV2]]:
    """
    Builds exact continuous timelines for the two legacy-lag policies over the
    BR-005 OOS span (`2024-08-07 -> 2026-09-11`):
      - POLICY_1B_LEGACY_BRIDGED: prior frozen model predicts across each 135d gap.
      - POLICY_2A_LEGACY_GAP_CASH: strategy moves to 100% cash inside each 135d gap.
    """
    cal = _normalize_calendar(calendar_dates)
    origin = cal[0]
    end_cap = min(cal[-1], pd.Timestamp(eval_end_date))
    total_gap = legacy_purge_days + legacy_embargo_days

    base_folds: List[WalkForwardFoldV2] = []
    train_end = origin + pd.Timedelta(days=min_train_days)
    f_idx = 0
    while True:
        test_start = train_end + pd.Timedelta(days=total_gap)
        if test_start > end_cap:
            break
        test_end = min(test_start + pd.Timedelta(days=step_days), end_cap)
        base_folds.append(WalkForwardFoldV2(
            policy_id="LEGACY_CORE",
            fold_index=f_idx,
            train_start=origin,
            train_end=train_end,
            label_maturity_cutoff=train_end + pd.Timedelta(days=horizon_days),
            test_start=test_start,
            test_end=test_end,
            max_horizon_days=horizon_days,
            purge_days=legacy_purge_days,
            embargo_days=legacy_embargo_days,
            is_cash_only_gap=False,
            model_source_fold=f_idx,
        ))
        train_end = test_end
        f_idx += 1

    bridged: List[WalkForwardFoldV2] = []
    gap_cash: List[WalkForwardFoldV2] = []
    seg_idx_b = 0
    seg_idx_c = 0

    for i, bf in enumerate(base_folds):
        next_start = base_folds[i + 1].test_start if i + 1 < len(base_folds) else (end_cap + pd.Timedelta(days=1))
        bridged_end = min(next_start - pd.Timedelta(days=1), end_cap)
        bridged.append(WalkForwardFoldV2(
            policy_id="POLICY_1B_LEGACY_BRIDGED",
            fold_index=seg_idx_b,
            train_start=bf.train_start,
            train_end=bf.train_end,
            label_maturity_cutoff=bf.label_maturity_cutoff,
            test_start=bf.test_start,
            test_end=bridged_end,
            max_horizon_days=horizon_days,
            purge_days=legacy_purge_days,
            embargo_days=legacy_embargo_days,
            is_cash_only_gap=False,
            model_source_fold=bf.fold_index,
        ))
        seg_idx_b += 1

        gap_cash.append(WalkForwardFoldV2(
            policy_id="POLICY_2A_LEGACY_GAP_CASH",
            fold_index=seg_idx_c,
            train_start=bf.train_start,
            train_end=bf.train_end,
            label_maturity_cutoff=bf.label_maturity_cutoff,
            test_start=bf.test_start,
            test_end=bf.test_end,
            max_horizon_days=horizon_days,
            purge_days=legacy_purge_days,
            embargo_days=legacy_embargo_days,
            is_cash_only_gap=False,
            model_source_fold=bf.fold_index,
        ))
        seg_idx_c += 1

        if bf.test_end < end_cap and bf.test_end + pd.Timedelta(days=1) < next_start:
            gap_cash.append(WalkForwardFoldV2(
                policy_id="POLICY_2A_LEGACY_GAP_CASH",
                fold_index=seg_idx_c,
                train_start=bf.train_start,
                train_end=bf.train_end,
                label_maturity_cutoff=bf.label_maturity_cutoff,
                test_start=bf.test_end + pd.Timedelta(days=1),
                test_end=min(next_start - pd.Timedelta(days=1), end_cap),
                max_horizon_days=horizon_days,
                purge_days=legacy_purge_days,
                embargo_days=legacy_embargo_days,
                is_cash_only_gap=True,
                model_source_fold=None,
            ))
            seg_idx_c += 1

    return {
        "POLICY_1B_LEGACY_BRIDGED": bridged,
        "POLICY_2A_LEGACY_GAP_CASH": gap_cash,
    }


def generate_policy2b_inception_cash(
    calendar_dates: pd.DatetimeIndex,
    eval_end_date: str = "2026-09-11",
    min_train_days: int = 180,
    step_days: int = 90,
    horizon_days: int = 14,
    embargo_days: int = 7,
) -> List[WalkForwardFoldV2]:
    """
    Policy 2B: Full dataset inception timeline (`2023-09-27 -> eval_end_date`),
    explicitly holding 100% cash during initial training+maturation warmup,
    followed continuously by Policy 3 scheduled expanding folds.
    """
    cal = _normalize_calendar(calendar_dates)
    origin = cal[0]
    p3_folds = generate_policy3_contiguous_retrain(
        cal,
        eval_end_date=eval_end_date,
        min_train_days=min_train_days,
        step_days=step_days,
        horizon_days=horizon_days,
        embargo_days=embargo_days,
    )
    first_active = p3_folds[0].test_start
    warmup_cash = WalkForwardFoldV2(
        policy_id="POLICY_2B_WARMUP_CASH_TO_P3",
        fold_index=0,
        train_start=origin,
        train_end=origin,
        label_maturity_cutoff=origin,
        test_start=origin,
        test_end=first_active - pd.Timedelta(days=1),
        max_horizon_days=horizon_days,
        purge_days=horizon_days,
        embargo_days=embargo_days,
        is_cash_only_gap=True,
        model_source_fold=None,
    )
    shifted = [
        WalkForwardFoldV2(
            policy_id="POLICY_2B_WARMUP_CASH_TO_P3",
            fold_index=i + 1,
            train_start=f.train_start,
            train_end=f.train_end,
            label_maturity_cutoff=f.label_maturity_cutoff,
            test_start=f.test_start,
            test_end=f.test_end,
            max_horizon_days=f.max_horizon_days,
            purge_days=f.purge_days,
            embargo_days=f.embargo_days,
            is_cash_only_gap=False,
            model_source_fold=f.fold_index,
        )
        for i, f in enumerate(p3_folds)
    ]
    return [warmup_cash] + shifted


def assert_contiguous_folds(folds: List[WalkForwardFoldV2]) -> None:
    """Verify folds are non-overlapping, strictly contiguous, and zero-leakage."""
    assert len(folds) > 0, "Empty fold schedule"
    for idx, f in enumerate(folds):
        if not f.is_cash_only_gap:
            assert f.train_start <= f.train_end, f"Invalid train range on fold {idx}"
            assert f.label_maturity_cutoff <= f.test_start - pd.Timedelta(days=1), (
                f"Label overlap on fold {idx}: maturity={f.label_maturity_cutoff.date()}, test_start={f.test_start.date()}"
            )
            assert f.train_end < f.test_start
        assert f.test_start <= f.test_end
        if idx > 0:
            prev = folds[idx - 1]
            expected_next = prev.test_end + pd.Timedelta(days=1)
            assert f.test_start == expected_next, (
                f"Calendar gap/overlap between fold {idx-1} end ({prev.test_end.date()}) and fold {idx} start ({f.test_start.date()})"
            )
