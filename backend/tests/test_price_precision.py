"""
Regression tests for adaptive sub-cent price precision (e.g., PEPE ~$0.000003717)
across backend engines and signal lifecycle guard.
"""

import pytest
from app.core.price_precision import (
    format_price,
    price_decimals,
    round_price,
    signal_price_key,
)
from app.services.reversal_engine import ReversalIntelligenceEngine
from app.services.recovery_engine import ProbabilisticRecoveryEngine
from app.services.signal_guard import SignalLifecycleGuard


def test_price_decimals_and_formatting():
    assert price_decimals(48212.61) == 2
    assert format_price(48212.61) == "48212.61"
    assert price_decimals(0.3794) == 4
    assert format_price(0.3794) == "0.3794"
    # PEPE range: 10 decimal places, matching exchange precision
    assert price_decimals(0.000003717) == 10
    assert format_price(0.000003717) == "0.0000037170"
    assert format_price(0.0000037386) == "0.0000037386"
    assert round_price(0.000003717 * 0.995, 0.000003717) > 0.0


def test_reversal_and_recovery_math_for_pepe_subcent():
    pepe_price = 0.000003717
    rev = ReversalIntelligenceEngine()
    features = {
        "causal_pivot_low": pepe_price * 0.985,
        "atr_14": pepe_price * 0.02,
        "bars_since_pivot_low": 3,
        "exhaustion_score": 60,
        "stabilization_score": 68,
        "ema_20": pepe_price * 0.995,
    }
    state_info = {"stage": 4, "state": "REVERSAL_CONFIRMED"}
    bz = rev._calculate_bottom_zone(pepe_price, features, state_info)
    assert bz["potential_bottom_low"] > 0.0
    assert bz["invalidation_price"] > 0.0
    assert bz["dist_to_invalidation_pct"] < 10.0
    assert "$0.0000 - " not in bz["bottom_zone_summary"]
    assert "0.000003" in bz["bottom_zone_summary"]

    setup = rev._generate_execution_setup(pepe_price, features, state_info, bz)
    assert setup["tp1_price"] > pepe_price
    assert setup["tp2_price"] > setup["tp1_price"]
    assert setup["stop_loss_price"] < pepe_price
    assert setup["entry_zone_min"] > 0.0

    # Signal ID key must stay non-zero for PEPE
    guard = SignalLifecycleGuard()
    sig_id = guard.construct_signal_id("PEPEUSDT", 1796799600000, bz["potential_bottom_low"])
    assert not sig_id.endswith("-0")
    assert signal_price_key(bz["potential_bottom_low"]) > 0

    # Recovery engine 6-strategy benchmark must not clamp risk_dist to 0.0001
    rec = ProbabilisticRecoveryEngine()
    rec_feats = {
        "atr_14": pepe_price * 0.025,
        "stabilization_score": 65,
        "exhaustion_score": 60,
    }
    bench = rec._benchmark_entry_strategies(
        current_price=pepe_price,
        floor_price=bz["potential_bottom_low"],
        invalidation_price=bz["invalidation_price"],
        features=rec_feats,
        analytical_state="REVERSAL_CONFIRMED",
    )
    strat_d = bench["strategy_d"]
    assert strat_d["stop_distance_pct"] < 15.0
    assert strat_d["tp1_target"] > strat_d["entry_price"]
