"""
Automated Verification Suite for BR-005.2 Stage 4
=================================================
Verifies:
  1. Strict causality & exact additive identity (`p_rank == p_static_causal + p_dynamic_causal`)
     in signal decomposition (`compute_static_dynamic_decomposition`), plus zero future leak.
  2. Strict cross-sectional orthogonality (`corr(orth, control) == 0`) in
     `compute_characteristic_residualization`.
  3. Exact Fama-MacBeth slope recovery on synthetic factor linear data.
  4. Exact OLS alpha/beta recovery on synthetic CAPM/2-factor returns.
  5. Frozen Stage 1, Stage 2, and Stage 3 SHA-256 preservation.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.research.br005_2.data_repair import sha256_file
from app.research.br005_2.signal_decomp_v2 import (
    compute_characteristic_residualization,
    compute_factor_regression_attribution,
    compute_static_dynamic_decomposition,
    run_fama_macbeth_regressions,
)


def test_static_dynamic_decomposition_is_causal_and_additive():
    dates = pd.date_range("2024-01-01", periods=30, freq="D")
    syms = ["A", "B", "C", "D", "E", "F"]
    rows = []
    rng = np.random.default_rng(123)
    for d_i, d in enumerate(dates):
        for s_i, s in enumerate(syms):
            rows.append({
                "date": d,
                "symbol": s,
                "score_Model3_LambdaRank": float(s_i + rng.normal(0.0, 0.2) + (100.0 if d_i >= 20 and s == "A" else 0.0)),
            })
    df = pd.DataFrame(rows)
    dec, _ = compute_static_dynamic_decomposition(df, "score_Model3_LambdaRank")

    # Additive identity across every row
    assert np.allclose(dec["p_rank"], dec["p_static_causal"] + dec["p_dynamic_causal"], atol=1e-12)
    assert np.allclose(dec["p_rank"], dec["p_static_full"] + dec["p_dynamic_full"], atol=1e-12)

    # Strict causality: corrupting scores at d >= 20 must leave `p_static_causal` identical for all d <= 20
    df_alt = df.copy()
    df_alt.loc[df_alt["date"] >= dates[20], "score_Model3_LambdaRank"] = -999.0
    dec_alt, _ = compute_static_dynamic_decomposition(df_alt, "score_Model3_LambdaRank")
    m_early = dec["date"] <= dates[20]
    assert np.allclose(dec.loc[m_early, "p_static_causal"], dec_alt.loc[m_early, "p_static_causal"], atol=1e-12)


def test_characteristic_residualization_exact_orthogonality():
    rng = np.random.default_rng(7)
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    rows = []
    for d in dates:
        for i in range(30):
            beta = float(rng.uniform(0.5, 2.0))
            lqv = float(rng.normal(15.0, 2.0))
            sc = 0.8 * beta - 0.4 * lqv + float(rng.normal(0.0, 0.5))
            rows.append({"date": d, "symbol": f"S{i}", "score": sc, "beta": beta, "lqv": lqv})
    df = pd.DataFrame(rows)
    out, meta = compute_characteristic_residualization(df, "score", ["beta", "lqv"], prefix="test")

    assert meta["mean_daily_cs_r2"] > 0.70
    # Orthogonal residual must have zero mean and zero correlation with winsorized controls (near-zero vs raw)
    for _, grp in out.groupby("date"):
        assert abs(float(grp["test_orth"].mean())) < 1e-12
        for col in ("beta", "lqv"):
            arr = grp[col].to_numpy(dtype=float)
            lo, hi = np.percentile(arr, [1.0, 99.0])
            w_arr = np.clip(arr, lo, hi)
            assert abs(float(np.corrcoef(grp["test_orth"], w_arr)[0, 1])) < 1e-10
            assert abs(float(np.corrcoef(grp["test_orth"], arr)[0, 1])) < 0.01


def test_fama_macbeth_and_factor_attribution_recovery():
    rng = np.random.default_rng(9)
    dates = pd.date_range("2024-01-01", periods=60, freq="D")
    rows = []
    for d in dates:
        x1 = rng.normal(size=40)
        x2 = rng.normal(size=40)
        y = 0.01 + 0.03 * ((x1 - np.mean(x1)) / np.std(x1)) - 0.01 * ((x2 - np.mean(x2)) / np.std(x2)) + rng.normal(0.0, 0.002, size=40)
        for i in range(40):
            rows.append({"date": d, "symbol": f"A{i}", "y": float(y[i]), "x1": float(x1[i]), "x2": float(x2[i])})
    fm = run_fama_macbeth_regressions(pd.DataFrame(rows), "y", ["x1", "x2"], horizon_days=14)
    assert fm["coefficients"]["x1"]["mean_slope"] == pytest.approx(0.03, abs=0.002)
    assert fm["coefficients"]["x2"]["mean_slope"] == pytest.approx(-0.01, abs=0.002)

    # Time-series 2-factor recovery
    btc = rng.normal(0.001, 0.02, size=200)
    ew = btc + rng.normal(-0.001, 0.015, size=200)
    strat = 0.0005 + 0.8 * btc + 0.4 * (ew - btc) + rng.normal(0.0, 1e-5, size=200)
    attr = compute_factor_regression_attribution(strat, btc, ew, "Test")
    assert attr["model_2f_btc_and_altspread"]["betas"]["beta_btc"] == pytest.approx(0.8, abs=0.01)
    assert attr["model_2f_btc_and_altspread"]["betas"]["beta_alt_minus_btc"] == pytest.approx(0.4, abs=0.01)
    assert attr["model_2f_btc_and_altspread"]["ann_alpha_pct"] == pytest.approx(0.0005 * 365.0 * 100.0, abs=0.2)


def test_frozen_stages_1_to_3_untouched():
    backend_dir = Path(__file__).resolve().parents[1]
    assert sha256_file(backend_dir / "br005_2_stage1_report.json") == "e0ef083eb538a8570c05d891def1177ae3673ec42af236d0dc429495bac7b5c2"
    assert sha256_file(backend_dir / "br005_2_stage2_results_raw.json") == "1bc67cfcb00217afd1a9d4adf8d55d667eb941c44cd7d0c3255d0c5d35298b8c"
    assert sha256_file(backend_dir / "br005_2_stage3_results_raw.json") == "cb9f6a1f389d5274d43df752d084b4582b511caceaa278ea10129328e92bf007"
    assert sha256_file(backend_dir / "BR-005.2-STAGE3-RESULTS.md") == "5703e34993d1961a62a51b226d1dc86c59b5c79c7c82f69f7958698c2086147f"
