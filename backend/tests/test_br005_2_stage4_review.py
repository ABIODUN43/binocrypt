"""
Automated Tests for BR-005.2 Stage 4 Independent Scientific Review
===================================================================
Verifies the independent audit library's statistical, residualization,
and 14-tranche portfolio simulation implementations, and confirms all
frozen Stage 1-4 files remain unmodified.
"""

from datetime import date, timedelta
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ttest_1samp

from app.research.br005_2.independent_stage4_audit import (
    _sha256_file,
    indep_bh_fdr,
    indep_dsr,
    indep_hac,
    indep_holm,
    indep_nonov_stride,
    indep_residualize_daily,
    indep_simulate_14tranche,
)


def test_independent_hac_stride_holm_bh_dsr():
    rng = np.random.default_rng(42)
    x = rng.normal(0.02, 0.15, size=140)
    h0 = indep_hac(x, lag=0)
    assert h0["se_hac"] == pytest.approx(np.std(x, ddof=0) / np.sqrt(len(x)), abs=1e-10)

    no = indep_nonov_stride(x, horizon=14)
    assert no["n_phases"] == 14
    t_exp, p_exp = ttest_1samp(x[0::14], 0.0)
    assert no["min_t"] <= float(t_exp) <= no["max_t"]

    p_raw = [0.001, 0.02, 0.04, 0.50]
    q_bh = indep_bh_fdr(p_raw)
    q_hm = indep_holm(p_raw)
    assert all(qh >= qb - 1e-12 for qh, qb in zip(q_hm, q_bh))

    d1 = indep_dsr(x, 1)
    d50 = indep_dsr(x, 50)
    assert d1["dsr"] >= d50["dsr"]


def test_independent_residualization_and_14tranche_cash_conservation():
    rng = np.random.default_rng(10)
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    rows = []
    for d in dates:
        for i in range(25):
            c1 = rng.normal()
            y = 1.5 * c1 + rng.normal(0.0, 0.3)
            rows.append({"date": d, "symbol": f"A{i}", "y": float(y), "c1": float(c1)})
    df = pd.DataFrame(rows)
    res, r2 = indep_residualize_daily(df, "y", ["c1"])
    assert r2 > 0.80
    assert abs(float(np.nanmean(res))) < 1e-12

    # 14-tranche simulator with zero fee and zero return yields exact equity=1.0 & ramp 1/14..14/14
    all_d = [date(2024, 1, 1) + timedelta(days=i) for i in range(25)]
    sig_d = all_d[:20]
    syms = [f"S{i}USDT" for i in range(10)]
    bars = {s: {d: (100.0, 100.0, 50) for d in all_d} for s in syms}
    pit_df = pd.DataFrame([
        {
            "symbol": s, "listed_date": "2024-01-01", "delisted_date": None,
            "last_executable_close": np.nan, "terminal_price_verified": False, "has_local_raw": True,
        }
        for s in syms
    ])
    scores = {d: {s: float(i) for i, s in enumerate(syms)} for d in sig_d}
    sim = indep_simulate_14tranche(bars, pit_df, sig_d, scores, {d: 1.0 for d in sig_d}, mode="Q5", base_fee=0.0)
    assert sim["cum_return_net"] == pytest.approx(0.0, abs=1e-12)
    assert sim["daily_curve"][0]["exposure"] == pytest.approx(1.0 / 14.0, abs=1e-10)
    assert sim["daily_curve"][13]["exposure"] == pytest.approx(1.0, abs=1e-10)


def test_frozen_stages_1_to_4_manifest_remains_unchanged():
    backend_dir = Path(__file__).resolve().parents[1]
    manifest = json.loads((backend_dir / "data/research/BR-005.2/stage4_outputs/STAGE4_SHA256_MANIFEST.json").read_text())
    for rel_path, expected_sha in manifest.items():
        assert _sha256_file(backend_dir / rel_path) == expected_sha
