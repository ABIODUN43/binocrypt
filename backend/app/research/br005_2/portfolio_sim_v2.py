"""
BR-005.2 Stage 2: 14-Cohort Daily Staggered Unified Spot Portfolio Simulator
==========================================================================
Simulates a continuously operating long-only spot portfolio with:
  - Causal timing: signal at Close[d] executes at Open[d + 1].
  - 14 capital cohorts (1/14 each), holding each selected basket for 14 daily
    intervals with intra-cohort drift and daily cohort rotation (`day_idx % 14`).
  - Aggregation of overlapping cohorts into a single unified spot + CASH book,
    netting internal cross-cohort trades before applying transaction fees.
  - Consistent 20 bps (0.0020) one-way fee on net external spot notional traded
    (`sum_{i in SPOT} |N_post[i] - N_pre[i]|`), preventing double-counting of
    cash transitions.
  - Explicit handling of PIT universe eligibility, verified exchange delisting
    liquidations (`last_executable_close`), and unresolved terminal holdings.
  - Daily mark-to-market equity curves and calendar-time performance metrics
    across actual elapsed days (`gross`, `fee_drag`, and `net`).
"""

from __future__ import annotations

import math
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.research.universe.providers import PITUniverseProvider

FEE_ONEWAY_DEFAULT = 0.0020  # 20 bps one-way on external spot notional traded


class PriceBook:
    """Fast O(1) lookup of executable daily OHLC and delisting flags."""

    def __init__(
        self,
        exec_bars_by_sym: Dict[str, pd.DataFrame],
        pit_provider: PITUniverseProvider,
    ) -> None:
        self.bars: Dict[str, Dict[date, Tuple[float, float, int]]] = {}
        self.pit = pit_provider
        self.delist_dates: Dict[str, Optional[date]] = {}
        self.delist_close: Dict[str, float] = {}
        self.terminal_verified: Dict[str, bool] = {}

        for sym, df in exec_bars_by_sym.items():
            dts = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.tz_localize(None).dt.date.values
            opens = df["open"].astype(float).values
            closes = df["close"].astype(float).values
            trades = df["trade_count"].astype(int).values
            self.bars[sym] = {
                dt: (float(o), float(c), int(tr))
                for dt, o, c, tr in zip(dts, opens, closes, trades)
            }
            rec = pit_provider.terminal_info(sym) or {}
            d_ts = rec.get("delisted_date")
            self.delist_dates[sym] = pd.Timestamp(d_ts).date() if pd.notna(d_ts) else None
            lc = rec.get("last_executable_close")
            self.delist_close[sym] = float(lc) if (lc is not None and pd.notna(lc)) else float("nan")
            self.terminal_verified[sym] = bool(rec.get("terminal_price_verified", False))

    def has_open(self, sym: str, dt: date) -> bool:
        b = self.bars.get(sym, {}).get(dt)
        return b is not None and b[0] > 0.0 and b[2] > 0

    def get_open(self, sym: str, dt: date) -> Optional[float]:
        b = self.bars.get(sym, {}).get(dt)
        if b is None or b[0] <= 0.0 or b[2] <= 0:
            return None
        return b[0]

    def get_close(self, sym: str, dt: date) -> Optional[float]:
        b = self.bars.get(sym, {}).get(dt)
        if b is None or b[1] <= 0.0 or b[2] <= 0:
            return None
        return b[1]


def compute_daily_metrics(
    daily_records: List[Dict[str, Any]],
    strategy_name: str,
    regime_flags: Optional[Dict[str, bool]] = None,
) -> Dict[str, Any]:
    """
    Compute full economic performance strictly from the daily MTM equity curve
    using actual elapsed calendar days (`len(daily_records)` daily intervals).
    """
    if not daily_records:
        return {}

    net_rets = np.array([r["net_return"] for r in daily_records], dtype=float)
    gross_rets = np.array([r["gross_return"] for r in daily_records], dtype=float)
    fee_drags = np.array([r["fee_drag"] for r in daily_records], dtype=float)
    traded_pcts = np.array([r["traded_notional_pct"] for r in daily_records], dtype=float)
    unnetted_pcts = np.array([r.get("unnetted_cohort_traded_pct", r["traded_notional_pct"]) for r in daily_records], dtype=float)
    exposures = np.array([r["market_exposure"] for r in daily_records], dtype=float)
    cash_exposures = np.array([r["cash_exposure"] for r in daily_records], dtype=float)

    net_equity = np.concatenate([[1.0], np.cumprod(1.0 + net_rets)])
    gross_equity = np.concatenate([[1.0], np.cumprod(1.0 + gross_rets)])

    n_days = len(net_rets)
    running_max = np.maximum.accumulate(net_equity)
    drawdowns = (running_max - net_equity) / running_max
    max_dd = float(np.max(drawdowns))

    gross_running_max = np.maximum.accumulate(gross_equity)
    gross_max_dd = float(np.max((gross_running_max - gross_equity) / gross_running_max))

    cum_net = float(net_equity[-1] - 1.0)
    cum_gross = float(gross_equity[-1] - 1.0)
    total_fee_drag = float(1.0 - np.prod(1.0 - fee_drags))

    cagr_net = float((net_equity[-1] ** (365.0 / n_days)) - 1.0) if net_equity[-1] > 0 else -1.0
    cagr_gross = float((gross_equity[-1] ** (365.0 / n_days)) - 1.0) if gross_equity[-1] > 0 else -1.0

    mean_d = float(np.mean(net_rets))
    std_d = float(np.std(net_rets))
    ann_vol = float(std_d * math.sqrt(365.0))
    sharpe = float((mean_d / std_d) * math.sqrt(365.0)) if std_d > 1e-12 else 0.0

    downside = np.minimum(net_rets, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside ** 2)))
    sortino = float((mean_d / downside_dev) * math.sqrt(365.0)) if downside_dev > 1e-12 else 0.0
    calmar = float(cagr_net / max_dd) if max_dd > 1e-12 else 0.0

    avg_daily_traded = float(np.mean(traded_pcts))
    ann_traded_notional = avg_daily_traded * 365.0
    avg_daily_unnetted = float(np.mean(unnetted_pcts))
    netting_savings_pct = (
        float(1.0 - (avg_daily_traded / avg_daily_unnetted))
        if avg_daily_unnetted > 1e-12
        else 0.0
    )

    out: Dict[str, Any] = {
        "strategy": strategy_name,
        "start_exec_date": daily_records[0]["exec_date"],
        "end_exec_date": daily_records[-1]["exec_date"],
        "elapsed_calendar_days": n_days,
        "cum_return_gross": cum_gross,
        "cum_return_net": cum_net,
        "total_fee_drag_pct": total_fee_drag * 100.0,
        "total_fees_paid_nav_units": float(np.sum([r["fee_paid"] for r in daily_records])),
        "cagr_gross": cagr_gross,
        "cagr_net": cagr_net,
        "ann_vol_net": ann_vol,
        "sharpe_net": sharpe,
        "sortino_net": sortino,
        "max_drawdown_gross": gross_max_dd,
        "max_drawdown_net": max_dd,
        "calmar_net": calmar,
        "avg_daily_traded_notional_pct": avg_daily_traded,
        "annualized_traded_notional": ann_traded_notional,
        "avg_daily_oneway_turnover_pct": 0.5 * avg_daily_traded,
        "annualized_oneway_turnover": 0.5 * ann_traded_notional,
        "avg_daily_unnetted_cohort_traded_pct": avg_daily_unnetted,
        "cohort_netting_fee_savings_pct": netting_savings_pct * 100.0,
        "avg_market_exposure": float(np.mean(exposures)),
        "avg_cash_exposure": float(np.mean(cash_exposures)),
        "delisting_liquidations_count": int(sum(r["delisting_liquidations"] for r in daily_records)),
        "unresolved_terminal_events": int(sum(r["unresolved_events"] for r in daily_records)),
    }

    if regime_flags is not None:
        norm_flags = {str(k): v for k, v in regime_flags.items()}
        reg_stats = {}
        for label, target_flag in [("bull_btc_ge_ema50", True), ("bear_btc_lt_ema50", False)]:
            sub = [r for r in daily_records if norm_flags.get(str(r["signal_date"])) is target_flag]
            if sub:
                sr = np.array([x["net_return"] for x in sub], dtype=float)
                s_std = float(np.std(sr))
                s_mean = float(np.mean(sr))
                reg_stats[label] = {
                    "days": len(sub),
                    "cum_return_net": float(np.prod(1.0 + sr) - 1.0),
                    "ann_vol_net": float(s_std * math.sqrt(365.0)),
                    "sharpe_net": float((s_mean / s_std) * math.sqrt(365.0)) if s_std > 1e-12 else 0.0,
                    "avg_exposure": float(np.mean([x["market_exposure"] for x in sub])),
                }
        out["regime_breakdown"] = reg_stats

    return out


def _select_weights_for_signal(
    scores_for_day: Dict[str, float],
    selection_mode: str,
    eligible_syms: List[str],
) -> Dict[str, float]:
    """Select equal-weight intra-cohort weights for Q5, D10, EW, or BTC."""
    if selection_mode == "BTC":
        return {"BTCUSDT": 1.0} if "BTCUSDT" in eligible_syms else {}
    if selection_mode == "EW":
        if not eligible_syms:
            return {}
        w = 1.0 / len(eligible_syms)
        return {s: w for s in eligible_syms}

    pairs = [(s, scores_for_day[s]) for s in eligible_syms if s in scores_for_day]
    if len(pairs) < 5:
        return {}
    pairs.sort(key=lambda x: x[1])
    frac = 0.10 if selection_mode == "D10" else 0.20
    k = max(1, int(math.ceil(len(pairs) * frac)))
    chosen = [s for s, _ in pairs[-k:]]
    w = 1.0 / len(chosen)
    return {s: w for s in chosen}


def _solve_post_fee_equity(
    v_pre: float,
    pre_values: Dict[str, float],
    target_weights: Dict[str, float],
    fee_oneway: float,
) -> Tuple[float, float, float]:
    """
    Fixed-point solver ensuring:
      - V_post = V_pre - fee
      - fee = fee_oneway * sum_{i in SPOT} |target_weights[i] * V_post - pre_values[i]|
    Converges in <= 5 iterations to < 1e-14 error.
    """
    if fee_oneway <= 0.0:
        traded = sum(
            abs(target_weights.get(s, 0.0) * v_pre - pre_values.get(s, 0.0))
            for s in (set(target_weights) | set(pre_values))
        )
        return v_pre, 0.0, traded

    all_syms = set(target_weights) | set(pre_values)
    v_post = v_pre
    fee = 0.0
    traded = 0.0
    for _ in range(6):
        traded = sum(
            abs(target_weights.get(s, 0.0) * v_post - pre_values.get(s, 0.0))
            for s in all_syms
        )
        fee = fee_oneway * traded
        v_post = max(0.0, v_pre - fee)
    return v_post, fee, traded


def simulate_staggered_portfolio(
    price_book: PriceBook,
    signal_dates: List[date],
    daily_scores: Dict[date, Optional[Dict[str, float]]],
    macro_weights: Dict[date, float],
    selection_mode: str = "Q5",     # Q5, D10, EW, BTC
    n_cohorts: int = 14,            # 14 for staggered cohorts; 1 for daily EW/BTC
    fee_oneway: float = FEE_ONEWAY_DEFAULT,
    strategy_name: str = "BR005_2_14Tranche_Q5",
    regime_flags: Optional[Dict[str, bool]] = None,
) -> Dict[str, Any]:
    """
    Unified multi-cohort daily MTM portfolio simulator.
    Executes signal date `d` at `Open[d + 1]` and marks daily to `Open[d + 2]`.
    """
    pit = price_book.pit

    # Logical cohort allocation weights (each cohort in 0..n_cohorts-1 sums to <= 1.0)
    cohort_weights: List[Dict[str, float]] = [{} for _ in range(n_cohorts)]

    # Actual aggregate unified holdings across the whole portfolio
    shares_held: Dict[str, float] = {}
    cash_held: float = 1.0
    gross_shares_held: Dict[str, float] = {}
    gross_cash_held: float = 1.0

    # Track prior-day execution price for intra-cohort weight drift
    prev_exec_date: Optional[date] = None
    prev_w_macro_eff: float = 0.0
    daily_records: List[Dict[str, Any]] = []

    for day_idx, sig_dt in enumerate(signal_dates):
        exec_dt = sig_dt + pd.Timedelta(days=1)
        next_exec_dt = exec_dt + pd.Timedelta(days=1)
        exec_date_py = exec_dt.date() if isinstance(exec_dt, pd.Timestamp) else exec_dt
        next_date_py = next_exec_dt.date() if isinstance(next_exec_dt, pd.Timestamp) else next_exec_dt

        # 1. Drift surviving non-rotating cohorts from prev_exec_date -> exec_date_py
        if prev_exec_date is not None:
            for c_idx in range(n_cohorts):
                cw = cohort_weights[c_idx]
                if not cw:
                    continue
                drifted: Dict[str, float] = {}
                tot_w = 0.0
                for sym, w_val in cw.items():
                    if sym == "__CASH__":
                        drifted[sym] = w_val
                        tot_w += w_val
                        continue
                    p0 = price_book.get_open(sym, prev_exec_date)
                    p1 = price_book.get_open(sym, exec_date_py)
                    if p0 is not None and p1 is not None:
                        nv = w_val * (p1 / p0)
                        drifted[sym] = nv
                        tot_w += nv
                if tot_w > 0.0:
                    cohort_weights[c_idx] = {s: v / tot_w for s, v in drifted.items()}
                else:
                    cohort_weights[c_idx] = {}

        # 2. Compute pre-rebalance mark-to-market spot values at Open[exec_date_py]
        pre_spot_vals: Dict[str, float] = {}
        for sym, sh in shares_held.items():
            op = price_book.get_open(sym, exec_date_py)
            if op is not None:
                pre_spot_vals[sym] = sh * op
        v_pre = cash_held + sum(pre_spot_vals.values())

        gross_pre_vals: Dict[str, float] = {}
        for sym, sh in gross_shares_held.items():
            op = price_book.get_open(sym, exec_date_py)
            if op is not None:
                gross_pre_vals[sym] = sh * op
        gross_v_pre = gross_cash_held + sum(gross_pre_vals.values())

        # 3. Rotate the scheduled cohort `c_rot = day_idx % n_cohorts`
        c_rot = day_idx % n_cohorts
        scores_today = daily_scores.get(sig_dt)
        eligible_set = pit.eligible_symbols(sig_dt)
        executable_syms = sorted(
            s for s in eligible_set
            if price_book.has_open(s, exec_date_py)
        )

        # If strategy has no valid predictions today -> Policy 2 cash mode (w_eff = 0.0)
        if selection_mode in ("EW", "BTC"):
            new_cohort_w = _select_weights_for_signal({}, selection_mode, executable_syms)
            w_macro_eff = float(macro_weights.get(sig_dt, 1.0))
        elif scores_today is None:
            new_cohort_w = {}
            w_macro_eff = 0.0
        else:
            new_cohort_w = _select_weights_for_signal(scores_today, selection_mode, executable_syms)
            w_macro_eff = float(macro_weights.get(sig_dt, 1.0))
            if not new_cohort_w:
                w_macro_eff = 0.0

        # Snapshot pre-rebalance cohort weights and update rotating cohort
        prev_cohorts_snapshot = [dict(cw) for cw in cohort_weights]
        cohort_weights[c_rot] = new_cohort_w

        # Exact unnetted cohort-by-cohort target-weight trade sum vs unified net trade
        inv_m = 1.0 / n_cohorts
        unnetted_rot_trade = 0.0
        for idx_c in range(n_cohorts):
            cw_old = prev_cohorts_snapshot[idx_c]
            cw_new = cohort_weights[idx_c]
            syms_c = (set(cw_old) | set(cw_new)) - {"__CASH__"}
            for sym in syms_c:
                w_old_c = prev_w_macro_eff * inv_m * cw_old.get(sym, 0.0)
                w_new_c = w_macro_eff * inv_m * cw_new.get(sym, 0.0)
                unnetted_rot_trade += abs(w_new_c - w_old_c)
        prev_w_macro_eff = w_macro_eff

        # 4. Aggregate all n_cohorts into one unified daily target weight vector
        agg_sleeve_w: Dict[str, float] = {}
        for cw in cohort_weights:
            for sym, w_val in cw.items():
                if sym == "__CASH__":
                    continue
                agg_sleeve_w[sym] = agg_sleeve_w.get(sym, 0.0) + (w_val * inv_m)

        target_spot_w: Dict[str, float] = {}
        if w_macro_eff > 0.0:
            for sym, sw in agg_sleeve_w.items():
                tw = w_macro_eff * sw
                if tw > 0.0:
                    target_spot_w[sym] = tw

        total_spot_target_w = sum(target_spot_w.values())
        assert total_spot_target_w <= 1.0 + 1e-9, f"Aggregate spot weights exceeded 1.0: {total_spot_target_w}"
        target_cash_w = max(0.0, 1.0 - total_spot_target_w)

        # 5. Unified rebalancing with exact single 20 bps fee on net external spot trades
        v_post, rebalance_fee, traded_notional = _solve_post_fee_equity(
            v_pre, pre_spot_vals, target_spot_w, fee_oneway
        )
        gross_v_post, _, _ = _solve_post_fee_equity(
            gross_v_pre, gross_pre_vals, target_spot_w, 0.0
        )

        # Allocate exact post-fee spot shares & cash
        new_shares_held: Dict[str, float] = {}
        for sym, tw in target_spot_w.items():
            op = price_book.get_open(sym, exec_date_py)
            if op is not None and op > 0.0:
                new_shares_held[sym] = (tw * v_post) / op
        new_cash_held = max(0.0, v_post - sum(
            sh * price_book.get_open(s, exec_date_py) for s, sh in new_shares_held.items()
        ))

        new_gross_shares: Dict[str, float] = {}
        for sym, tw in target_spot_w.items():
            op = price_book.get_open(sym, exec_date_py)
            if op is not None and op > 0.0:
                new_gross_shares[sym] = (tw * gross_v_post) / op
        new_gross_cash = max(0.0, gross_v_post - sum(
            sh * price_book.get_open(s, exec_date_py) for s, sh in new_gross_shares.items()
        ))

        # 6. Mark portfolio through [exec_date_py -> next_date_py], handling delistings
        end_spot_val = 0.0
        end_cash_val = new_cash_held
        gross_end_spot = 0.0
        gross_end_cash = new_gross_cash

        delist_liq_count = 0
        delist_fees = 0.0
        unresolved_cnt = 0
        surviving_shares: Dict[str, float] = {}
        surviving_gross_shares: Dict[str, float] = {}

        for sym, sh in new_shares_held.items():
            next_op = price_book.get_open(sym, next_date_py)
            g_sh = new_gross_shares.get(sym, 0.0)
            if next_op is not None:
                end_spot_val += sh * next_op
                gross_end_spot += g_sh * next_op
                surviving_shares[sym] = sh
                surviving_gross_shares[sym] = g_sh
            else:
                d_dt = price_book.delist_dates.get(sym)
                if d_dt == exec_date_py and price_book.terminal_verified.get(sym, False):
                    term_px = price_book.delist_close[sym]
                    gross_proceeds = sh * term_px
                    liq_fee = fee_oneway * gross_proceeds
                    end_cash_val += (gross_proceeds - liq_fee)
                    gross_end_cash += g_sh * term_px
                    delist_liq_count += 1
                    delist_fees += liq_fee
                    # Move delisted coin weight to __CASH__ inside each holding cohort
                    for cw in cohort_weights:
                        if sym in cw:
                            w_del = cw.pop(sym)
                            cw["__CASH__"] = cw.get("__CASH__", 0.0) + w_del
                else:
                    # Unresolved outcome: keep mark at Open[exec_date_py] & flag explicitly
                    cur_op = price_book.get_open(sym, exec_date_py) or 0.0
                    end_spot_val += sh * cur_op
                    gross_end_spot += g_sh * cur_op
                    surviving_shares[sym] = sh
                    surviving_gross_shares[sym] = g_sh
                    unresolved_cnt += 1

        v_end = end_spot_val + end_cash_val
        gross_v_end = gross_end_spot + gross_end_cash

        total_day_fee = rebalance_fee + delist_fees
        gross_day_ret = (gross_v_end / gross_v_pre) - 1.0 if gross_v_pre > 0 else 0.0
        net_day_ret = (v_end / v_pre) - 1.0 if v_pre > 0 else 0.0
        fee_drag = total_day_fee / v_pre if v_pre > 0 else 0.0
        traded_pct = traded_notional / v_pre if v_pre > 0 else 0.0

        daily_records.append({
            "signal_date": str(sig_dt),
            "exec_date": str(exec_date_py),
            "next_exec_date": str(next_date_py),
            "v_pre": v_pre,
            "v_post_fee": v_post,
            "v_end": v_end,
            "gross_return": gross_day_ret,
            "net_return": net_day_ret,
            "fee_paid": total_day_fee,
            "fee_drag": fee_drag,
            "traded_notional_pct": traded_pct,
            "unnetted_cohort_traded_pct": unnetted_rot_trade,
            "market_exposure": total_spot_target_w,
            "cash_exposure": target_cash_w,
            "n_held_assets": len(new_shares_held),
            "delisting_liquidations": delist_liq_count,
            "unresolved_events": unresolved_cnt,
            "gross_equity": gross_v_end,
            "net_equity": v_end,
        })

        shares_held = surviving_shares
        cash_held = end_cash_val
        gross_shares_held = surviving_gross_shares
        gross_cash_held = gross_end_cash
        prev_exec_date = exec_date_py

    summary = compute_daily_metrics(daily_records, strategy_name, regime_flags=regime_flags)
    return {
        "summary": summary,
        "daily_curve": daily_records,
    }
