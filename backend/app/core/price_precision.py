"""
Adaptive Price Precision Helpers
================================
Prevents sub-cent cryptocurrencies (e.g., PEPE ~$0.000003717, SHIB, BONK)
from collapsing to 0.0000 under fixed 4-decimal rounding.
"""

from __future__ import annotations

import math
from typing import Optional


def price_decimals(price: Optional[float]) -> int:
    """
    Returns display/rounding decimal places scaled cleanly by price magnitude:
      - |p| >= 1.0      -> 2 decimals  (e.g., 48212.61)
      - 0.01 <= |p| < 1 -> 4 decimals  (e.g., 0.3794)
      - |p| < 0.01      -> -floor(log10(|p|)) + 4, clamped to [6, 12]
                           (e.g., PEPE 0.000003717 -> 10 decimal places)
    """
    if price is None:
        return 4
    try:
        abs_p = abs(float(price))
    except (TypeError, ValueError):
        return 4
    if abs_p == 0.0 or not math.isfinite(abs_p):
        return 4
    if abs_p >= 1.0:
        return 2
    if abs_p >= 0.01:
        return 4
    return min(12, max(6, -math.floor(math.log10(abs_p)) + 4))


def round_price(
    value: Optional[float],
    reference: Optional[float] = None,
    extra_decimals: int = 2,
) -> float:
    """
    Rounds a price or price-scaled indicator (ATR, EMA, SL, TP) while retaining
    enough precision (`price_decimals(ref) + extra_decimals`, capped at 12) so
    downstream distance/R:R/guard math never collapses to zero on micro-cap pairs.
    """
    if value is None:
        return 0.0
    val = float(value)
    if not math.isfinite(val):
        return val
    ref = reference if (reference is not None and abs(float(reference)) > 0.0) else val
    decimals = min(12, price_decimals(ref) + extra_decimals)
    return round(val, decimals)


def format_price(value: Optional[float], reference: Optional[float] = None) -> str:
    """Formats a price string using adaptive decimal precision (10 decimals for PEPE)."""
    if value is None:
        return "0.0000"
    val = float(value)
    if not math.isfinite(val):
        return "0.0000"
    ref = reference if (reference is not None and abs(float(reference)) > 0.0) else val
    decimals = price_decimals(ref)
    return f"{val:.{decimals}f}"


def signal_price_key(floor_price: float) -> int:
    """Returns a scaled integer key preserving sub-cent signal uniqueness."""
    decimals = max(4, price_decimals(floor_price))
    return int(round(float(floor_price) * (10 ** decimals)))
