/**
 * Adaptive price formatting for crypto assets across all magnitudes
 * (e.g., BTC -> 2 decimals, XRP/ARB -> 4 decimals, PEPE ~$0.0000037 -> 10 decimals).
 */
export function getPriceDecimals(price) {
  if (price === null || price === undefined || !Number.isFinite(Number(price))) {
    return 4;
  }
  const abs = Math.abs(Number(price));
  if (abs === 0) return 4;
  if (abs >= 1) return 2;
  if (abs >= 0.01) return 4;
  return Math.min(12, Math.max(6, -Math.floor(Math.log10(abs)) + 4));
}

export function formatPrice(price, referencePrice = null) {
  if (price === null || price === undefined || !Number.isFinite(Number(price))) {
    return '0.0000';
  }
  const num = Number(price);
  const ref =
    referencePrice !== null &&
    referencePrice !== undefined &&
    Number.isFinite(Number(referencePrice)) &&
    Math.abs(Number(referencePrice)) > 0
      ? Number(referencePrice)
      : num;
  return num.toFixed(getPriceDecimals(ref));
}
