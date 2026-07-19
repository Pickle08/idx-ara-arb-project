"""
Simulasi dampak distorsi volatilitas ARA/ARB terhadap VaR-based margin
requirement.

Konsep: kalau sekuritas set margin call threshold pakai X% VaR (misal 99%),
asumsinya cuma (1-X)% dari hari trading yang boleh breach ke arah RUGI
(satu sisi -- margin call dipicu penurunan harga, bukan kenaikan). Tapi
kalau threshold itu dihitung pakai naive volatility (underestimated),
breach rate SEBENARNYA (dihitung pakai corrected volatility) akan lebih
tinggi dari yang dijanjikan model.

KETERBATASAN:
- VaR di sini VaR parametric (asumsi Normal), konsisten dengan model
  censored MLE sebelumnya.
- Mean (mu) diasumsikan 0 untuk horizon 1 hari -- asumsi standar VaR.
- One-sided (downside only) -- sesuai konteks margin call yang dipicu
  oleh penurunan harga.
"""

import pandas as pd
import numpy as np
from scipy.stats import norm

VAR_CONFIDENCE_LEVELS = [0.95, 0.99]
MIN_CENSORED_DAYS = 5


def compute_var_threshold(daily_vol: float, confidence: float) -> float:
    """Batas VaR satu sisi (downside), asumsi mean=0."""
    z = norm.ppf(confidence)
    return z * daily_vol


def compute_actual_breach_probability(var_threshold: float, true_daily_vol: float) -> float:
    """
    Probabilitas breach AKTUAL satu sisi (downside), kalau volatilitas
    sebenarnya adalah true_daily_vol, bukan yang dipakai buat menghitung
    threshold.
    """
    z = var_threshold / true_daily_vol
    return 1 - norm.cdf(z)


def analyze_var_impact(vol_df: pd.DataFrame) -> pd.DataFrame:
    df = vol_df[vol_df["n_censored_days"] >= MIN_CENSORED_DAYS].copy()

    results = []
    for _, row in df.iterrows():
        for confidence in VAR_CONFIDENCE_LEVELS:
            nominal_breach_rate = 1 - confidence

            var_threshold = compute_var_threshold(row["naive_daily_vol"], confidence)
            actual_breach_rate = compute_actual_breach_probability(
                var_threshold, row["corrected_daily_vol"]
            )

            results.append({
                "ticker": row["ticker"],
                "pct_censored": row["pct_censored"],
                "confidence_level": confidence,
                "nominal_breach_rate": nominal_breach_rate,
                "actual_breach_rate": actual_breach_rate,
                "breach_rate_multiplier": actual_breach_rate / nominal_breach_rate,
            })

    return pd.DataFrame(results)


def summarize_by_censoring_bucket(impact_df: pd.DataFrame, confidence: float) -> pd.DataFrame:
    subset = impact_df[impact_df["confidence_level"] == confidence].copy()

    bins = [0, 0.01, 0.03, 0.05, 0.10, 1.0]
    labels = ["0-1%", "1-3%", "3-5%", "5-10%", ">10%"]
    subset["bucket"] = pd.cut(subset["pct_censored"], bins=bins, labels=labels, include_lowest=True)

    summary = subset.groupby("bucket", observed=True).agg(
        n_tickers=("ticker", "count"),
        avg_actual_breach_rate=("actual_breach_rate", "mean"),
        avg_breach_multiplier=("breach_rate_multiplier", "mean"),
        median_breach_multiplier=("breach_rate_multiplier", "median"),
    )
    return summary


if __name__ == "__main__":
    vol_df = pd.read_csv("data/processed/censored_volatility_estimates.csv")

    impact_df = analyze_var_impact(vol_df)
    impact_df.to_csv("data/processed/var_margin_impact.csv", index=False)

    print("Selesai. Disimpan ke: data/processed/var_margin_impact.csv\n")

    for confidence in VAR_CONFIDENCE_LEVELS:
        nominal_pct = (1 - confidence) * 100
        print(f"=== Dampak pada {int(confidence*100)}% VaR (nominal breach rate: {nominal_pct:.0f}%, one-sided) ===")
        summary = summarize_by_censoring_bucket(impact_df, confidence)
        print(summary.round(4))
        print()