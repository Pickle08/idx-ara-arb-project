"""
Hitung realized volatility naive per emiten, dan seberapa besar exposure
tiap emiten terhadap hari-hari yang tersensor (ARA/ARB).

Konsep kunci: hari yang kena ARA/ARB itu DATA TERSENSOR.
- Kena ARB -> return sebenarnya <= return yang tercatat (bisa lebih ekstrem,
  tapi dibatasi exchange)
- Kena ARA -> return sebenarnya >= return yang tercatat

Realized volatility yang dihitung naive (langsung dari return tercatat)
akan menganggap batas sensor itu sebagai nilai final, padahal itu cuma
lower/upper bound. Ini yang bikin naive RV berpotensi underestimate
volatilitas sebenarnya, terutama untuk saham dengan banyak hari tersensor.
"""

import pandas as pd
import numpy as np

TRADING_DAYS_PER_YEAR = 252


def compute_naive_volatility_per_ticker(
    df: pd.DataFrame,
    min_valid_days: int = 30,
) -> pd.DataFrame:
    """
    Hitung realized volatility (annualized) per ticker menggunakan seluruh
    periode data yang tersedia, dari return yang tercatat apa adanya
    (termasuk hari yang tersensor ARA/ARB, tanpa koreksi).

    df harus punya kolom: ticker, pct_change, hit_ARA, hit_ARB, skip_reason

    Return per ticker:
    - n_valid_days: jumlah hari dengan pct_change valid (bukan suspended/skip)
    - n_censored_days: jumlah hari kena ARA atau ARB
    - pct_censored: proporsi hari tersensor dari total hari valid
    - naive_annualized_vol: realized vol tahunan dari return apa adanya
    - mean_abs_return_censored: rata-rata |return| pada hari tersensor
    - mean_abs_return_uncensored: rata-rata |return| pada hari TIDAK tersensor
    """
    results = []

    for ticker, group in df.groupby("ticker"):
        valid = group[group["pct_change"].notna()].copy()
        n_valid = len(valid)

        if n_valid < min_valid_days:
            continue  # terlalu sedikit data, skip biar nggak noise

        n_censored = int((valid["hit_ARA"] | valid["hit_ARB"]).sum())
        pct_censored = n_censored / n_valid

        daily_vol = valid["pct_change"].std(ddof=1)
        naive_annualized_vol = daily_vol * np.sqrt(TRADING_DAYS_PER_YEAR)

        censored_mask = valid["hit_ARA"] | valid["hit_ARB"]
        mean_abs_censored = (
            valid.loc[censored_mask, "pct_change"].abs().mean()
            if censored_mask.any() else np.nan
        )
        mean_abs_uncensored = (
            valid.loc[~censored_mask, "pct_change"].abs().mean()
            if (~censored_mask).any() else np.nan
        )

        results.append({
            "ticker": ticker,
            "n_valid_days": n_valid,
            "n_censored_days": n_censored,
            "pct_censored": pct_censored,
            "naive_annualized_vol": naive_annualized_vol,
            "mean_abs_return_censored": mean_abs_censored,
            "mean_abs_return_uncensored": mean_abs_uncensored,
        })

    return pd.DataFrame(results).sort_values("pct_censored", ascending=False)


def summarize_distortion_by_censoring_bucket(vol_summary: pd.DataFrame) -> pd.DataFrame:
    """
    Kelompokkan emiten berdasarkan seberapa sering kena ARA/ARB (bucket),
    lalu lihat rata-rata volatilitas naive per bucket.

    Hipotesis yang mau divalidasi: kalau censoring beneran mendistorsi
    estimasi vol, maka HUBUNGAN antara pct_censored dan naive_vol harusnya
    tidak monoton sederhana secara vol makin gede pct_censored dilihat
    saja -- karena vol yang "seharusnya" makin gede itu justru yang paling
    banyak ke-clip oleh sensor.
    """
    bins = [0, 0.01, 0.03, 0.05, 0.10, 1.0]
    labels = ["0-1%", "1-3%", "3-5%", "5-10%", ">10%"]

    vol_summary = vol_summary.copy()
    vol_summary["censoring_bucket"] = pd.cut(
        vol_summary["pct_censored"], bins=bins, labels=labels, include_lowest=True
    )

    summary = vol_summary.groupby("censoring_bucket", observed=True).agg(
        n_tickers=("ticker", "count"),
        avg_naive_vol=("naive_annualized_vol", "mean"),
        median_naive_vol=("naive_annualized_vol", "median"),
        avg_mean_abs_return_censored=("mean_abs_return_censored", "mean"),
        avg_mean_abs_return_uncensored=("mean_abs_return_uncensored", "mean"),
    )
    return summary


if __name__ == "__main__":
    df = pd.read_parquet("data/interim/ara_arb_flagged.parquet")
    vol_summary = compute_naive_volatility_per_ticker(df)
    vol_summary.to_csv("data/processed/naive_volatility_per_ticker.csv", index=False)

    bucket_summary = summarize_distortion_by_censoring_bucket(vol_summary)

    print("=== Ringkasan distorsi per bucket exposure ARA/ARB ===\n")
    print(bucket_summary)

    print(f"\nTotal emiten dianalisis: {len(vol_summary)}")
    print(f"Disimpan ke: data/processed/naive_volatility_per_ticker.csv")