"""
Estimasi volatilitas 'sebenarnya' per emiten dengan censored likelihood
(Tobit-style MLE), mengoreksi distorsi dari mekanisme ARA/ARB.

Asumsi model: return harian ~ Normal(mu, sigma) i.i.d.
(Simplifikasi: tidak memodelkan volatility clustering/GARCH effect --
ini keterbatasan yang disengaja untuk tahap awal, lihat catatan di bawah.)

- Hari TIDAK tersensor: kontribusi likelihood = normal pdf f(y | mu, sigma)
- Hari kena ARB (batas bawah -L): return sebenarnya <= -L
  -> kontribusi likelihood = P(Y <= -L) = Phi((-L - mu) / sigma)
- Hari kena ARA (batas atas +U): return sebenarnya >= +U
  -> kontribusi likelihood = P(Y >= +U) = 1 - Phi((U - mu) / sigma)

sigma hasil MLE ini akan >= naive std kalau ada censoring, karena model
'tau' bahwa sebagian massa probabilitas tersembunyi di luar batas.

KETERBATASAN YANG PERLU DISADARI:
1. Asumsi i.i.d. Normal itu simplifikasi -- return saham nyata biasanya
   fat-tailed dan punya volatility clustering. ini bikin sigma di sini
   estimasi 'rata-rata' periode, bukan time-varying vol.
2. Asumsi independen antar hari -- padahal ARA/ARB kadang beruntun
   (limit up/down beberapa hari berturut-turut), yang mengindikasikan
   autokorelasi yang tidak ditangkap model ini.
3. Model ini titik awal buat kuantifikasi gap, BUKAN klaim definitif
   angka volatilitas 'benar'. Untuk institutional use, perlu divalidasi
   lebih lanjut (misal dengan data intraday atau saham serupa yang tidak
   kena limit di periode sama).
"""

import os
import sys
import pandas as pd
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.rules.ara_arb_limits import get_ara_arb_limit

TRADING_DAYS_PER_YEAR = 252
MIN_VALID_DAYS = 60
MIN_CENSORED_DAYS_FOR_CORRECTION = 5  # di bawah ini, koreksi kurang stabil


def _neg_log_likelihood(params, uncensored, arb_bounds, ara_bounds):
    """
    params = [mu, log_sigma] (parametrisasi log biar sigma > 0 terjamin)
    arb_bounds: array nilai batas ARB (positif, misal 0.15 buat 15%) di hari-hari kena ARB
    ara_bounds: array nilai batas ARA (positif) di hari-hari kena ARA
    """
    mu, log_sigma = params
    sigma = np.exp(log_sigma)

    ll = 0.0

    if len(uncensored) > 0:
        ll += norm.logpdf(uncensored, loc=mu, scale=sigma).sum()

    if len(arb_bounds) > 0:
        # censored dari kiri di -arb_bounds -> P(Y <= -bound) = Phi((-bound - mu)/sigma)
        z = (-arb_bounds - mu) / sigma
        ll += norm.logcdf(z).sum()

    if len(ara_bounds) > 0:
        # censored dari kanan di +ara_bounds -> P(Y >= bound) = 1 - Phi((bound - mu)/sigma)
        z = (ara_bounds - mu) / sigma
        ll += norm.logsf(z).sum()

    return -ll  # scipy minimize -> minimkan negative log-likelihood


def estimate_censored_volatility_for_ticker(group: pd.DataFrame) -> dict | None:
    """
    Estimasi mu, sigma (harian) via MLE untuk satu ticker.
    group harus punya kolom: date, previous, pct_change, hit_ARA, hit_ARB
    (hasil dari detect_ara_arb.py, sebelum filter pct_change notna).
    """
    valid = group[group["pct_change"].notna()].copy()
    n_valid = len(valid)

    if n_valid < MIN_VALID_DAYS:
        return None

    censored_mask = valid["hit_ARA"] | valid["hit_ARB"]
    n_censored = int(censored_mask.sum())

    uncensored_returns = valid.loc[~censored_mask, "pct_change"].values

    # Ambil batas ARA/ARB aktual (dalam desimal) untuk tiap hari yang tersensor
    arb_bounds = []
    ara_bounds = []
    for _, row in valid[censored_mask].iterrows():
        trade_date = row["date"].date() if hasattr(row["date"], "date") else row["date"]
        try:
            limit = get_ara_arb_limit(trade_date, previous_close=row["previous"])
        except ValueError:
            continue
        if row["hit_ARB"]:
            arb_bounds.append(limit.arb_pct)
        if row["hit_ARA"]:
            ara_bounds.append(limit.ara_pct)

    arb_bounds = np.array(arb_bounds)
    ara_bounds = np.array(ara_bounds)

    # Titik awal optimisasi: pakai statistik naive dari data uncensored saja
    init_mu = uncensored_returns.mean() if len(uncensored_returns) > 0 else 0.0
    init_sigma = uncensored_returns.std(ddof=1) if len(uncensored_returns) > 1 else 0.02
    init_log_sigma = np.log(max(init_sigma, 1e-4))

    result = minimize(
        _neg_log_likelihood,
        x0=[init_mu, init_log_sigma],
        args=(uncensored_returns, arb_bounds, ara_bounds),
        method="Nelder-Mead",
        options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 2000},
    )

    if not result.success:
        return None

    mu_hat, log_sigma_hat = result.x
    sigma_hat = np.exp(log_sigma_hat)

    naive_sigma = valid["pct_change"].std(ddof=1)

    return {
        "n_valid_days": n_valid,
        "n_censored_days": n_censored,
        "pct_censored": n_censored / n_valid,
        "naive_daily_vol": naive_sigma,
        "naive_annualized_vol": naive_sigma * np.sqrt(TRADING_DAYS_PER_YEAR),
        "corrected_daily_vol": sigma_hat,
        "corrected_annualized_vol": sigma_hat * np.sqrt(TRADING_DAYS_PER_YEAR),
        "vol_underestimation_ratio": sigma_hat / naive_sigma if naive_sigma > 0 else np.nan,
        "mle_converged": result.success,
    }


def run_for_all_tickers(df: pd.DataFrame) -> pd.DataFrame:
    results = []
    tickers = df["ticker"].unique()

    print(f"Menjalankan censored MLE untuk {len(tickers)} emiten...")

    for i, ticker in enumerate(tickers, 1):
        group = df[df["ticker"] == ticker]
        res = estimate_censored_volatility_for_ticker(group)
        if res is not None:
            res["ticker"] = ticker
            results.append(res)

        if i % 100 == 0:
            print(f"  ...{i}/{len(tickers)} diproses")

    result_df = pd.DataFrame(results)
    cols = ["ticker"] + [c for c in result_df.columns if c != "ticker"]
    return result_df[cols].sort_values("pct_censored", ascending=False)


if __name__ == "__main__":
    df = pd.read_parquet("data/interim/ara_arb_flagged.parquet")
    result_df = run_for_all_tickers(df)

    output_path = "data/processed/censored_volatility_estimates.csv"
    result_df.to_csv(output_path, index=False)

    print(f"\nSelesai. {len(result_df)} emiten berhasil diestimasi.")
    print(f"Disimpan ke: {output_path}")

    # Fokus ke emiten dengan censoring yang cukup buat koreksi bermakna
    meaningful = result_df[result_df["n_censored_days"] >= MIN_CENSORED_DAYS_FOR_CORRECTION]
    print(f"\n=== Ringkasan underestimation ratio (emiten dgn >= {MIN_CENSORED_DAYS_FOR_CORRECTION} hari tersensor) ===")
    print(f"N emiten: {len(meaningful)}")
    print(f"Median rasio (corrected/naive vol): {meaningful['vol_underestimation_ratio'].median():.3f}")
    print(f"Mean rasio  (corrected/naive vol): {meaningful['vol_underestimation_ratio'].mean():.3f}")