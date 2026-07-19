"""
Unit test untuk src/models/censored_volatility.py

Menggunakan data sintetis (bukan data asli) supaya hasil deterministik
dan bisa divalidasi terhadap ground truth yang kita tahu persis.

Jalankan dengan: pytest tests/test_censored_volatility.py -v
"""

import sys
import os
import numpy as np
import pandas as pd
from datetime import date

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models.censored_volatility import estimate_censored_volatility_for_ticker


def _make_synthetic_group(sigma_true: float, n: int, arb_ara_limit: float, seed: int = 42):
    """
    Bikin data return sintetis ~ N(0, sigma_true), lalu terapkan censoring
    di batas +-arb_ara_limit -- persis mensimulasikan mekanisme ARA/ARB.

    Tanggal dipilih 2024-01-02, yang masuk rezim phase2_symmetric
    (ARA=ARB=25% untuk tier harga 200-5000), jadi arb_ara_limit yang dipakai
    di sini harus 0.25 supaya konsisten dengan lookup table asli.
    """
    rng = np.random.default_rng(seed)
    latent_returns = rng.normal(loc=0.0, scale=sigma_true, size=n)

    observed = np.clip(latent_returns, -arb_ara_limit, arb_ara_limit)
    hit_arb = latent_returns <= -arb_ara_limit
    hit_ara = latent_returns >= arb_ara_limit

    df = pd.DataFrame({
        "date": [pd.Timestamp("2024-01-02")] * n,
        "previous": [1000.0] * n,  # tier 200-5000 -> ARA=ARB=25% di rezim symmetric
        "pct_change": observed,
        "hit_ARA": hit_ara,
        "hit_ARB": hit_arb,
    })
    return df


class TestEstimateCensoredVolatility:
    def test_returns_none_if_too_few_valid_days(self):
        df = _make_synthetic_group(sigma_true=0.03, n=10, arb_ara_limit=0.25)
        result = estimate_censored_volatility_for_ticker(df)
        assert result is None  # di bawah MIN_VALID_DAYS (60)

    def test_no_censoring_corrected_approx_equals_naive(self):
        # sigma_true jauh lebih kecil dari batas (0.03 vs limit 0.25,
        # artinya batas itu ~8 sigma jauhnya) -> praktis nol hari censoring
        # -> MLE harusnya konvergen ke hasil yang hampir sama dengan naive std
        df = _make_synthetic_group(sigma_true=0.03, n=500, arb_ara_limit=0.25)
        result = estimate_censored_volatility_for_ticker(df)

        assert result is not None
        assert result["n_censored_days"] == 0
        ratio = result["vol_underestimation_ratio"]
        assert 0.97 < ratio < 1.03, f"Rasio {ratio} harusnya ~1.0 tanpa censoring"

    def test_with_meaningful_censoring_corrected_exceeds_naive(self):
        # sigma_true relatif besar dibanding batas (0.15 vs limit 0.25,
        # ~1.67 sigma) -> censoring jadi sering terjadi -> corrected vol
        # harus signifikan lebih tinggi dari naive vol
        df = _make_synthetic_group(sigma_true=0.15, n=2000, arb_ara_limit=0.25)
        result = estimate_censored_volatility_for_ticker(df)

        assert result is not None
        assert result["n_censored_days"] > 50, "Harus ada censoring yang cukup buat test ini bermakna"
        assert result["corrected_daily_vol"] > result["naive_daily_vol"], \
            "Corrected vol harus lebih tinggi dari naive vol kalau ada censoring signifikan"
        assert result["vol_underestimation_ratio"] > 1.05

    def test_corrected_sigma_recovers_true_sigma_reasonably(self):
        # Validasi paling penting: apakah MLE berhasil "menebak balik" sigma_true
        # yang beneran dipakai buat generate data, meskipun sebagian data disensor?
        # Toleransi longgar (30%) karena ini estimasi statistik dengan sampel finite.
        sigma_true = 0.15
        df = _make_synthetic_group(sigma_true=sigma_true, n=3000, arb_ara_limit=0.25, seed=7)
        result = estimate_censored_volatility_for_ticker(df)

        assert result is not None
        corrected = result["corrected_daily_vol"]
        naive = result["naive_daily_vol"]

        # Corrected harus lebih dekat ke sigma_true dibanding naive
        assert abs(corrected - sigma_true) < abs(naive - sigma_true), \
            "Corrected vol harusnya lebih dekat ke sigma_true dibanding naive vol"

        # Dan berada dalam toleransi wajar dari sigma_true
        assert 0.70 * sigma_true < corrected < 1.30 * sigma_true

    def test_more_censoring_gives_bigger_gap(self):
        # Sanity check monoton: makin besar sigma_true relatif ke batas
        # (makin sering censoring), makin besar gap corrected vs naive
        df_low = _make_synthetic_group(sigma_true=0.08, n=2000, arb_ara_limit=0.25, seed=1)
        df_high = _make_synthetic_group(sigma_true=0.18, n=2000, arb_ara_limit=0.25, seed=1)

        result_low = estimate_censored_volatility_for_ticker(df_low)
        result_high = estimate_censored_volatility_for_ticker(df_high)

        assert result_low["pct_censored"] < result_high["pct_censored"]
        assert result_low["vol_underestimation_ratio"] < result_high["vol_underestimation_ratio"]