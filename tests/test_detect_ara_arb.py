"""
Unit test untuk src/data_prep/detect_ara_arb.py

Jalankan dengan: pytest tests/test_detect_ara_arb.py -v
"""

import sys
import os
import pandas as pd
from datetime import date

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_prep.detect_ara_arb import is_suspended_day, detect_ara_arb_for_emiten


class TestIsSuspendedDay:
    def test_all_zero_is_suspended(self):
        row = pd.Series({
            "high": 0, "low": 0, "change": 0,
            "volume": 0, "value": 0, "frequency": 0,
        })
        assert is_suspended_day(row)

    def test_normal_trading_day_not_suspended(self):
        row = pd.Series({
            "high": 105, "low": 98, "change": 2,
            "volume": 150000, "value": 15_000_000, "frequency": 320,
        })
        assert not is_suspended_day(row)

    def test_partial_zero_not_suspended(self):
        # Kasus edge: kalau cuma sebagian kolom nol (misal frequency 0 tapi
        # ada volume), itu BUKAN suspend -- harus tetap dianggap trading day
        row = pd.Series({
            "high": 105, "low": 98, "change": 0,
            "volume": 100, "value": 10000, "frequency": 0,
        })
        assert not is_suspended_day(row)


class TestDetectAraArbForEmiten:
    def _make_df(self, rows):
        return pd.DataFrame(rows)

    def test_first_row_no_previous_is_skipped(self):
        df = self._make_df([
            {"date": pd.Timestamp("2024-01-02"), "previous": None, "close": 1000,
             "high": 1010, "low": 990, "change": 0, "volume": 100, "value": 100000,
             "frequency": 10},
        ])
        result = detect_ara_arb_for_emiten(df, "TEST")
        assert result.loc[0, "skip_reason"] == "no_previous_close"
        assert result.loc[0, "hit_ARA"] == False
        assert result.loc[0, "hit_ARB"] == False
        assert pd.isna(result.loc[0, "pct_change"])

    def test_suspended_day_is_skipped(self):
        df = self._make_df([
            {"date": pd.Timestamp("2024-01-02"), "previous": 1000, "close": 1000,
             "high": 0, "low": 0, "change": 0, "volume": 0, "value": 0, "frequency": 0},
        ])
        result = detect_ara_arb_for_emiten(df, "TEST")
        assert result.loc[0, "is_suspended"] == True
        assert result.loc[0, "skip_reason"] == "suspended"
        assert pd.isna(result.loc[0, "pct_change"])

    def test_normal_day_no_censoring(self):
        # Previous 1000 (tier 200-5000), close 1020 -> +2%, jauh dari batas
        # apapun -> harus hit_ARA=False, hit_ARB=False
        df = self._make_df([
            {"date": pd.Timestamp("2024-01-02"), "previous": 1000, "close": 1020,
             "high": 1025, "low": 995, "change": 20, "volume": 5000, "value": 5_000_000,
             "frequency": 50},
        ])
        result = detect_ara_arb_for_emiten(df, "TEST")
        assert result.loc[0, "hit_ARA"] == False
        assert result.loc[0, "hit_ARB"] == False
        assert abs(result.loc[0, "pct_change"] - 0.02) < 1e-9

    def test_hit_arb_detected(self):
        # 2024-01-02 masuk rezim phase2_symmetric (ARA=ARB=25% untuk tier 200-5000)
        # Previous 1000, close 750 -> -25%, harus kena ARB
        df = self._make_df([
            {"date": pd.Timestamp("2024-01-02"), "previous": 1000, "close": 750,
             "high": 1000, "low": 750, "change": -250, "volume": 5000, "value": 3_750_000,
             "frequency": 80},
        ])
        result = detect_ara_arb_for_emiten(df, "TEST")
        assert result.loc[0, "hit_ARB"] == True
        assert result.loc[0, "hit_ARA"] == False

    def test_hit_ara_detected(self):
        # Previous 1000, close 1250 -> +25%, harus kena ARA (rezim symmetric)
        df = self._make_df([
            {"date": pd.Timestamp("2024-01-02"), "previous": 1000, "close": 1250,
             "high": 1250, "low": 1000, "change": 250, "volume": 5000, "value": 6_250_000,
             "frequency": 90},
        ])
        result = detect_ara_arb_for_emiten(df, "TEST")
        assert result.loc[0, "hit_ARA"] == True
        assert result.loc[0, "hit_ARB"] == False

    def test_tolerance_handles_rounding(self):
        # Previous 1000, close 754 -> -24.6%, masih dalam toleransi 0.5pp
        # dari batas 25% -> harus tetap dianggap hit_ARB
        df = self._make_df([
            {"date": pd.Timestamp("2024-01-02"), "previous": 1000, "close": 754,
             "high": 1000, "low": 754, "change": -246, "volume": 5000, "value": 3_770_000,
             "frequency": 70},
        ])
        result = detect_ara_arb_for_emiten(df, "TEST")
        assert result.loc[0, "hit_ARB"] == True