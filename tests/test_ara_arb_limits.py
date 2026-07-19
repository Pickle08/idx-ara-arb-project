"""
Unit test untuk src/rules/ara_arb_limits.py

Jalankan dengan: pytest tests/test_ara_arb_limits.py -v
"""

import sys
import os
from datetime import date
import pytest

# Biar bisa import dari src/ tanpa perlu install package
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.rules.ara_arb_limits import get_rule_period, get_ara_arb_limit


class TestGetRulePeriod:
    def test_pre_pandemic_period(self):
        period = get_rule_period(date(2019, 8, 1))
        assert period.label == "pre_pandemic"

    def test_pandemic_period_start(self):
        # Tepat di tanggal efektif harus masuk periode baru
        period = get_rule_period(date(2020, 3, 1))
        assert period.label == "pandemic_arb_capped_7pct"

    def test_pandemic_period_before_effective_date(self):
        # Sehari sebelum efektif harus masih periode lama
        period = get_rule_period(date(2020, 2, 29))
        assert period.label == "pre_pandemic"

    def test_phase1_2023(self):
        period = get_rule_period(date(2023, 6, 5))
        assert period.label == "phase1_arb_15pct"

    def test_phase2_symmetric_2023(self):
        period = get_rule_period(date(2023, 9, 4))
        assert period.label == "phase2_symmetric"

    def test_between_phase1_and_phase2(self):
        # Tanggal di antara 5 Jun dan 4 Sep 2023 harus masih phase1
        period = get_rule_period(date(2023, 7, 15))
        assert period.label == "phase1_arb_15pct"

    def test_2025_new_rule(self):
        period = get_rule_period(date(2025, 4, 8))
        assert period.label == "2025_arb_flat_15pct"

    def test_2025_after_effective_date(self):
        period = get_rule_period(date(2025, 12, 31))
        assert period.label == "2025_arb_flat_15pct"

    def test_date_before_all_rules_raises(self):
        with pytest.raises(ValueError):
            get_rule_period(date(1999, 1, 1))


class TestGetAraArbLimit:
    def test_low_price_tier_pre_pandemic(self):
        # Harga Rp 100 (tier 50-200), pre-pandemic -> ARA=ARB=35%
        limit = get_ara_arb_limit(date(2019, 8, 1), previous_close=100)
        assert limit.ara_pct == 0.35
        assert limit.arb_pct == 0.35

    def test_mid_price_tier_pandemic(self):
        # Harga Rp 1000 (tier 200-5000), masa pandemi -> ARA=25%, ARB=7%
        limit = get_ara_arb_limit(date(2020, 4, 1), previous_close=1000)
        assert limit.ara_pct == 0.25
        assert limit.arb_pct == 0.07

    def test_high_price_tier_2025(self):
        # Harga Rp 10000 (tier >5000), rezim 2025 -> ARA=20%, ARB=15%
        limit = get_ara_arb_limit(date(2025, 6, 1), previous_close=10000)
        assert limit.ara_pct == 0.20
        assert limit.arb_pct == 0.15

    def test_symmetric_phase_arb_equals_ara(self):
        # Masa symmetric (Sep 2023), ARB harus sama dengan ARA di semua tier
        limit_low = get_ara_arb_limit(date(2023, 10, 1), previous_close=100)
        limit_mid = get_ara_arb_limit(date(2023, 10, 1), previous_close=1000)
        limit_high = get_ara_arb_limit(date(2023, 10, 1), previous_close=10000)
        assert limit_low.ara_pct == limit_low.arb_pct
        assert limit_mid.ara_pct == limit_mid.arb_pct
        assert limit_high.ara_pct == limit_high.arb_pct

    def test_tier_boundary_exact_200(self):
        # Rp 200 tepat harus masuk tier 200-5000, bukan tier 50-200
        # (karena kondisi di kode pakai min_price <= x < max_price)
        limit = get_ara_arb_limit(date(2019, 8, 1), previous_close=200)
        assert limit.ara_pct == 0.25  # tier tengah, bukan 0.35

    def test_tier_boundary_exact_5000(self):
        limit = get_ara_arb_limit(date(2019, 8, 1), previous_close=5000)
        assert limit.ara_pct == 0.20  # tier atas, bukan 0.25

    def test_price_below_50_raises(self):
        with pytest.raises(ValueError):
            get_ara_arb_limit(date(2019, 8, 1), previous_close=30)