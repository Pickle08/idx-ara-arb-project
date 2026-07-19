"""
Lookup table batas ARA/ARB Bursa Efek Indonesia berdasarkan periode.

Sumber:
- Pra-2020: batas tiered by harga saham (35% / 25% / 20%)
- Maret 2020 (awal pandemi): ARB dipangkas jadi 7% flat, ARA tetap tiered
- 5 Juni 2023 (Fase I): ARB naik jadi 15% flat, ARA tetap tiered
- 4 Sept 2023 (Fase II - Simetris): ARB disamakan dengan ARA (tiered)
- 8 April 2025: ARB diseragamkan lagi jadi 15% flat, ARA tetap tiered
  (SK Direksi Kep-00002/BEI/04-2025 & Kep-00003/BEI/04-2025)

PENTING: kalau ada perubahan lanjutan setelah project ini dibuat,
tambahkan periode baru di ARA_ARB_RULES, jangan overwrite yang lama.
Aturan efektif untuk 8 April 2025 dianggap masih berlaku sampai
ada info baru — verifikasi ulang kalau menganalisis data setelah itu.
"""

from datetime import date
from dataclasses import dataclass


@dataclass
class PriceTierLimit:
    """Batas ARA/ARB untuk satu tier harga saham."""
    min_price: float
    max_price: float  # gunakan float('inf') untuk tier teratas
    ara_pct: float
    arb_pct: float


@dataclass
class RulePeriod:
    """Satu periode aturan, berlaku dari effective_date sampai periode berikutnya."""
    effective_date: date
    label: str
    tiers: list[PriceTierLimit]


# Urutan HARUS kronologis (dari lama ke baru)
ARA_ARB_RULES: list[RulePeriod] = [
    RulePeriod(
        effective_date=date(2000, 1, 1),
        label="pre_pandemic",
        tiers=[
            PriceTierLimit(50, 200, ara_pct=0.35, arb_pct=0.35),
            PriceTierLimit(200, 5000, ara_pct=0.25, arb_pct=0.25),
            PriceTierLimit(5000, float("inf"), ara_pct=0.20, arb_pct=0.20),
        ],
    ),
    RulePeriod(
        effective_date=date(2020, 3, 1),
        label="pandemic_arb_capped_7pct",
        tiers=[
            PriceTierLimit(50, 200, ara_pct=0.35, arb_pct=0.07),
            PriceTierLimit(200, 5000, ara_pct=0.25, arb_pct=0.07),
            PriceTierLimit(5000, float("inf"), ara_pct=0.20, arb_pct=0.07),
        ],
    ),
    RulePeriod(
        effective_date=date(2023, 6, 5),
        label="phase1_arb_15pct",
        tiers=[
            PriceTierLimit(50, 200, ara_pct=0.35, arb_pct=0.15),
            PriceTierLimit(200, 5000, ara_pct=0.25, arb_pct=0.15),
            PriceTierLimit(5000, float("inf"), ara_pct=0.20, arb_pct=0.15),
        ],
    ),
    RulePeriod(
        effective_date=date(2023, 9, 4),
        label="phase2_symmetric",
        tiers=[
            PriceTierLimit(50, 200, ara_pct=0.35, arb_pct=0.35),
            PriceTierLimit(200, 5000, ara_pct=0.25, arb_pct=0.25),
            PriceTierLimit(5000, float("inf"), ara_pct=0.20, arb_pct=0.20),
        ],
    ),
    RulePeriod(
        effective_date=date(2025, 4, 8),
        label="2025_arb_flat_15pct",
        tiers=[
            PriceTierLimit(50, 200, ara_pct=0.35, arb_pct=0.15),
            PriceTierLimit(200, 5000, ara_pct=0.25, arb_pct=0.15),
            PriceTierLimit(5000, float("inf"), ara_pct=0.20, arb_pct=0.15),
        ],
    ),
]


def get_rule_period(trade_date: date) -> RulePeriod:
    """Cari periode aturan mana yang berlaku untuk suatu tanggal trading."""
    applicable = [r for r in ARA_ARB_RULES if r.effective_date <= trade_date]
    if not applicable:
        raise ValueError(
            f"Tanggal {trade_date} lebih awal dari data aturan yang tersedia."
        )
    return applicable[-1]


def get_ara_arb_limit(trade_date: date, previous_close: float) -> PriceTierLimit:
    """
    Ambil batas ARA/ARB (dalam desimal, misal 0.25 = 25%) yang berlaku
    untuk suatu tanggal dan harga closing sebelumnya.
    """
    period = get_rule_period(trade_date)
    for tier in period.tiers:
        if tier.min_price <= previous_close < tier.max_price:
            return tier
    raise ValueError(f"Harga {previous_close} tidak masuk tier manapun.")