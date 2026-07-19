# IDX ARA/ARB Volatility Distortion Analysis

Analisis kuantitatif bagaimana mekanisme **Auto Rejection Atas/Bawah (ARA/ARB)**
di Bursa Efek Indonesia mendistorsi estimasi volatilitas saham, dan dampak
konkretnya terhadap risk management (margin call / VaR threshold).

**Thesis singkat**: setiap kali harga saham "mentok" di batas ARA/ARB, exchange
mencatat itu sebagai nilai akhir hari itu — padahal itu cuma batas maksimum yang
diizinkan bergerak, bukan titik henti alami. Model volatilitas standar
(realized volatility, Black-Scholes, dll) menganggap nilai tercatat itu sebagai
kebenaran, sehingga systematically underestimate risiko untuk saham yang sering
kena limit.

🔗 **[Lihat dashboard interaktif](reports/dashboard.html)** (buka langsung di browser)

---

## Temuan Utama

**1. Deteksi & validasi historis** — 958 emiten, 1,078,040 baris data harian
(2019-2025), lookup table 5 rezim aturan ARA/ARB. Validasi: ARB rate turun dari
2.88% (2022) ke 0.05% (2024) persis bertepatan dengan berlakunya aturan
symmetric (Sept 2023) — bukti model deteksi bekerja sesuai histori kebijakan.

**2. Kuantifikasi distorsi volatilitas** (censored likelihood MLE) — untuk
saham dengan exposure ARA/ARB tinggi (>10% hari trading), volatilitas naive
underestimate sekitar **11%** dibanding estimasi yang correct untuk censoring:

| Exposure ARA/ARB | N saham | Naive vol (annual) | Corrected vol (annual) |
| ---------------- | ------- | ------------------ | ---------------------- |
| 0-1%             | 142     | 41.7%              | 41.9%                  |
| 1-3%             | 367     | 61.5%              | 62.3%                  |
| 3-5%             | 149     | 79.6%              | 82.1%                  |
| 5-10%            | 89      | 91.0%              | 96.1%                  |
| **>10%**         | 14      | 118.2%             | **133.1%**             |

**3. Dampak ke margin call / VaR** — kalau margin threshold dihitung pakai
naive vol, breach rate aktual untuk saham exposure tinggi bisa **hampir 2x**
lebih sering dari yang "dijanjikan" model:

| Exposure ARA/ARB | Breach multiplier (95% VaR) | Breach multiplier (99% VaR) |
| ---------------- | --------------------------- | --------------------------- |
| 0-1%             | 1.02×                       | 1.03×                       |
| 1-3%             | 1.04×                       | 1.08×                       |
| 3-5%             | 1.10×                       | 1.20×                       |
| 5-10%            | 1.19×                       | 1.39×                       |
| **>10%**         | **1.44×**                   | **1.94×**                   |

---

## Metodologi (Pipeline)

1. Deteksi ARA/ARB per hari per emiten
   → src/rules/ara_arb_limits.py (lookup table 5 rezim aturan)
   → src/data_prep/detect_ara_arb.py
2. Kuantifikasi deskriptif (naive volatility per exposure bucket)
   → src/features/volatility_features.py
3. Koreksi via censored likelihood MLE (Tobit-style)
   → src/models/censored_volatility.py
4. Simulasi dampak ke VaR / margin call
   → src/models/var_margin_impact.py
5. Visualisasi
   → src/viz/plot_return_distribution.py
   → reports/dashboard.html

### Cara reproduce dari awal

```bash
pip install -r requirements.txt

# 1. Deteksi ARA/ARB (butuh ~1 menit)
python -m src.data_prep.detect_ara_arb

# 2. Analisis deskriptif
python -m src.features.volatility_features

# 3. Model koreksi (censored MLE, butuh ~1 menit)
python -m src.models.censored_volatility

# 4. Dampak VaR/margin
python -m src.models.var_margin_impact

# 5. Visualisasi
python -m src.viz.plot_return_distribution
```

---

## Struktur Folder

```
.
├── data/
│   ├── raw/                     # Data mentah, JANGAN diedit langsung
│   │   ├── saham_semua/         # 958 CSV, 1 file per emiten (semua papan)
│   │   ├── saham_lq45/          # Subset emiten LQ45 saja
│   │   ├── metadata/            # Daftar emiten, sektor
│   │   ├── COLUMN_REFERENCE.md
│   │   ├── SOURCE_README.md
│   │   ├── SOURCE_LICENSE.md
│   │   └── source_info.json
│   ├── interim/
│   │   └── ara_arb_flagged.parquet       # Hasil deteksi ARA/ARB (1.08M baris)
│   └── processed/
│       ├── naive_volatility_per_ticker.csv
│       ├── censored_volatility_estimates.csv
│       └── var_margin_impact.csv
├── notebooks/                    # Eksplorasi ad-hoc (belum terpakai)
├── src/
│   ├── rules/                    # Lookup table batas ARA/ARB per periode
│   ├── data_prep/                # Deteksi ARA/ARB
│   ├── features/                 # Volatilitas naive + exposure stats
│   ├── models/                   # Censored MLE + simulasi dampak VaR
│   └── viz/                      # Plotting
├── reports/
│   ├── figures/                  # PNG hasil plot
│   └── dashboard.html            # Dashboard interaktif (buka di browser)
├── tests/                        # Unit test (src/rules/)
├── README.md
└── requirements.txt
```

---

## Keterbatasan

1. **Asumsi return i.i.d. Normal** — realitasnya return saham fat-tailed dan
   punya volatility clustering (GARCH effect) yang tidak dimodelkan di sini.
2. **Hari tersensor diasumsikan independen** — padahal ARA/ARB kadang beruntun
   beberapa hari berturut-turut (autokorelasi belum di-address).
3. **Estimasi cross-sectional** — satu σ per emiten sepanjang periode, bukan
   time-varying volatility.
4. **VaR parametric** (asumsi Normal), bukan historical/Monte Carlo VaR.
5. Analisis ini adalah riset independen untuk tujuan edukasi/portofolio,
   **bukan** rekomendasi investasi atau produk risk-management resmi.

---

## Sumber Data

Data historis harga saham IDX (958 emiten, 2019-2025) dari
[wildangunawan/Dataset-Saham-IDX](https://github.com/wildangunawan/Dataset-Saham-IDX),
bersumber dari data publik idx.co.id.

**Lisensi: CC BY-NC 4.0** — non-komersial, wajib cantumkan sumber.

Aturan ARA/ARB bersumber dari SK Direksi Bursa Efek Indonesia, berbagai
periode 2020-2025.
