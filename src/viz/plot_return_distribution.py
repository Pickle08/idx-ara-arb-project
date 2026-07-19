"""
Visualisasi distribusi return harian dengan garis batas ARA/ARB,
untuk membuktikan secara visual efek censoring pada distribusi return.

Menghasilkan 2 plot:
1. Single ticker (TECH, 2022) -- rezim ARB flat 7%, cerita paling bersih
2. Pooled 14 saham paling sering censoring, rezim yang sama -- generalisasi
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

FIGURES_DIR = os.path.join("reports", "figures")

# Rezim pandemi: ARB flat 7%, berlaku 2020-03-01 s/d 2023-06-04
PANDEMIC_START = "2020-03-01"
PANDEMIC_END = "2023-06-05"  # exclusive
ARB_LIMIT_PANDEMIC = 0.07


def plot_single_ticker(df: pd.DataFrame, ticker: str, year: int, arb_limit: float):
    """Histogram return harian 1 saham, 1 tahun, 1 rezim aturan (garis batas konstan)."""
    subset = df[
        (df["ticker"] == ticker)
        & (pd.to_datetime(df["date"]).dt.year == year)
        & (df["pct_change"].notna())
    ].copy()

    fig, ax = plt.subplots(figsize=(9, 5.5))

    normal = subset[~(subset["hit_ARA"] | subset["hit_ARB"])]["pct_change"]
    arb = subset[subset["hit_ARB"]]["pct_change"]
    ara = subset[subset["hit_ARA"]]["pct_change"]

    bins = 40
    ax.hist(normal, bins=bins, color="#4C72B0", alpha=0.8, label="Hari normal")
    if len(arb) > 0:
        ax.hist(arb, bins=10, color="#C44E52", alpha=0.9, label="Kena ARB")
    if len(ara) > 0:
        ax.hist(ara, bins=10, color="#55A868", alpha=0.9, label="Kena ARA")

    ax.axvline(-arb_limit, color="#C44E52", linestyle="--", linewidth=1.5,
               label=f"Batas ARB ({-arb_limit:.0%})")

    ax.set_title(f"Distribusi Return Harian: {ticker} ({year})\n"
                 f"Rezim ARB flat {arb_limit:.0%} (masa pandemi)", fontsize=12)
    ax.set_xlabel("Return harian")
    ax.set_ylabel("Frekuensi (jumlah hari)")
    ax.legend()
    ax.grid(alpha=0.2)

    output_path = os.path.join(FIGURES_DIR, f"return_distribution_{ticker}_{year}.png")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved: {output_path} ({len(subset)} hari, {len(arb)} kena ARB, {len(ara)} kena ARA)")


def plot_pooled(df: pd.DataFrame, tickers: list, arb_limit: float):
    """Histogram gabungan beberapa saham high-censoring, rezim ARB 7% flat."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    mask = (
        df["ticker"].isin(tickers)
        & (df["date"] >= PANDEMIC_START)
        & (df["date"] < PANDEMIC_END)
        & (df["pct_change"].notna())
    )
    subset = df[mask]

    fig, ax = plt.subplots(figsize=(9, 5.5))

    normal = subset[~(subset["hit_ARA"] | subset["hit_ARB"])]["pct_change"]
    arb = subset[subset["hit_ARB"]]["pct_change"]
    ara = subset[subset["hit_ARA"]]["pct_change"]

    ax.hist(normal, bins=60, color="#4C72B0", alpha=0.8, label="Hari normal")
    ax.hist(arb, bins=15, color="#C44E52", alpha=0.9, label="Kena ARB")
    ax.hist(ara, bins=15, color="#55A868", alpha=0.9, label="Kena ARA")

    ax.axvline(-arb_limit, color="#C44E52", linestyle="--", linewidth=1.5,
               label=f"Batas ARB ({-arb_limit:.0%})")

    ax.set_title(
        f"Distribusi Return Harian Gabungan: {len(tickers)} Saham Paling Sering Censoring\n"
        f"Periode {PANDEMIC_START} s/d {PANDEMIC_END} (rezim ARB flat {arb_limit:.0%})",
        fontsize=12
    )
    ax.set_xlabel("Return harian")
    ax.set_ylabel("Frekuensi (jumlah hari)")
    ax.legend()
    ax.grid(alpha=0.2)

    output_path = os.path.join(FIGURES_DIR, "return_distribution_pooled_top14.png")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Saved: {output_path} ({len(subset)} hari, {len(arb)} kena ARB, {len(ara)} kena ARA)")


if __name__ == "__main__":
    os.makedirs(FIGURES_DIR, exist_ok=True)
    df = pd.read_parquet("data/interim/ara_arb_flagged.parquet")

    vol_summary = pd.read_csv("data/processed/censored_volatility_estimates.csv")
    top14_tickers = vol_summary.sort_values("pct_censored", ascending=False).head(14)["ticker"].tolist()

    plot_single_ticker(df, ticker="TECH", year=2022, arb_limit=ARB_LIMIT_PANDEMIC)
    plot_pooled(df, tickers=top14_tickers, arb_limit=ARB_LIMIT_PANDEMIC)