"""
Deteksi hari-hari suatu emiten IDX kena ARA (Auto Rejection Atas) atau
ARB (Auto Rejection Bawah), berdasarkan lookup table di src/rules/ara_arb_limits.py.

Jalankan langsung untuk proses semua emiten:
    python -m src.data_prep.detect_ara_arb
"""

import os
import sys
import pandas as pd
from datetime import date

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.rules.ara_arb_limits import get_ara_arb_limit


RAW_DATA_DIR = os.path.join("data", "raw", "saham_semua")
OUTPUT_DIR = os.path.join("data", "interim")

# Toleransi kecil karena rounding harga (tick size), bukan exact match ke batas
TOLERANCE = 0.005  # 0.5 percentage point


def load_emiten_csv(filepath: str) -> pd.DataFrame:
    """Load 1 file CSV emiten, tangani suspend dan tipe data."""
    df = pd.read_csv(filepath, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def is_suspended_day(row: pd.Series) -> bool:
    """
    Hari disebut 'suspended' kalau semua kolom trading utama bernilai 0,
    sesuai catatan di data/raw/COLUMN_REFERENCE.md.
    """
    return (
        row["high"] == 0
        and row["low"] == 0
        and row["change"] == 0
        and row["volume"] == 0
        and row["value"] == 0
        and row["frequency"] == 0
    )


def detect_ara_arb_for_emiten(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """
    Tambahkan kolom pct_change, hit_ARA, hit_ARB, is_suspended
    untuk satu dataframe emiten.
    """
    df = df.copy()
    df["ticker"] = ticker
    df["is_suspended"] = df.apply(is_suspended_day, axis=1)

    pct_change = []
    hit_ara = []
    hit_arb = []
    skip_reason = []

    for _, row in df.iterrows():
        # Skip kalau suspended, previous close 0, atau ini row pertama (previous NaN)
        if row["is_suspended"]:
            pct_change.append(None)
            hit_ara.append(False)
            hit_arb.append(False)
            skip_reason.append("suspended")
            continue

        if pd.isna(row["previous"]) or row["previous"] <= 0:
            pct_change.append(None)
            hit_ara.append(False)
            hit_arb.append(False)
            skip_reason.append("no_previous_close")
            continue

        change_pct = (row["close"] - row["previous"]) / row["previous"]
        pct_change.append(change_pct)

        trade_date = row["date"].date() if hasattr(row["date"], "date") else row["date"]

        try:
            limit = get_ara_arb_limit(trade_date, previous_close=row["previous"])
        except ValueError:
            # Harga di luar tier yang didukung (misal < 50) atau tanggal di luar rentang aturan
            hit_ara.append(False)
            hit_arb.append(False)
            skip_reason.append("out_of_rule_range")
            continue

        hit_ara.append(change_pct >= (limit.ara_pct - TOLERANCE))
        hit_arb.append(change_pct <= -(limit.arb_pct - TOLERANCE))
        skip_reason.append(None)

    df["pct_change"] = pct_change
    df["hit_ARA"] = hit_ara
    df["hit_ARB"] = hit_arb
    df["skip_reason"] = skip_reason

    return df


def process_all_emiten(raw_dir: str = RAW_DATA_DIR, output_dir: str = OUTPUT_DIR):
    """Proses semua file CSV di raw_dir, gabungkan hasilnya, simpan ke output_dir."""
    os.makedirs(output_dir, exist_ok=True)

    all_results = []
    csv_files = sorted(f for f in os.listdir(raw_dir) if f.endswith(".csv"))

    print(f"Memproses {len(csv_files)} file emiten...")

    failed_files = []

    for i, filename in enumerate(csv_files, 1):
        ticker = filename.replace(".csv", "")
        filepath = os.path.join(raw_dir, filename)

        try:
            df = load_emiten_csv(filepath)
            result = detect_ara_arb_for_emiten(df, ticker)
            all_results.append(result)
        except Exception as e:
            failed_files.append((filename, str(e)))
            continue

        if i % 100 == 0:
            print(f"  ...{i}/{len(csv_files)} selesai")

    combined = pd.concat(all_results, ignore_index=True)

    output_path = os.path.join(output_dir, "ara_arb_flagged.parquet")
    combined.to_parquet(output_path, index=False)

    print(f"\nSelesai. Total baris: {len(combined):,}")
    print(f"Disimpan ke: {output_path}")
    print(f"\nRingkasan:")
    print(f"  Hari kena ARA : {combined['hit_ARA'].sum():,}")
    print(f"  Hari kena ARB : {combined['hit_ARB'].sum():,}")
    print(f"  Hari suspended: {combined['is_suspended'].sum():,}")

    if failed_files:
        print(f"\nPERINGATAN: {len(failed_files)} file gagal diproses:")
        for fname, err in failed_files[:10]:
            print(f"  - {fname}: {err}")

    return combined


if __name__ == "__main__":
    process_all_emiten()