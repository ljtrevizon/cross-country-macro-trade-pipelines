"""
External Trade Gap & Rentier Export Share Pipeline (1995–2024 Panel).

Processes large-scale bilateral product-country-year trade data (HS92 6-digit)
in memory-efficient chunks to compute country-year aggregates:
    M_total, M_capital, X_total, X_rent, X_NR, and External Gap (B)

Product Classifications:
- Rentier basket: Non-renewable primary commodities under UNCTAD SITC Rev. 3
  (codes 3, 27, 28, 68, 667, 971), including scrap metals (282, 288) and
  electric current (351).
- Capital goods: UN BEC codes 41 and 521.

Classification Coverage Adjustment:
Unallocated HS codes (Chapter 99 or non-numeric entries) cannot be mapped to
SITC Rev. 3 and would otherwise default to non-rentier exports, biasing X_NR
upward and understating B. This pipeline computes the rentier share over the
classified export universe within each country-year and extrapolates it to
total exports, while preserving raw (_raw) series and diagnostic flags for
sensitivity checks.
"""

import numpy as np
import pandas as pd

# File paths
TRADE_DATA_PATH = "data/hs92_country_product_year_6.csv"
BEC_CONCORDANCE_PATH = "data/H0_to_BEC.csv"
SITC_CONCORDANCE_PATH = "data/H0_to_S3.csv"
SAMPLE_SELECTION_PATH = "data/sample_selection.csv"
OUTPUT_PATH = "output/trade_gap_panel.csv"

CHUNK_SIZE = 2_000_000

# Countries excluded due to territorial breakups or source data anomalies
EXCLUDED_COUNTRIES = {"SDN", "SSD", "GRL", "CPV"}

# Countries flagged for major re-export/transit distortion (e.g., gold/crude)
TRANSIT_COUNTRIES = {"ARE"}

# Threshold above which unclassified exports trigger a low-coverage flag
UNCLASSIFIED_THRESHOLD = 0.30

SITC_RENT_PREFIXES = ["3", "27", "28", "68", "667", "971"]
BEC_CAPITAL_PREFIXES = ["41", "521"]

COL_HS = "HS 1988/92 Product Code"
COL_SITC = "SITC Revision 3 Product Code"
COL_BEC = "BEC Product Code"


def build_hs_mapping(concordance_path: str, target_col: str, prefixes: list[str] | None = None) -> set[str]:
    """Return 6-digit HS92 codes matching any target classification prefix."""
    df_map = pd.read_csv(concordance_path, dtype=str).dropna(subset=[COL_HS, target_col])
    hs_codes = df_map[COL_HS].str.strip().str.zfill(6)

    if prefixes is None:
        return set(hs_codes)

    target_codes = df_map[target_col].str.strip()
    mask = np.zeros(len(df_map), dtype=bool)
    for prefix in prefixes:
        mask |= target_codes.str.startswith(prefix).to_numpy()

    return set(hs_codes[mask])


def main() -> None:
    # 1. Load target country sample and build product concordances
    selection = pd.read_csv(SAMPLE_SELECTION_PATH, index_col=0)
    sample_countries = set(selection.index[selection["entra"]]) - EXCLUDED_COUNTRIES

    mapped_hs = build_hs_mapping(SITC_CONCORDANCE_PATH, COL_SITC)
    rent_hs = build_hs_mapping(SITC_CONCORDANCE_PATH, COL_SITC, SITC_RENT_PREFIXES)
    capital_hs = build_hs_mapping(BEC_CONCORDANCE_PATH, COL_BEC, BEC_CAPITAL_PREFIXES)

    print(f"Sample size: {len(sample_countries)} countries")
    print(f"Mapped HS92 codes: {len(mapped_hs)} | Rentier basket: {len(rent_hs)} | Capital goods: {len(capital_hs)}")

    # 2. Chunked aggregation over bilateral product-level trade records
    use_cols = ["country_iso3_code", "product_hs92_code", "year", "export_value", "import_value"]
    dtypes = {
        "country_iso3_code": "string",
        "product_hs92_code": "string",
        "year": "int16",
        "export_value": "float64",
        "import_value": "float64",
    }

    aggregated_chunks = []
    rows_processed = 0

    for chunk in pd.read_csv(TRADE_DATA_PATH, usecols=use_cols, dtype=dtypes, chunksize=CHUNK_SIZE):
        rows_processed += len(chunk)
        chunk = chunk[chunk["country_iso3_code"].isin(sample_countries)]
        if chunk.empty:
            continue

        # Preserve leading zeros in 6-digit HS codes
        hs = chunk["product_hs92_code"].str.strip().str.zfill(6)
        unallocated = ~hs.str.isdigit() | hs.str.startswith("99")
        classified = ~unallocated & hs.isin(mapped_hs)

        chunk = chunk.assign(
            M_total=chunk["import_value"],
            M_capital=chunk["import_value"].where(hs.isin(capital_hs), 0.0),
            X_total=chunk["export_value"],
            X_rent=chunk["export_value"].where(hs.isin(rent_hs), 0.0),
            X_classified=chunk["export_value"].where(classified, 0.0),
        )

        grouped = (
            chunk.groupby(["country_iso3_code", "year"], observed=True)[
                ["M_total", "M_capital", "X_total", "X_rent", "X_classified"]
            ]
            .sum()
        )
        aggregated_chunks.append(grouped)
        print(f"  Processed {rows_processed:,} rows...", end="\r")
    print()

    panel = (
        pd.concat(aggregated_chunks)
        .groupby(level=[0, 1])
        .sum()
        .reset_index()
        .rename(columns={"country_iso3_code": "iso3"})
    )

    # 3. Coverage adjustment & external gap calculation
    panel["classified_share"] = panel["X_classified"] / panel["X_total"]

    # Unadjusted series (retained for robustness checks)
    panel["rent_share_raw"] = panel["X_rent"] / panel["X_total"]
    panel["B_raw"] = 1.0 - (panel["X_total"] - panel["X_rent"]) / panel["M_total"]

    # Coverage-adjusted series
    panel["rent_share"] = panel["X_rent"] / panel["X_classified"]
    panel["X_NR"] = panel["X_total"] * (1.0 - panel["rent_share"])
    panel["B"] = 1.0 - panel["X_NR"] / panel["M_total"]
    panel["capital_import_share"] = panel["M_capital"] / panel["M_total"]

    # 4. Diagnostic flags (non-destructive quality control)
    panel["flag_transit"] = panel["iso3"].isin(TRANSIT_COUNTRIES)
    panel["flag_low_coverage"] = panel["classified_share"] < (1.0 - UNCLASSIFIED_THRESHOLD)
    panel["flag_out_of_domain"] = (panel["rent_share"] > 1.0) | (panel["B"] > 1.0)

    flag_map = [
        ("flag_transit", "transit"),
        ("flag_low_coverage", "low_coverage"),
        ("flag_out_of_domain", "out_of_domain"),
    ]
    panel["flag"] = [
        ";".join(filter(None, row))
        for row in zip(*[np.where(panel[col], label, "") for col, label in flag_map])
    ]

    panel = panel.sort_values(["iso3", "year"])
    panel.to_csv(OUTPUT_PATH, index=False)

    # 5. Summary diagnostics
    print(f"Saved {len(panel)} country-year observations ({panel['iso3'].nunique()} countries, "
          f"{panel['year'].min()}–{panel['year'].max()}) to {OUTPUT_PATH}")
    print(f"Adjusted B median: {panel['B'].median():.3f} | Raw B median: {panel['B_raw'].median():.3f}")
    print(f"Low-coverage observations (<{1 - UNCLASSIFIED_THRESHOLD:.0%} classified): "
          f"{int(panel['flag_low_coverage'].sum())}")


if __name__ == "__main__":
    main()
