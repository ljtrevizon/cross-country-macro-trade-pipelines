"""
Sectoral Value Added & Employment Harmonization Pipeline (ISIC Rev. 3).

Merges primary UNSD National Accounts Main Aggregates (AMA) with ILOSTAT
employment series to isolate the extractive and utilities enclave core:
    VA_core = ISIC (C–E) - ISIC (D)   [Mining & quarrying + Electricity, gas & water]
    VA_rest = Total Value Added - VA_core

Methodological Highlights:
- Primary Source Provenance: Extracts directly from UNSD AMA rather than secondary
  compilations, ensuring full 1970–2024 historical coverage and automated
  extraction of country-level methodological footnotes.
- Valuation Consistency: Uses Total Value Added (TVA) rather than GDP as the
  denominator to exclude net product taxes/subsidies from non-core sectors.
"""

import pandas as pd
import pycountry

# File paths
AMA_EXCEL_PATH = "data/raw/Download-GDPcurrent-USD-countries.xlsx"
EMPLOYMENT_INPUT_PATH = "data/raw/ilostat_sectoral_employment.csv"
SAMPLE_SELECTION_PATH = "data/raw/sample_selection.csv"

OUTPUT_PANEL_PATH = "data/processed/sectoral_panel.csv"
OUTPUT_FOOTNOTES_PATH = "data/processed/ama_methodological_footnotes.csv"

AMA_RELEASE_TAG = "UNSD AMA, January 2026 Release"
DENOMINATOR_VAR = "TVA"  # "TVA" (Total Value Added) or "GDP"

EXCLUDED_COUNTRIES = {"SDN", "SSD", "GRL", "CPV"}

AMA_INDICATORS = {
    "Mining, Manufacturing, Utilities (ISIC C-E)": "IVA",
    "Manufacturing (ISIC D)": "MVA",
    "Total Value Added": "TVA",
    "Gross Domestic Product (GDP)": "GDP",
}

MANUAL_ISO3_OVERRIDES = {
    "Bolivia (Plurinational State of)": "BOL",
    "Congo": "COG",
    "Democratic Republic of the Congo": "COD",
    "Iran (Islamic Republic of)": "IRN",
    "Venezuela (Bolivarian Republic of)": "VEN",
    "Viet Nam": "VNM",
    "Syrian Arab Republic": "SYR",
    "Lao People's Democratic Republic": "LAO",
    "Egypt": "EGY",
    "Yemen": "YEM",
    "Russian Federation": "RUS",
    "Tanzania": "TZA",
}


def resolve_iso3(country_name: str) -> str | None:
    if country_name in MANUAL_ISO3_OVERRIDES:
        return MANUAL_ISO3_OVERRIDES[country_name]
    try:
        return pycountry.countries.lookup(country_name).alpha_3
    except LookupError:
        return None


def main() -> None:
    # 1. Load target sample
    sel = pd.read_csv(SAMPLE_SELECTION_PATH, index_col=0)
    sample_countries = set(sel.index[sel["entra"]]) - EXCLUDED_COUNTRIES
    print(f"Target sample: {len(sample_countries)} countries")

    # 2. Reshape UNSD AMA wide table into country-year format
    ama_raw = pd.read_excel(AMA_EXCEL_PATH, sheet_name=0, header=2)
    missing_ind = set(AMA_INDICATORS) - set(ama_raw["IndicatorName"].unique())
    if missing_ind:
        raise SystemExit(f"Missing expected UNSD AMA indicators: {missing_ind}")

    year_cols = [c for c in ama_raw.columns if isinstance(c, (int, float)) and not pd.isna(c)]
    va_panel = (
        ama_raw[ama_raw["IndicatorName"].isin(AMA_INDICATORS)]
        .melt(id_vars=["Country", "IndicatorName"], value_vars=year_cols, var_name="year", value_name="val")
        .assign(
            year=lambda d: d["year"].astype(int),
            var=lambda d: d["IndicatorName"].map(AMA_INDICATORS),
        )
        .pivot_table(index=["Country", "year"], columns="var", values="val", aggfunc="first")
        .reset_index()
        .rename(columns={"Country": "country"})
    )

    # 3. Merge with ILOSTAT employment series
    emp = pd.read_csv(EMPLOYMENT_INPUT_PATH)[["country", "year", "employment_mining", "employment_total"]]
    panel = emp.merge(va_panel, on=["country", "year"], how="left")
    panel["iso3"] = panel["country"].map(resolve_iso3)

    unmapped = sorted(panel.loc[panel["iso3"].isna(), "country"].unique())
    if unmapped:
        raise SystemExit(f"Unmapped country names (add to MANUAL_ISO3_OVERRIDES): {unmapped}")

    panel = panel[panel["iso3"].isin(sample_countries)].copy()

    # 4. Compute sectoral enclave aggregates and quality control flags
    panel["VA_core"] = panel["IVA"] - panel["MVA"]
    panel["VA_rest"] = panel[DENOMINATOR_VAR] - panel["VA_core"]
    panel["L_core"] = panel["employment_mining"]
    panel["L_rest"] = panel["employment_total"] - panel["employment_mining"]
    panel["core_va_share"] = panel["VA_core"] / panel[DENOMINATOR_VAR]
    panel["va_source"] = AMA_RELEASE_TAG
    panel["denominator"] = DENOMINATOR_VAR

    def build_flags(row: pd.Series) -> str:
        if pd.isna(row["VA_core"]) or pd.isna(row["L_core"]):
            return "missing_data"
        flags = []
        if row["VA_core"] <= 0:
            flags.append("VA_core<=0")
        if row["VA_rest"] <= 0:
            flags.append("VA_rest<=0")
        if row["L_rest"] <= 0:
            flags.append("L_rest<=0")
        if row["core_va_share"] < 0.01:
            flags.append("marginal_core_lt_1pct")
        return ";".join(flags)

    panel["flag"] = panel.apply(build_flags, axis=1)

    out_cols = [
        "iso3", "country", "year", "GDP", "TVA", "IVA", "MVA",
        "VA_core", "VA_rest", "employment_mining", "employment_total",
        "L_core", "L_rest", "core_va_share", "denominator", "va_source", "flag",
    ]
    panel = panel[out_cols].sort_values(["iso3", "year"])
    panel.to_csv(OUTPUT_PANEL_PATH, index=False)

    # 5. Export country-specific methodological footnotes from UNSD AMA
    footnotes = pd.read_excel(AMA_EXCEL_PATH, sheet_name=1, header=0)
    footnotes = footnotes[
        footnotes["Country"].isin(set(panel["country"])) & footnotes["Item"].isin(AMA_INDICATORS)
    ].copy()
    fn_year_cols = [c for c in footnotes.columns if isinstance(c, (int, float))]
    footnotes["years_with_note"] = footnotes[fn_year_cols].notna().sum(axis=1)
    footnotes = footnotes[["Country", "Item", "Footnote", "years_with_note"]]
    footnotes.to_csv(OUTPUT_FOOTNOTES_PATH, index=False)

    print(f"Saved {len(panel)} rows ({panel['iso3'].nunique()} countries) to {OUTPUT_PANEL_PATH}")
    print(f"Extracted {len(footnotes)} UNSD AMA methodological footnotes to {OUTPUT_FOOTNOTES_PATH}")


if __name__ == "__main__":
    main()
