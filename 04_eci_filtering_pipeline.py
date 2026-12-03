"""
Economic Complexity Index (ECI) Sample Filtering Pipeline.

Filters Harvard Growth Lab ECI rankings (HS92 classification) to the target
cross-country sample while enforcing explicit territorial and data-quality
exclusions.
"""

import pandas as pd

SAMPLE_SELECTION_PATH = "data/raw/sample_selection.csv"
ECI_RANKINGS_PATH = "data/raw/growth_proj_eci_rankings.csv"
OUTPUT_PATH = "data/processed/eci_panel.csv"

EXCLUDED_COUNTRIES = {"SDN", "SSD", "GRL", "CPV"}


def main() -> None:
    sel = pd.read_csv(SAMPLE_SELECTION_PATH, index_col=0)
    sample_countries = set(sel.index[sel["entra"]]) - EXCLUDED_COUNTRIES

    df = pd.read_csv(ECI_RANKINGS_PATH)
    filtered = (
        df[df["country_iso3_code"].isin(sample_countries)][["country_iso3_code", "year", "eci_hs92"]]
        .rename(columns={"country_iso3_code": "iso3"})
        .sort_values(["iso3", "year"])
    )

    filtered.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(filtered)} ECI observations across {filtered['iso3'].nunique()} countries to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
