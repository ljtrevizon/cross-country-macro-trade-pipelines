"""
Cross-Country Fiscal & Resource Revenue Harmonization Pipeline (1995–2024).

Reconciles longitudinal government finance series from IMF WoRLD (2026 release)
and CEPALSTAT for resource-rich and developing economies. Produces two panel
specifications:
  1. Central specification excluding external grants (fiscal_panel.csv)
  2. Robustness specification including external grants (fiscal_panel_with_grants.csv)

Methodological Rules:
- Economic Classification Filtering: Filters CEPALSTAT non-renewable resource
  revenues strictly to corporate/income taxes on extractive industries to match
  IMF WoRLD G111_EXIND, avoiding double-counting across nested fiscal aggregates.
- Source Assignment Integrity: Adopts CEPALSTAT for extractive income taxes only
  when full temporal coverage is available for a given country, preventing
  within-series institutional perimeter breaks.
- Statistical Overlap Validation: Extends historical IMF WoRLD series backward
  using CEPALSTAT central government records only when overlap correlation >= 0.95,
  median difference <= 0.55% of GDP, and annual drift <= 0.10% of GDP.
"""

import numpy as np
import pandas as pd
import pycountry

# File paths
WORLD_RAW_PATH = "data/raw/world_data.csv"
CEPAL_RNR_PATH = "data/raw/cepal_non_renewable_revenues.xlsx"
CEPAL_GOV_PATH = "data/raw/cepal_government_operations.xlsx"
SAMPLE_SELECTION_PATH = "data/raw/sample_selection.csv"

OUTPUT_CENTRAL_PATH = "data/processed/fiscal_panel.csv"
OUTPUT_GRANTS_PATH = "data/processed/fiscal_panel_with_grants.csv"

EXCLUDED_COUNTRIES = {"SDN", "SSD", "GRL", "CPV"}
VARIABLES = [
    "Revenue", "Taxes", "TaxIncCRes", "NonTaxRes",
    "SocialCon", "Grants", "OtherNonTax", "OtherRevenue",
]

CEPAL_INCOME_TAX_CLASS = "Impuestos sobre la renta, las utilidades y las ganancias de capital"
CEPAL_BROAD_TAX_CLASS = "Ingresos tributarios"

VEN_CUTOFF_YEAR = 2007
VEN_CEPAL_NAME = "Venezuela (República Bolivariana de)"
QAT_SHORT_FISCAL_YEAR = 2015  # 9-month fiscal transition year

CEPAL_COUNTRY_MAP = {
    "Argentina": "ARG",
    "Bolivia (Estado Plurinacional de)": "BOL",
    "Brasil": "BRA",
    "Chile": "CHL",
    "Colombia": "COL",
    "Ecuador": "ECU",
    "Guatemala": "GTM",
    "Jamaica": "JAM",
    "México": "MEX",
    "Nicaragua": "NIC",
    "Perú": "PER",
    "República Dominicana": "DOM",
    "Trinidad y Tabago": "TTO",
}

CEPAL_GOV_COUNTRY_MAP = {
    **CEPAL_COUNTRY_MAP,
    "Guyana": "GUY",
    "Suriname": "SUR",
    VEN_CEPAL_NAME: "VEN",
}

WORLD_SERIES_MAP = {
    "G1_POGDP_PT_R.POGDP_PT": "Revenue",
    "G11_POGDP_PT_R.POGDP_PT": "Taxes",
    "G111_EXIND_POGDP_PT_R.POGDP_PT": "TaxIncCRes",
    "NONTAXRES_POGDP_PT_R.POGDP_PT": "NonTaxRes",
    "G121_POGDP_PT_R.POGDP_PT": "SocialCon",
    "G13_POGDP_PT_R.POGDP_PT": "Grants",
    "NONTAXOTH_POGDP_PT_R.POGDP_PT": "OtherNonTax",
    "G14_POGDP_PT_R.POGDP_PT": "OtherRevenue",
}

# Overlap validation thresholds for backward series extension
EXTEND_CANDIDATES = {
    "BOL": "Gobierno central",
    "SUR": "Gobierno central",
    "JAM": "Gobierno central",
}
MIN_OVERLAP_CORR = 0.95
MAX_MEDIAN_DIFF_GDP = 0.55
MAX_ANNUAL_DRIFT_GDP = 0.10


def iso3_to_name(iso: str) -> str:
    country = pycountry.countries.get(alpha_3=iso)
    return country.name if country else iso


def assign_extractive_tax_source(df: pd.DataFrame, cepal_eligible: set[str]) -> pd.DataFrame:
    use_cepal = df["iso3"].isin(cepal_eligible) & df["TaxIncCRes_cepal"].notna()
    df["TaxIncCRes"] = np.where(use_cepal, df["TaxIncCRes_cepal"], df["TaxIncCRes_world"])
    df["source_taxincres"] = np.where(
        use_cepal, "CEPALSTAT", np.where(df["TaxIncCRes"].notna(), "WoRLD", "")
    )
    return df


def main() -> None:
    # 1. Load target country sample
    sel = pd.read_csv(SAMPLE_SELECTION_PATH, index_col=0)
    sample_countries = set(sel.index[sel["entra"]]) - EXCLUDED_COUNTRIES
    print(f"Target sample: {len(sample_countries)} countries")

    # 2. Reshape IMF WoRLD wide extract to country-year panel
    raw_world = pd.read_csv(WORLD_RAW_PATH, dtype=str)
    raw_world["iso3"] = raw_world["SERIES_CODE"].str[:3]
    raw_world["series"] = raw_world["SERIES_CODE"].str[4:].str.rsplit(".", n=1).str[0]
    raw_world = raw_world[raw_world["series"].isin(WORLD_SERIES_MAP)]

    missing_series = set(WORLD_SERIES_MAP) - set(raw_world["series"])
    if missing_series:
        raise SystemExit(f"Missing required IMF WoRLD series: {sorted(missing_series)}")

    year_cols = [c for c in raw_world.columns if c.isdigit()]
    world_panel = (
        raw_world.melt(id_vars=["iso3", "series"], value_vars=year_cols, var_name="year", value_name="val")
        .assign(
            year=lambda d: d["year"].astype(int),
            val=lambda d: pd.to_numeric(d["val"], errors="coerce"),
            var=lambda d: d["series"].map(WORLD_SERIES_MAP),
        )
        .pivot_table(index=["iso3", "year"], columns="var", values="val")
        .reset_index()
    )
    world_panel = world_panel[world_panel["year"].between(1995, 2024)].copy()
    world_panel["country"] = world_panel["iso3"].map(iso3_to_name)

    panel = world_panel[world_panel["iso3"].isin(sample_countries)].copy()

    # 3. Integrate CEPALSTAT extractive corporate income taxes
    cepal_rnr = pd.read_excel(CEPAL_RNR_PATH, sheet_name="datos")
    econ_col = next(c for c in cepal_rnr.columns if c.startswith("Clasificación económica"))
    if CEPAL_INCOME_TAX_CLASS not in set(cepal_rnr[econ_col].dropna()):
        raise SystemExit(f"Required classification '{CEPAL_INCOME_TAX_CLASS}' not found in CEPALSTAT file.")

    income_tax = cepal_rnr[cepal_rnr[econ_col] == CEPAL_INCOME_TAX_CLASS].copy()
    income_tax["iso3"] = income_tax["País__ESTANDAR"].map(CEPAL_COUNTRY_MAP)
    income_tax = income_tax.dropna(subset=["iso3"])

    cepal_tax = (
        income_tax.groupby(["iso3", "Años__ESTANDAR"])["value"]
        .sum()
        .rename("TaxIncCRes_cepal")
        .reset_index()
        .rename(columns={"Años__ESTANDAR": "year"})
    )
    cepal_tax["year"] = cepal_tax["year"].astype(int)

    panel = panel.merge(cepal_tax, on=["iso3", "year"], how="left")
    calculable = panel["Revenue"].notna() & panel["Taxes"].notna()

    coverage = (
        panel[calculable]
        .groupby("iso3")
        .agg(
            calculable_years=("year", "size"),
            cepal_years=("TaxIncCRes_cepal", "count"),
            world_years=("TaxIncCRes", "count"),
        )
    )
    cepal_eligible = set(coverage.index[coverage["calculable_years"] == coverage["cepal_years"]])
    panel["TaxIncCRes_world"] = panel["TaxIncCRes"]
    panel = assign_extractive_tax_source(panel, cepal_eligible)

    # 4. Backward extension of Revenue and Taxes via statistical overlap checks
    gov_ops = pd.read_excel(CEPAL_GOV_PATH, sheet_name="datos")
    gov_ops["iso3"] = gov_ops["País__ESTANDAR"].map(CEPAL_GOV_COUNTRY_MAP)
    gov_ops = gov_ops.dropna(subset=["iso3"]).rename(
        columns={
            "Años__ESTANDAR": "year",
            "Cobertura institucional__OpGobierno": "coverage",
            "Clasificación económica Operaciones del gobierno": "category",
        }
    )
    gov_ops = (
        gov_ops.pivot_table(index=["iso3", "year", "coverage"], columns="category", values="value", aggfunc="first")
        .reset_index()
        .rename(
            columns={
                "Ingreso total y donaciones": "Revenue_cepal",
                "Ingresos tributarios": "Taxes_cepal",
                "Donaciones externas": "Grants_cepal",
            }
        )
    )
    gov_ops["year"] = gov_ops["year"].astype(int)

    panel["source"] = "WoRLD"
    extensions = []

    for iso, gov_level in EXTEND_CANDIDATES.items():
        candidate = gov_ops[(gov_ops["iso3"] == iso) & (gov_ops["coverage"] == gov_level)]
        current = panel.loc[panel["iso3"] == iso, ["year", "Revenue", "Taxes"]]
        overlap = candidate.merge(current, on="year").dropna(subset=["Revenue"])

        if len(overlap) < 5:
            continue

        diff = overlap["Revenue_cepal"] - overlap["Revenue"]
        corr_rev = overlap["Revenue_cepal"].corr(overlap["Revenue"])
        corr_tax = overlap["Taxes_cepal"].corr(overlap["Taxes"])
        drift = np.polyfit(overlap["year"], diff, 1)[0]

        is_valid = (
            min(corr_rev, corr_tax) >= MIN_OVERLAP_CORR
            and abs(diff.median()) <= MAX_MEDIAN_DIFF_GDP
            and abs(drift) <= MAX_ANNUAL_DRIFT_GDP
        )
        print(
            f"  {iso} ({gov_level}): overlap={len(overlap)} | corr_rev={corr_rev:.4f} "
            f"corr_tax={corr_tax:.4f} | median_diff={diff.median():+.3f} | "
            f"drift={drift:+.3f}/yr -> {'EXTENDED' if is_valid else 'REJECTED'}"
        )
        if not is_valid:
            continue

        first_world_year = current.dropna(subset=["Revenue"])["year"].min()
        backfill = candidate[(candidate["year"] < first_world_year) & (candidate["year"] >= 1995)].copy()
        backfill["iso3"] = iso
        extensions.append(backfill[["iso3", "year", "Revenue_cepal", "Taxes_cepal", "Grants_cepal"]])

    if extensions:
        ext_df = pd.concat(extensions).rename(
            columns={"Revenue_cepal": "Revenue", "Taxes_cepal": "Taxes", "Grants_cepal": "Grants"}
        )
        ext_df["country"] = ext_df["iso3"].map(panel.drop_duplicates("iso3").set_index("iso3")["country"])
        ext_df["source"] = "CEPALSTAT"
        panel = pd.concat([panel, ext_df], ignore_index=True)
        panel = panel.drop(columns=["TaxIncCRes_cepal"]).merge(cepal_tax, on=["iso3", "year"], how="left")
        panel = assign_extractive_tax_source(panel, cepal_eligible)

    # 5. Venezuela central government series splicing (1995–2006)
    ven_cg = (
        gov_ops[(gov_ops["iso3"] == "VEN") & (gov_ops["coverage"] == "Gobierno central")]
        .set_index("year")[["Revenue_cepal", "Taxes_cepal", "Grants_cepal"]]
        .rename(
            columns={
                "Revenue_cepal": "Revenue_cepal_cg",
                "Taxes_cepal": "Taxes_cepal_cg",
                "Grants_cepal": "Grants_cepal_cg",
            }
        )
    )
    broad_ven = cepal_rnr[(cepal_rnr["País__ESTANDAR"] == VEN_CEPAL_NAME) & (cepal_rnr[econ_col] == CEPAL_BROAD_TAX_CLASS)]
    ven_cg["TaxExtr_cepal"] = broad_ven.groupby("Años__ESTANDAR")["value"].sum()
    ven_cg = ven_cg.loc[1995:].reset_index()
    ven_cg["iso3"] = "VEN"

    missing_ven_years = set(ven_cg["year"][ven_cg["year"] < VEN_CUTOFF_YEAR]) - set(
        panel.loc[panel["iso3"] == "VEN", "year"]
    )
    if missing_ven_years:
        panel = pd.concat(
            [panel, pd.DataFrame({"iso3": "VEN", "year": sorted(missing_ven_years)})],
            ignore_index=True,
        )
        panel["country"] = panel.groupby("iso3")["country"].transform("first")

    panel = panel.merge(ven_cg, on=["iso3", "year"], how="left")
    is_ven_early = (panel["iso3"] == "VEN") & (panel["year"] < VEN_CUTOFF_YEAR)

    panel.loc[is_ven_early, "Revenue"] = panel.loc[is_ven_early, "Revenue_cepal_cg"]
    panel.loc[is_ven_early, "Taxes"] = panel.loc[is_ven_early, "Taxes_cepal_cg"]
    panel.loc[is_ven_early, "TaxIncCRes"] = panel.loc[is_ven_early, "TaxExtr_cepal"]
    panel.loc[is_ven_early, "Grants"] = panel.loc[is_ven_early, "Grants_cepal_cg"]
    panel.loc[is_ven_early, "source_taxincres"] = np.where(
        panel.loc[is_ven_early, "TaxExtr_cepal"].notna(), "CEPALSTAT_broad", ""
    )
    panel.loc[is_ven_early, "source"] = "CEPALSTAT"

    # 6. Provenance metadata and non-destructive diagnostic flags
    calculable = panel["Revenue"].notna() & panel["Taxes"].notna()
    panel["estimation_method"] = np.where(
        ~calculable, "missing", np.where(panel["TaxIncCRes"].notna(), "direct", "imputed_threshold")
    )
    panel["grants_reported"] = panel["Grants"].notna()

    def build_flags(row: pd.Series) -> str:
        flags = []
        if row["estimation_method"] == "missing":
            flags.append("missing")
        if row["iso3"] == "VEN":
            flags.append("source_splice")
        if row["source_taxincres"] == "CEPALSTAT_broad":
            flags.append("broad_tax_concept")
        if row["iso3"] == "QAT" and row["year"] == QAT_SHORT_FISCAL_YEAR:
            flags.append("short_fiscal_year_9m")
        if row["source"] == "CEPALSTAT" and pd.isna(row["Grants"]):
            flags.append("grants_inseparable")
        if pd.notna(row["Taxes"]) and pd.notna(row["Revenue"]) and row["Taxes"] > row["Revenue"]:
            flags.append("taxes_gt_revenue")
        return ";".join(flags)

    panel["flag"] = panel.apply(build_flags, axis=1)

    base_cols = (
        ["iso3", "country", "year"]
        + VARIABLES
        + [
            "TaxIncCRes_world", "TaxIncCRes_cepal", "source_taxincres", "source",
            "Revenue_cepal_cg", "Taxes_cepal_cg", "TaxExtr_cepal",
            "grants_reported", "estimation_method", "tax_revenue_ratio", "flag",
        ]
    )

    # Robustness specification (including grants)
    with_grants = panel.copy()
    with_grants["tax_revenue_ratio"] = with_grants["Taxes"] / with_grants["Revenue"]
    with_grants = with_grants[[c for c in base_cols if c in with_grants.columns]].sort_values(["iso3", "year"])
    with_grants.to_csv(OUTPUT_GRANTS_PATH, index=False)

    # Central specification (excluding grants)
    no_grants = panel.copy()
    no_grants["Revenue_with_grants"] = no_grants["Revenue"]
    no_grants["Revenue"] = no_grants["Revenue"] - no_grants["Grants"].fillna(0.0)
    no_grants["tax_revenue_ratio"] = no_grants["Taxes"] / no_grants["Revenue"]
    invalid_ratio = no_grants["Taxes"] > no_grants["Revenue"]
    no_grants.loc[invalid_ratio, "flag"] = (
        no_grants.loc[invalid_ratio, "flag"] + ";taxes_gt_revenue_excl_grants"
    ).str.strip(";")
    no_grants = no_grants[[c for c in base_cols + ["Revenue_with_grants"] if c in no_grants.columns]]
    no_grants.sort_values(["iso3", "year"]).to_csv(OUTPUT_CENTRAL_PATH, index=False)

    print(f"Saved {len(panel)} country-year rows across {panel['iso3'].nunique()} countries.")


if __name__ == "__main__":
    main()
