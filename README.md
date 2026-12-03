# Cross-Country Macroeconomic, Trade & Fiscal Data Pipelines (1995–2024)

Reproducible Python (`pandas`, `NumPy`, `pycountry`) ETL pipelines designed to ingest, harmonize, and validate longitudinal panels across developing and resource-rich economies.

## Repository Structure

* **`01_trade_concordance_pipeline.py`** — Processes multi-gigabyte bilateral product-country-year trade records (Harvard Growth Lab HS92 6-digit) in memory-efficient chunks (`chunksize=2_000_000`). Maps product concordances across **HS92**, **UNCTAD SITC Rev. 3**, and **UN BEC** classifications, and implements a within-country-year coverage adjustment to correct downward bias caused by unallocated customs codes (HS Chapter 99).
* **`02_fiscal_reconciliation_pipeline.py`** — Reconciles government revenue and extractive tax panels across **IMF WoRLD** and **CEPALSTAT**. Enforces strict economic classification filtering to prevent nested-aggregate double counting, validates historical backward extensions using statistical overlap criteria ($\rho \ge 0.95$, median discrepancy $\le 0.55\%$ of GDP, annual drift $\le 0.10\%$), and outputs dual specifications (excluding vs. including external grants).
* **`03_sectoral_harmonization_pipeline.py`** — Merges primary **UNSD National Accounts Main Aggregates (AMA)** with **ILOSTAT** sectoral employment under ISIC Rev. 3 to isolate extractive and utilities value-added/employment shares using Total Value Added (TVA) valuation. Automatically extracts country-level methodological footnotes for auditability.
* **`04_eci_filtering_pipeline.py`** — Filters Harvard Growth Lab Economic Complexity Index (ECI) series to the harmonized country sample.

## Design Principles

* **Non-Destructive Quality Control:** Anomalies (re-export transit hubs, low customs classification coverage, short fiscal transition years, or institutional perimeter splices) are preserved and tagged via semicolon-delimited diagnostic `flag` columns rather than silently dropped or overwritten.
* **Memory & Type Safety:** Explicit dtype casting (`int16`, `string`, `float64`), zero-padded tariff codes (`.zfill(6)`), and chunked aggregation prevent memory overflow and silent join failures on large international trade files.
