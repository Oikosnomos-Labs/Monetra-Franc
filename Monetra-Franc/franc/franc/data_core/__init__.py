"""Public macroeconomic and financial crisis data loaders."""

from franc.data_core.fred_loader import (
    fetch_fred_series,
    fetch_worldbank_npl,
    normalize_gfc_panel_zero_leakage,
    build_us_fred_panel,
    build_us2008_gfc_panel,
    build_italy_eurozone_panel,
    build_indonesia_fx_panel,
)

__all__ = [
    "fetch_fred_series",
    "fetch_worldbank_npl",
    "normalize_gfc_panel_zero_leakage",
    "build_us_fred_panel",
    "build_us2008_gfc_panel",
    "build_italy_eurozone_panel",
    "build_indonesia_fx_panel",
]
