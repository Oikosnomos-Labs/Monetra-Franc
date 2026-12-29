"""Public macroeconomic and financial crisis data loaders."""

from franc.data_core.fred_loader import (
    GLOBAL_EM_SPECS,
    fetch_fred_series,
    fetch_worldbank_npl,
    normalize_gfc_panel_zero_leakage,
    normalize_em_panel_zero_leakage,
    build_us_fred_panel,
    build_us2008_gfc_panel,
    build_italy_eurozone_panel,
    build_indonesia_fx_panel,
    build_em_country_panel,
    make_sliding_windows,
    build_global_south_country_disjoint_suite,
)

__all__ = [
    "GLOBAL_EM_SPECS",
    "fetch_fred_series",
    "fetch_worldbank_npl",
    "normalize_gfc_panel_zero_leakage",
    "normalize_em_panel_zero_leakage",
    "build_us_fred_panel",
    "build_us2008_gfc_panel",
    "build_italy_eurozone_panel",
    "build_indonesia_fx_panel",
    "build_em_country_panel",
    "make_sliding_windows",
    "build_global_south_country_disjoint_suite",
]
