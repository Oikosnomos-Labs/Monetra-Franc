"""Public FRED & World Bank macroeconomic data loaders with strict zero-leakage temporal splits."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import shutil
import subprocess
import urllib.request
import numpy as np


FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
WORLDBANK_NPL_URL = (
    "https://api.worldbank.org/v2/country/{iso3}/indicator/FB.AST.NPER.ZS?format=json&per_page=100"
)


def _fetch_url_text(url: str, timeout: int = 30) -> str:
    """Fetch remote URL text preferring curl HTTP/2 with urllib fallback."""
    text: str | None = None
    if shutil.which("curl") is not None:
        try:
            text = subprocess.check_output(
                ["curl", "-fsSL", "--max-time", str(timeout), url],
                text=True,
            )
        except subprocess.SubprocessError:
            text = None
    if text is None:
        req = urllib.request.Request(url, headers={"User-Agent": "Monetra-Franc/0.1"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8")
    return text


def fetch_fred_series(
    series_id: str,
    timeout: int = 30,
    cache_dir: str | Path | None = None,
) -> dict[str, float]:
    """Download a public FRED CSV series (curl HTTP/2 preferred, urllib fallback)."""
    cache_path = Path(cache_dir) / f"{series_id}.csv" if cache_dir is not None else None
    if cache_path is not None and cache_path.exists():
        text = cache_path.read_text(encoding="utf-8")
    else:
        url = FRED_CSV_URL.format(series_id=series_id)
        text = _fetch_url_text(url, timeout=timeout)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(text, encoding="utf-8")

    out: dict[str, float] = {}
    reader = csv.reader(io.StringIO(text))
    next(reader, None)  # skip header
    for row in reader:
        if len(row) >= 2 and row[1] not in ("", "."):
            try:
                out[row[0]] = float(row[1])
            except ValueError:
                continue
    return out


def fetch_worldbank_npl(
    iso3: str,
    timeout: int = 30,
    cache_dir: str | Path | None = None,
) -> dict[int, float]:
    """Download annual World Bank non-performing loans ratio (FB.AST.NPER.ZS, % of gross loans)."""
    code = iso3.upper()
    cache_path = Path(cache_dir) / f"{code}_npl.json" if cache_dir is not None else None
    if cache_path is not None and cache_path.exists():
        text = cache_path.read_text(encoding="utf-8")
    else:
        url = WORLDBANK_NPL_URL.format(iso3=code)
        text = _fetch_url_text(url, timeout=timeout)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(text, encoding="utf-8")

    payload = json.loads(text)
    rows = payload[1] if isinstance(payload, list) and len(payload) > 1 else []
    out: dict[int, float] = {}
    for row in rows:
        if row.get("value") is not None:
            out[int(row["date"])] = float(row["value"])
    return out


def _quarter_dates(start_year: int = 1991, end_year: int = 2012, end_quarter: int = 4) -> list[str]:
    if end_quarter not in (1, 2, 3, 4):
        raise ValueError(f"end_quarter must be in 1..4, got {end_quarter}")
    months = ("01", "04", "07", "10")
    dates = []
    for yr in range(start_year, end_year + 1):
        max_q = end_quarter if yr == end_year else 4
        for mo in months[:max_q]:
            dates.append(f"{yr}-{mo}-01")
    return dates


def _to_quarterly_array(
    series: dict[str, float],
    dates: list[str],
    allow_missing: bool = False,
) -> np.ndarray:
    """Align weekly, monthly, or quarterly FRED observations onto quarterly start dates."""
    vals: list[float] = []
    for d in dates:
        if d in series:
            vals.append(series[d])
        else:
            yr, mo = int(d[:4]), int(d[5:7])
            q_months = {f"{yr}-{m:02d}" for m in (mo, mo + 1, mo + 2)}
            matches = [v for k, v in series.items() if k[:7] in q_months]
            if not matches:
                if allow_missing:
                    vals.append(float("nan"))
                    continue
                raise KeyError(f"Missing FRED observations for quarter starting {d}")
            vals.append(float(np.mean(matches)))
    return np.asarray(vals, dtype=np.float64)


def _to_annual_array(series: dict[str, float], years: list[int]) -> np.ndarray:
    """Aggregate monthly, weekly, or daily FRED observations into annual means."""
    vals: list[float] = []
    for yr in years:
        prefix = f"{yr}-"
        matches = [v for k, v in series.items() if k.startswith(prefix)]
        if not matches:
            raise KeyError(f"Missing FRED observations for year {yr}")
        vals.append(float(np.mean(matches)))
    return np.asarray(vals, dtype=np.float64)


def _slice_dict(data: dict[str, np.ndarray | list[str]], mask: np.ndarray) -> dict[str, np.ndarray | list[str]]:
    sliced: dict[str, np.ndarray | list[str]] = {}
    for key, val in data.items():
        if isinstance(val, list):
            sliced[key] = [item for item, keep in zip(val, mask) if keep]
        else:
            sliced[key] = val[mask].copy()
    return sliced


def normalize_gfc_panel_zero_leakage(
    dates: list[str],
    drblacbs: np.ndarray,
    drsfrmacbs: np.ndarray,
    fedfunds: np.ndarray,
    walcl: np.ndarray,
    sloos: np.ndarray,
    excsres: np.ndarray,
    split_date: str = "2008-07-01",
) -> dict[str, object]:
    """Normalize a quarterly US FRED panel with STRICT zero-leakage train-only scalers.

    2-Period Strictly Temporal Split:
      - Period 1 (`train`): date < split_date.
      - Period 2 (`test`):  date >= split_date.

    Uses direct physical FRED proportions (zero arbitrary z-score tuning):
      - `s_obs`:    DRBLACBS / 100 (official business-loan delinquency proportion).
      - `z_shock`:  max(DRTSCILM, 0) / 100 (official SLOOS net tightening fraction).
      - `delta_i`:  FEDFUNDS - mean(FEDFUNDS[train]), clipped to [-5.5, 4.0].
      - `v_struct`: normalized WALCL balance-sheet expansion vs train mean (all 0.0 if WALCL unavailable in train).
    """
    drblacbs = np.asarray(drblacbs, dtype=np.float64)
    drsfrmacbs = np.asarray(drsfrmacbs, dtype=np.float64)
    fedfunds = np.asarray(fedfunds, dtype=np.float64)
    walcl = np.asarray(walcl, dtype=np.float64)
    sloos = np.asarray(sloos, dtype=np.float64)
    excsres = np.asarray(excsres, dtype=np.float64)

    train_mask = np.asarray([d < split_date for d in dates], dtype=bool)
    test_mask = ~train_mask
    if not np.any(train_mask) or not np.any(test_mask):
        raise ValueError(f"split_date={split_date!r} must yield non-empty train and test splits.")

    # Compute ALL normalization statistics strictly from Period 1 (train) ONLY
    fed_neutral = float(np.mean(fedfunds[train_mask]))
    valid_walcl_train = train_mask & np.isfinite(walcl)
    if np.any(valid_walcl_train):
        walcl_base = float(np.mean(walcl[valid_walcl_train]))
        walcl_filled = np.where(np.isfinite(walcl), walcl, walcl_base)
        v_struct = np.clip((walcl_filled - walcl_base) / (2.5 * walcl_base), 0.0, 1.0)
    else:
        # Pre-Dec 2002 historical episodes (e.g., US 2001 Dot-Com) carry v_struct = 0.0
        walcl_base = float("nan")
        v_struct = np.zeros_like(drblacbs, dtype=np.float64)

    scalers = {
        "fed_neutral_pct": fed_neutral,
        "walcl_base_musd": walcl_base,
    }

    delta_i = np.clip(fedfunds - fed_neutral, -5.5, 4.0)
    s_obs = np.clip(drblacbs / 100.0, 1e-4, 0.99)
    z_shock = np.clip(np.maximum(sloos, 0.0) / 100.0, 0.0, 1.0)

    full: dict[str, np.ndarray | list[str]] = {
        "dates": list(dates),
        "s_obs": s_obs,
        "delta_i": delta_i,
        "v_struct": v_struct,
        "z_shock": z_shock,
        "drblacbs_pct": drblacbs,
        "drsfrmacbs_pct": drsfrmacbs,
        "fedfunds_pct": fedfunds,
        "walcl_musd": walcl,
        "sloos_tightening_pct": sloos,
        "excess_reserves_musd": excsres,
    }

    return {
        "split_date": split_date,
        "scalers": scalers,
        "train": _slice_dict(full, train_mask),
        "test": _slice_dict(full, test_mask),
        "full": full,
    }


def build_us_fred_panel(
    start_year: int = 1991,
    end_year: int = 2013,
    split_date: str = "2008-07-01",
    end_quarter: int = 4,
    cache_dir: str | Path | None = None,
    timeout: int = 30,
) -> dict[str, object]:
    """Fetch 6 official FRED series and build a zero-leakage 2-period US quarterly crisis panel."""
    dates = _quarter_dates(start_year, end_year, end_quarter=end_quarter)
    drblacbs = _to_quarterly_array(fetch_fred_series("DRBLACBS", timeout=timeout, cache_dir=cache_dir), dates)
    drsfrmacbs = _to_quarterly_array(fetch_fred_series("DRSFRMACBS", timeout=timeout, cache_dir=cache_dir), dates)
    fedfunds = _to_quarterly_array(fetch_fred_series("FEDFUNDS", timeout=timeout, cache_dir=cache_dir), dates)
    walcl = _to_quarterly_array(
        fetch_fred_series("WALCL", timeout=timeout, cache_dir=cache_dir),
        dates,
        allow_missing=True,
    )
    sloos = _to_quarterly_array(fetch_fred_series("DRTSCILM", timeout=timeout, cache_dir=cache_dir), dates)
    excsres = _to_quarterly_array(
        fetch_fred_series("EXCSRESNS", timeout=timeout, cache_dir=cache_dir),
        dates,
        allow_missing=True,
    )

    return normalize_gfc_panel_zero_leakage(
        dates=dates,
        drblacbs=drblacbs,
        drsfrmacbs=drsfrmacbs,
        fedfunds=fedfunds,
        walcl=walcl,
        sloos=sloos,
        excsres=excsres,
        split_date=split_date,
    )


def build_us2008_gfc_panel(
    start_year: int = 1991,
    end_year: int = 2012,
    split_date: str = "2008-07-01",
    cache_dir: str | Path | None = None,
    timeout: int = 30,
) -> dict[str, object]:
    """Backwards-compatible wrapper for the US 2008 GFC zero-leakage panel."""
    return build_us_fred_panel(
        start_year=start_year,
        end_year=end_year,
        split_date=split_date,
        end_quarter=4,
        cache_dir=cache_dir,
        timeout=timeout,
    )


def build_italy_eurozone_panel(
    start_year: int = 2008,
    end_year: int = 2019,
    split_year: int = 2014,
    cache_dir: str | Path | None = None,
    timeout: int = 30,
) -> dict[str, object]:
    """Build annual zero-leakage Italy Eurozone Debt Crisis panel (World Bank NPL + FRED ECB/spreads)."""
    years = list(range(start_year, end_year + 1))
    dates = [f"{yr}-01-01" for yr in years]
    npl_map = fetch_worldbank_npl("ITA", timeout=timeout, cache_dir=cache_dir)
    s_obs = np.clip(np.asarray([npl_map[yr] / 100.0 for yr in years], dtype=np.float64), 1e-4, 0.99)

    ecb_rate = _to_annual_array(fetch_fred_series("ECBMRRFR", timeout=timeout, cache_dir=cache_dir), years)
    ecb_assets = _to_annual_array(fetch_fred_series("ECBASSETSW", timeout=timeout, cache_dir=cache_dir), years)
    it10 = _to_annual_array(fetch_fred_series("IRLTLT01ITM156N", timeout=timeout, cache_dir=cache_dir), years)
    de10 = _to_annual_array(fetch_fred_series("IRLTLT01DEM156N", timeout=timeout, cache_dir=cache_dir), years)

    train_mask = np.asarray([yr < split_year for yr in years], dtype=bool)
    test_mask = ~train_mask
    if not np.any(train_mask) or not np.any(test_mask):
        raise ValueError(f"split_year={split_year} must yield non-empty train and test splits.")

    ecb_neutral = float(np.mean(ecb_rate[train_mask]))
    ecb_assets_base = float(np.mean(ecb_assets[train_mask]))
    delta_i = np.clip(ecb_rate - ecb_neutral, -4.0, 4.0)
    v_struct = np.clip((ecb_assets - ecb_assets_base) / (1.5 * ecb_assets_base), 0.0, 1.0)
    z_shock = np.clip((it10 - de10) / 5.0, 0.0, 1.0)

    full: dict[str, np.ndarray | list[str]] = {
        "dates": dates,
        "s_obs": s_obs,
        "delta_i": delta_i,
        "v_struct": v_struct,
        "z_shock": z_shock,
        "ecb_rate_pct": ecb_rate,
        "ecb_assets_meur": ecb_assets,
        "btp_bund_spread_pct": it10 - de10,
    }
    return {
        "split_date": f"{split_year}-01-01",
        "scalers": {"ecb_neutral_pct": ecb_neutral, "ecb_assets_base_meur": ecb_assets_base},
        "train": _slice_dict(full, train_mask),
        "test": _slice_dict(full, test_mask),
        "full": full,
    }


def build_indonesia_fx_panel(
    start_year: int = 2005,
    end_year: int = 2017,
    split_year: int = 2013,
    cache_dir: str | Path | None = None,
    timeout: int = 30,
) -> dict[str, object]:
    """Build annual zero-leakage Indonesia EM FX crisis panel (World Bank NPL + FRED BI proxy & USD/IDR)."""
    years = list(range(start_year, end_year + 1))
    dates = [f"{yr}-01-01" for yr in years]
    npl_map = fetch_worldbank_npl("IDN", timeout=timeout, cache_dir=cache_dir)
    s_obs = np.clip(np.asarray([npl_map[yr] / 100.0 for yr in years], dtype=np.float64), 1e-4, 0.99)

    id_rate = _to_annual_array(fetch_fred_series("IRSTCI01IDM156N", timeout=timeout, cache_dir=cache_dir), years)
    usdidr = _to_annual_array(fetch_fred_series("CCUSMA02IDM618N", timeout=timeout, cache_dir=cache_dir), years)

    train_mask = np.asarray([yr < split_year for yr in years], dtype=bool)
    test_mask = ~train_mask
    if not np.any(train_mask) or not np.any(test_mask):
        raise ValueError(f"split_year={split_year} must yield non-empty train and test splits.")

    rate_neutral = float(np.mean(id_rate[train_mask]))
    delta_i = np.clip(id_rate - rate_neutral, -5.5, 4.0)
    z_shock = np.zeros(len(years), dtype=np.float64)
    for i in range(1, len(years)):
        z_shock[i] = float(np.clip((usdidr[i] / usdidr[i - 1] - 1.0) / 0.25, 0.0, 1.0))
    v_struct = np.zeros(len(years), dtype=np.float64)

    full: dict[str, np.ndarray | list[str]] = {
        "dates": dates,
        "s_obs": s_obs,
        "delta_i": delta_i,
        "v_struct": v_struct,
        "z_shock": z_shock,
        "id_rate_pct": id_rate,
        "usdidr": usdidr,
    }
    return {
        "split_date": f"{split_year}-01-01",
        "scalers": {"id_rate_neutral_pct": rate_neutral},
        "train": _slice_dict(full, train_mask),
        "test": _slice_dict(full, test_mask),
        "full": full,
    }


GLOBAL_EM_SPECS: dict[str, dict[str, object]] = {
    "IDN": {
        "name": "Indonesia",
        "region": "SE Asia",
        "rate_id": "IRSTCI01IDM156N",
        "fx_id": "CCUSMA02IDM618N",
        "start_year": 2005,
        "end_year": 2025,
        "default_split_year": 2013,
    },
    "IND": {
        "name": "India",
        "region": "South Asia",
        "rate_id": "IRSTCI01INM156N",
        "fx_id": "DEXINUS",
        "start_year": 2011,  # contiguous WB NPL window (avoids 2006-2010 gap)
        "end_year": 2025,
        "default_split_year": 2018,
    },
    "BRA": {
        "name": "Brazil",
        "region": "South America",
        "rate_id": "IRSTCI01BRM156N",
        "fx_id": "DEXBZUS",
        "start_year": 2005,
        "end_year": 2025,
        "default_split_year": 2015,
    },
    "MEX": {
        "name": "Mexico",
        "region": "Latin America",
        "rate_id": "IRSTCI01MXM156N",
        "fx_id": "DEXMXUS",
        "start_year": 2005,
        "end_year": 2025,
        "default_split_year": 2015,
    },
    "CHL": {
        "name": "Chile",
        "region": "South America",
        "rate_id": "IRSTCI01CLM156N",
        "fx_id": "CCUSMA02CLM618N",
        "start_year": 2005,
        "end_year": 2025,
        "default_split_year": 2015,
    },
    "ZAF": {
        "name": "South Africa",
        "region": "Africa",
        "rate_id": "IRSTCI01ZAM156N",
        "fx_id": "DEXSFUS",
        "start_year": 2008,
        "end_year": 2024,
        "default_split_year": 2016,
    },
}


def normalize_em_panel_zero_leakage(
    years: list[int],
    npl_pct: np.ndarray,
    policy_rate: np.ndarray,
    fx_usd: np.ndarray,
    split_year: int | None = None,
    country_code: str = "EM",
) -> dict[str, object]:
    """Normalize an annual emerging-market macro panel with strict zero-leakage scalers.

    - If `split_year` is provided: computes `rate_neutral` exclusively from `year < split_year`
      and returns separate `train` and `test` slices.
    - If `split_year` is None (for country-disjoint training/holdout episodes): computes a
      causal early-window `rate_neutral` from the first `min(5, max(1, N // 3))` observations.
    """
    npl_pct = np.asarray(npl_pct, dtype=np.float64)
    policy_rate = np.asarray(policy_rate, dtype=np.float64)
    fx_usd = np.asarray(fx_usd, dtype=np.float64)
    if not (len(years) == len(npl_pct) == len(policy_rate) == len(fx_usd)):
        raise ValueError("All input arrays must have identical length.")

    if split_year is not None:
        train_mask = np.asarray([yr < split_year for yr in years], dtype=bool)
        test_mask = ~train_mask
        if not np.any(train_mask) or not np.any(test_mask):
            raise ValueError(f"split_year={split_year} must yield non-empty train and test splits.")
        rate_neutral = float(np.mean(policy_rate[train_mask]))
        split_date = f"{split_year}-01-01"
    else:
        n_base = min(5, max(1, len(years) // 3))
        rate_neutral = float(np.mean(policy_rate[:n_base]))
        train_mask = None
        test_mask = None
        split_date = None

    s_obs = np.clip(npl_pct / 100.0, 1e-4, 0.99)
    delta_i = np.clip(policy_rate - rate_neutral, -5.5, 4.0)
    z_shock = np.zeros(len(years), dtype=np.float64)
    for i in range(1, len(years)):
        z_shock[i] = float(np.clip((fx_usd[i] / fx_usd[i - 1] - 1.0) / 0.25, 0.0, 1.0))
    v_struct = np.zeros(len(years), dtype=np.float64)

    dates = [f"{yr}-01-01" for yr in years]
    full: dict[str, np.ndarray | list[str]] = {
        "dates": dates,
        "s_obs": s_obs,
        "delta_i": delta_i,
        "v_struct": v_struct,
        "z_shock": z_shock,
        "npl_pct": npl_pct,
        "policy_rate_pct": policy_rate,
        "fx_usd": fx_usd,
    }

    out: dict[str, object] = {
        "country": country_code.upper(),
        "split_date": split_date,
        "scalers": {"rate_neutral_pct": rate_neutral},
        "full": full,
    }
    if train_mask is not None and test_mask is not None:
        out["train"] = _slice_dict(full, train_mask)
        out["test"] = _slice_dict(full, test_mask)
    return out


def build_em_country_panel(
    iso3: str,
    start_year: int | None = None,
    end_year: int | None = None,
    split_year: int | None = None,
    cache_dir: str | Path | None = None,
    timeout: int = 30,
) -> dict[str, object]:
    """Build an annual zero-leakage Global South panel from World Bank NPL + FRED rates/FX."""
    code = iso3.upper()
    if code not in GLOBAL_EM_SPECS:
        raise KeyError(f"Unsupported ISO3={code!r}. Available: {sorted(GLOBAL_EM_SPECS)}")
    spec = GLOBAL_EM_SPECS[code]
    sy = int(spec["start_year"]) if start_year is None else int(start_year)
    ey = int(spec["end_year"]) if end_year is None else int(end_year)
    years = list(range(sy, ey + 1))

    npl_map = fetch_worldbank_npl(code, timeout=timeout, cache_dir=cache_dir)
    missing = [yr for yr in years if yr not in npl_map]
    if missing:
        raise KeyError(f"Missing World Bank NPL (FB.AST.NPER.ZS) for {code} in years: {missing}")

    npl_pct = np.asarray([npl_map[yr] for yr in years], dtype=np.float64)
    policy_rate = _to_annual_array(
        fetch_fred_series(str(spec["rate_id"]), timeout=timeout, cache_dir=cache_dir),
        years,
    )
    fx_usd = _to_annual_array(
        fetch_fred_series(str(spec["fx_id"]), timeout=timeout, cache_dir=cache_dir),
        years,
    )

    panel = normalize_em_panel_zero_leakage(
        years=years,
        npl_pct=npl_pct,
        policy_rate=policy_rate,
        fx_usd=fx_usd,
        split_year=split_year,
        country_code=code,
    )
    panel["name"] = str(spec["name"])
    panel["region"] = str(spec["region"])
    return panel


def _slice_year_window(full: dict[str, np.ndarray | list[str]], start_year: int, end_year: int) -> dict[str, np.ndarray | list[str]]:
    dates = full["dates"]
    mask = np.asarray([start_year <= int(d[:4]) <= end_year for d in dates], dtype=bool)
    if not np.any(mask):
        raise ValueError(f"No observations inside {start_year}..{end_year}")
    return _slice_dict(full, mask)


def make_sliding_windows(
    full: dict[str, np.ndarray | list[str]],
    window_len: int = 5,
    stride: int = 2,
    country_code: str = "EM",
) -> list[dict[str, object]]:
    """Slice a contiguous country panel into overlapping causal financial-cycle windows."""
    n = len(full["dates"])
    if window_len <= 0 or stride <= 0:
        raise ValueError("window_len and stride must be positive.")
    if n < window_len:
        win = dict(full)
        win["country"] = country_code
        return [win]

    starts = list(range(0, n - window_len + 1, stride))
    last_start = n - window_len
    if starts[-1] != last_start:
        starts.append(last_start)

    windows: list[dict[str, object]] = []
    for st in starts:
        mask = np.zeros(n, dtype=bool)
        mask[st : st + window_len] = True
        sliced: dict[str, object] = _slice_dict(full, mask)
        sliced["country"] = country_code
        windows.append(sliced)
    return windows


def build_global_south_country_disjoint_suite(
    cache_dir: str | Path | None = None,
    timeout: int = 30,
    window_len: int = 5,
    stride: int = 2,
) -> dict[str, object]:
    """Build a strictly country-disjoint 6-economy Global South benchmark suite.

    - TRAIN   (4 economies, 0% overlap with holdout): IND, BRA, MEX, CHL
              (also provides sliding 5-year financial-cycle `train_windows_5y`)
    - HOLDOUT (2 unseen economies): IDN (2013-2017, 2020-2024, full), ZAF (2008-2012, 2019-2023, full)
    """
    train_codes = ("IND", "BRA", "MEX", "CHL")
    holdout_codes = ("IDN", "ZAF")

    train_panels = {
        code: build_em_country_panel(code, split_year=None, cache_dir=cache_dir, timeout=timeout)
        for code in train_codes
    }
    holdout_panels = {
        code: build_em_country_panel(code, split_year=None, cache_dir=cache_dir, timeout=timeout)
        for code in holdout_codes
    }

    train_windows_5y: list[dict[str, object]] = []
    for code in train_codes:
        train_windows_5y.extend(
            make_sliding_windows(
                train_panels[code]["full"],
                window_len=window_len,
                stride=stride,
                country_code=code,
            )
        )

    idn_full = holdout_panels["IDN"]["full"]
    zaf_full = holdout_panels["ZAF"]["full"]
    unseen_windows = {
        "IDN_2013_2017": _slice_year_window(idn_full, 2013, 2017),
        "IDN_2020_2024": _slice_year_window(idn_full, 2020, 2024),
        "ZAF_2008_2012": _slice_year_window(zaf_full, 2008, 2012),
        "ZAF_2019_2023": _slice_year_window(zaf_full, 2019, 2023),
        "IDN_FULL": idn_full,
        "ZAF_FULL": zaf_full,
    }

    return {
        "train_codes": train_codes,
        "holdout_codes": holdout_codes,
        "train_panels": train_panels,
        "train_windows_5y": train_windows_5y,
        "holdout_panels": holdout_panels,
        "unseen_windows": unseen_windows,
    }
