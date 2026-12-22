"""Public FRED macroeconomic data loader with strict zero-leakage 2-period GFC split."""

from __future__ import annotations

import csv
import io
from pathlib import Path
import shutil
import subprocess
import urllib.request
import numpy as np


FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"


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


def _quarter_dates(start_year: int = 1991, end_year: int = 2012) -> list[str]:
    dates = []
    for yr in range(start_year, end_year + 1):
        for mo in ("01", "04", "07", "10"):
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
    """Normalize a 2008 US GFC quarterly panel with STRICT zero-leakage train-only scalers.

    2-Period Strictly Temporal Split:
      - Period 1 (`train`): date < split_date (default 1991-Q1..2008-Q2, Pre-Lehman incl. 1991 & 2001 cycles).
      - Period 2 (`test`):  date >= split_date (default 2008-Q3..2012-Q4, Post-Lehman bloody period).

    Uses direct physical FRED proportions (zero arbitrary z-score tuning):
      - `s_obs`:    DRBLACBS / 100 (official business-loan delinquency proportion).
      - `z_shock`:  max(DRTSCILM, 0) / 100 (official SLOOS net tightening fraction).
      - `delta_i`:  FEDFUNDS - mean(FEDFUNDS[train]).
      - `v_struct`: normalized WALCL balance-sheet expansion vs pre-Lehman mean (0.0 before Dec 2002).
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

    # Compute ALL normalization statistics strictly from Period 1 (Pre-Lehman) ONLY
    fed_neutral = float(np.mean(fedfunds[train_mask]))
    valid_walcl_train = train_mask & np.isfinite(walcl)
    if not np.any(valid_walcl_train):
        raise ValueError("Training split must contain at least one finite WALCL observation.")
    walcl_base = float(np.mean(walcl[valid_walcl_train]))
    walcl_filled = np.where(np.isfinite(walcl), walcl, walcl_base)

    scalers = {
        "fed_neutral_pct": fed_neutral,
        "walcl_base_musd": walcl_base,
    }

    delta_i = np.clip(fedfunds - fed_neutral, -5.5, 2.5)
    s_obs = np.clip(drblacbs / 100.0, 1e-4, 0.99)
    z_shock = np.clip(np.maximum(sloos, 0.0) / 100.0, 0.0, 1.0)
    v_struct = np.clip((walcl_filled - walcl_base) / (2.5 * walcl_base), 0.0, 1.0)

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


def build_us2008_gfc_panel(
    start_year: int = 1991,
    end_year: int = 2012,
    split_date: str = "2008-07-01",
    cache_dir: str | Path | None = None,
    timeout: int = 30,
) -> dict[str, object]:
    """Fetch 6 official FRED series and build a zero-leakage 2-period US 2008 GFC benchmark.

    Defaults to 1991-Q1..2008-Q2 (70 quarters including the 1991 & 2001 Dot-Com business cycles)
    as the Pre-Lehman training split, and 2008-Q3..2012-Q4 (18 quarters) as the frozen test split.
    WALCL begins in December 2002, so pre-2002 quarters carry v_struct = 0.0.
    """
    dates = _quarter_dates(start_year, end_year)
    drblacbs = _to_quarterly_array(fetch_fred_series("DRBLACBS", timeout=timeout, cache_dir=cache_dir), dates)
    drsfrmacbs = _to_quarterly_array(fetch_fred_series("DRSFRMACBS", timeout=timeout, cache_dir=cache_dir), dates)
    fedfunds = _to_quarterly_array(fetch_fred_series("FEDFUNDS", timeout=timeout, cache_dir=cache_dir), dates)
    walcl = _to_quarterly_array(
        fetch_fred_series("WALCL", timeout=timeout, cache_dir=cache_dir),
        dates,
        allow_missing=True,
    )
    sloos = _to_quarterly_array(fetch_fred_series("DRTSCILM", timeout=timeout, cache_dir=cache_dir), dates)
    excsres = _to_quarterly_array(fetch_fred_series("EXCSRESNS", timeout=timeout, cache_dir=cache_dir), dates)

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
