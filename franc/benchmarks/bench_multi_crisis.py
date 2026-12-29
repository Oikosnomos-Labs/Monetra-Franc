"""Multi-Crisis 5-Year Strict Zero-Leakage Benchmark Suite for Monetra Franc (Paper 0).

Evaluates the exact same 12-parameter differentiable ODE across 6 historical 5-year windows
spanning 3 continents (US, Eurozone, Indonesia) with strictly temporal train/test splits:
  1. US 2001 Dot-Com (Greenspan era, v=0)               : Train 1991-Q1..2000-Q2 -> Test 2000-Q3..2005-Q2 (20Q)
  2. US 2008 GFC (Bernanke era, WALCL QE)               : Train 1991-Q1..2008-Q2 -> Test 2008-Q3..2013-Q2 (20Q)
  3. Italy Eurozone Debt Crisis (Region II, 18.06% NPL) : Train 2008..2013       -> Test 2014..2019 (annual)
  4. Indonesia 2013-2017 Taper Tantrum (EM FX)          : Train 2005..2012       -> Test 2013..2017 (annual)
  5. Indonesia 2020-2024 COVID & Tightening (POJK 11)   : Train 2005..2019       -> Test 2020..2024 (annual)
  6. US 2020-2024 COVID+Powell (Fiscal-PPP boundary)    : Train 1991-Q1..2019-Q4 -> Test 2020-Q1..2024-Q4 (20Q)
"""

from __future__ import annotations

import jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from franc import baseline_params, fit_episode, rollout_episode
from franc.data_core import (
    build_indonesia_fx_panel,
    build_italy_eurozone_panel,
    build_us_fred_panel,
)


def _average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    diff = y_pred - y_true
    rmse = float(np.sqrt(np.mean(diff**2)))
    mae = float(np.mean(np.abs(diff)))
    if np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        r_val, rho_val = float("nan"), float("nan")
    else:
        r_val = float(np.corrcoef(y_true, y_pred)[0, 1])
        rho_val = float(np.corrcoef(_average_ranks(y_true), _average_ranks(y_pred))[0, 1])
    return {"r": r_val, "rho": rho_val, "rmse": rmse, "mae": mae}


def _eval_episode(
    name: str,
    panel: dict[str, object],
    init_params,
    dt_step: float,
    counterfactual_mode: str,
    steps: int = 800,
    lr: float = 3e-2,
    anchor_weight: float = 1e-4,
    note: str = "",
) -> dict[str, object]:
    train = panel["train"]
    test = panel["test"]

    tr_s = jnp.asarray(train["s_obs"])
    tr_di = jnp.asarray(train["delta_i"])
    tr_v = jnp.asarray(train["v_struct"])
    tr_z = jnp.asarray(train["z_shock"])

    te_s = jnp.asarray(test["s_obs"])
    te_di = jnp.asarray(test["delta_i"])
    te_v = jnp.asarray(test["v_struct"])
    te_z = jnp.asarray(test["z_shock"])

    zs_pred = np.asarray(rollout_episode(init_params, te_s[0], te_di, te_v, te_z, dt_step=dt_step))
    m_zs = _metrics(np.asarray(te_s), zs_pred)

    fitted, _ = fit_episode(
        tr_s,
        tr_di,
        tr_v,
        tr_z,
        init_params=init_params,
        dt_step=dt_step,
        steps=steps,
        lr=lr,
        anchor_weight=anchor_weight,
    )
    te_pred = np.asarray(rollout_episode(fitted, te_s[0], te_di, te_v, te_z, dt_step=dt_step))
    m_te = _metrics(np.asarray(te_s), te_pred)

    if counterfactual_mode == "no_v":
        cf_pred = np.asarray(rollout_episode(fitted, te_s[0], te_di, jnp.zeros_like(te_v), te_z, dt_step=dt_step))
        cf_label = f"v=0: {cf_pred[-1]:.4f} vs {te_pred[-1]:.4f}"
    else:
        cf_pred = np.asarray(
            rollout_episode(fitted, te_s[0], jnp.zeros_like(te_di), jnp.zeros_like(te_v), te_z, dt_step=dt_step)
        )
        cf_label = f"di=0: {cf_pred[-1]:.4f} vs {te_pred[-1]:.4f}"

    split_txt = f"{test['dates'][0][:7]}..{test['dates'][-1][:7]}"
    print(
        f"\n[{name}] {split_txt} | n_train={len(train['dates'])}, n_test={len(test['dates'])}\n"
        f"  Zero-Shot TEST : r={m_zs['r']:+.3f} | rho={m_zs['rho']:+.3f} | RMSE={m_zs['rmse']:.4f}\n"
        f"  Frozen    TEST : r={m_te['r']:+.3f} | rho={m_te['rho']:+.3f} | RMSE={m_te['rmse']:.4f} | MAE={m_te['mae']:.4f}\n"
        f"  Peak obs={float(jnp.max(te_s)):.4f} vs pred={float(np.max(te_pred)):.4f} | Counterfactual ({cf_label})"
    )
    if note:
        print(f"  Note           : {note}")

    return {
        "name": name,
        "split": split_txt,
        "zs_r": m_zs["r"],
        "zs_rmse": m_zs["rmse"],
        "r": m_te["r"],
        "rho": m_te["rho"],
        "rmse": m_te["rmse"],
        "cf": cf_label,
    }


def main() -> None:
    print("=== Monetra Franc | Multi-Crisis 5-Year Strict Zero-Leakage Suite ===")
    print(f"JAX: {jax.__version__} | Devices: {jax.devices()}")

    p0 = baseline_params()
    us_init = p0._replace(tau_d=jnp.asarray(0.08), tau_e=jnp.asarray(0.02), s_crit=jnp.asarray(0.28))
    eu_init = p0._replace(
        alpha0=jnp.asarray(0.008),
        delta_zH=jnp.asarray(0.04),
        beta=jnp.asarray(0.30),
        rho0_base=jnp.asarray(0.65),
        tau_d=jnp.asarray(0.06),
        tau_e=jnp.asarray(0.12),
        s_crit=jnp.asarray(0.35),
        eps=jnp.asarray(0.03),
    )
    em_init = p0._replace(delta_zH=jnp.asarray(0.015))

    cache_fred = "data/fred_cache"
    cache_wb = "data/wb_cache"

    results = [
        _eval_episode(
            "US 2001 Dot-Com (5y)",
            build_us_fred_panel(1991, 2005, split_date="2000-07-01", end_quarter=2, cache_dir=cache_fred),
            us_init,
            dt_step=0.25,
            counterfactual_mode="passive_rate",
            steps=800,
            anchor_weight=1e-5,
        ),
        _eval_episode(
            "US 2008 GFC (5y)",
            build_us_fred_panel(1991, 2013, split_date="2008-07-01", end_quarter=2, cache_dir=cache_fred),
            us_init,
            dt_step=0.25,
            counterfactual_mode="no_v",
            steps=1000,
            anchor_weight=1e-5,
        ),
        _eval_episode(
            "Italy Eurozone (5y)",
            build_italy_eurozone_panel(2008, 2019, split_year=2014, cache_dir=cache_fred),
            eu_init,
            dt_step=1.0,
            counterfactual_mode="no_v",
            steps=600,
            note="Region II NPL peak 18.06% (2015); tests ECB QE (ECBASSETSW) vs v=0 trap.",
        ),
        _eval_episode(
            "Indonesia 2013-17 (5y)",
            build_indonesia_fx_panel(2005, 2017, split_year=2013, cache_dir=cache_wb),
            em_init,
            dt_step=1.0,
            counterfactual_mode="passive_rate",
            steps=600,
            note="EM FX Taper Tantrum driven by USD/IDR depreciation.",
        ),
        _eval_episode(
            "Indonesia 2020-24 (5y)",
            build_indonesia_fx_panel(2005, 2024, split_year=2020, cache_dir=cache_wb),
            em_init,
            dt_step=1.0,
            counterfactual_mode="passive_rate",
            steps=600,
            note="Caveat: headline WB NPL reflects OJK POJK 11/2020 forbearance (LaR peaked >22%).",
        ),
        _eval_episode(
            "US 2020-24 COVID [Diag]",
            build_us_fred_panel(1991, 2024, split_date="2020-01-01", end_quarter=4, cache_dir=cache_fred),
            us_init,
            dt_step=0.25,
            counterfactual_mode="no_v",
            steps=800,
            anchor_weight=1e-5,
            note="Boundary diagnostic: CARES Act/PPP fiscal transfers masked corporate delinquency (peak 1.30%).",
        ),
    ]

    print("\n=== SUMMARY TABLE (STRICT ZERO-LEAKAGE 5-YEAR OUT-OF-SAMPLE) ===")
    print(f"{'Episode':24s} | {'Test Split':16s} | {'ZS r':>6s} | {'Test r':>6s} | {'rho':>6s} | {'RMSE':>6s} | Counterfactual")
    print("-" * 108)
    for r in results:
        print(
            f"{r['name']:24s} | {r['split']:16s} | {r['zs_r']:+6.3f} | {r['r']:+6.3f} | "
            f"{r['rho']:+6.3f} | {r['rmse']:6.4f} | {r['cf']}"
        )


if __name__ == "__main__":
    main()
