"""Strict Zero-Leakage 2-Period US 2008 GFC Benchmark (Bernanke Era).

Split protocol (analogous to homology/complex-disjoint evaluation):
  - Period 1 (TRAIN — Pre-Lehman, incl. 1991 & 2001 Dot-Com cycles): 1991-Q1 .. 2008-Q2 (70 quarters)
  - Period 2 (TEST  — Post-Lehman bloody freeze & recovery):         2008-Q3 .. 2012-Q4 (18 quarters)
Direct physical FRED proportions (zero arbitrary z-score tuning):
  - s_obs = DRBLACBS / 100 | z_shock = max(DRTSCILM, 0) / 100 | v_struct = WALCL expansion (0 pre-Dec 2002)
All scalers (fed_neutral, walcl_base) and Optax parameters are fit STRICTLY on Period 1, then frozen on Period 2.
"""

from __future__ import annotations

import jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from franc import baseline_params, compare_actual_vs_no_structural, fit_episode, rollout_episode
from franc.data_core import build_us2008_gfc_panel
from franc.physics import connectivity


def _average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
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


def main() -> None:
    print("=== Monetra Franc | Strict Zero-Leakage US 2008 GFC Benchmark (Bernanke Era) ===")
    data = build_us2008_gfc_panel(
        start_year=1991,
        end_year=2012,
        split_date="2008-07-01",
        cache_dir="data/fred_cache",
    )
    train = data["train"]
    test = data["test"]
    scalers = data["scalers"]

    tr_dates, te_dates = train["dates"], test["dates"]
    print(
        f"[SPLIT] Strictly Temporal Zero-Leakage:\n"
        f"        TRAIN (Pre-Lehman) : {tr_dates[0]} .. {tr_dates[-1]} ({len(tr_dates)} quarters)\n"
        f"        TEST  (Post-Lehman): {te_dates[0]} .. {te_dates[-1]} ({len(te_dates)} quarters)"
    )
    print(f"[SCALERS — Train-Only] { {k: round(v, 4) for k, v in scalers.items()} }")

    tr_s = jnp.asarray(train["s_obs"])
    tr_di = jnp.asarray(train["delta_i"])
    tr_v = jnp.asarray(train["v_struct"])
    tr_z = jnp.asarray(train["z_shock"])

    te_s = jnp.asarray(test["s_obs"])
    te_di = jnp.asarray(test["delta_i"])
    te_v = jnp.asarray(test["v_struct"])
    te_z = jnp.asarray(test["z_shock"])

    # US is reserve-currency issuer -> initialize with small FX channel tau_e < tau_d
    p0 = baseline_params()
    us_init = p0._replace(tau_d=jnp.asarray(0.08), tau_e=jnp.asarray(0.02), s_crit=jnp.asarray(0.28))

    # 1. Zero-shot uncalibrated check on unseen Period 2
    te_pred_zs = np.asarray(rollout_episode(us_init, te_s[0], te_di, te_v, te_z))
    m_zs = _metrics(np.asarray(te_s), te_pred_zs)
    print("\n--- Zero-Shot Uncalibrated Physics (Before Training) ---")
    print(
        f"[TEST Zero-Shot] r={m_zs['r']:+.3f} | rho={m_zs['rho']:+.3f} | "
        f"RMSE={m_zs['rmse']:.4f} | MAE={m_zs['mae']:.4f}"
    )

    # 2. Train strictly on Period 1 (Pre-Lehman 1991-Q1..2008-Q2, incl. 1991 & 2001 Dot-Com cycles)
    fitted, _ = fit_episode(
        tr_s,
        tr_di,
        tr_v,
        tr_z,
        init_params=us_init,
        steps=1000,
        lr=3e-2,
        anchor_weight=1e-5,
    )
    tr_pred = np.asarray(rollout_episode(fitted, tr_s[0], tr_di, tr_v, tr_z))
    te_pred = np.asarray(rollout_episode(fitted, te_s[0], te_di, te_v, te_z))
    m_tr = _metrics(np.asarray(tr_s), tr_pred)
    m_te = _metrics(np.asarray(te_s), te_pred)

    print("\n--- Frozen Out-of-Sample Evaluation (Trained ONLY on 1991-Q1..2008-Q2) ---")
    print(
        f"[TRAIN Pre-Lehman ] r={m_tr['r']:+.3f} | rho={m_tr['rho']:+.3f} | "
        f"RMSE={m_tr['rmse']:.4f} | MAE={m_tr['mae']:.4f}"
    )
    print(
        f"[TEST  Post-Lehman] r={m_te['r']:+.3f} | rho={m_te['rho']:+.3f} | "
        f"RMSE={m_te['rmse']:.4f} | MAE={m_te['mae']:.4f}"
    )
    print(
        f"[FITTED PARAMS] delta_zH={float(fitted.delta_zH):.3f} | beta={float(fitted.beta):.3f} | "
        f"rho0_base={float(fitted.rho0_base):.3f} | gamma_cr={float(fitted.gamma_cr):.3f} | "
        f"s_crit={float(fitted.s_crit):.3f} | zeta_v={float(fitted.zeta_v):.3f} | "
        f"tau_d={float(fitted.tau_d):.3f} | tau_e={float(fitted.tau_e):.3f}"
    )

    # 3. Counterfactual on unseen Post-Lehman period (v_t = 0 vs actual official WALCL)
    cmp = compare_actual_vs_no_structural(fitted, float(te_s[0]), te_di, te_v, te_z)
    te_no_v = np.asarray(cmp["s_no_structural"])

    print("\n[UNSEEN TEST — Post-Lehman Bloody Period Table]")
    print("Date       | s_obs  | s_pred | s(v=0) | C(s)  | z_SLOOS | WALCL_v | ExcRes($M)")
    print("-" * 82)
    for idx in range(0, len(te_dates), 2):
        c_val = float(connectivity(te_pred[idx], fitted))
        print(
            f"{te_dates[idx]} | {float(te_s[idx]):.4f} | {te_pred[idx]:.4f} | "
            f"{te_no_v[idx]:.4f} | {c_val:.3f} | {float(te_z[idx]):7.3f} | "
            f"{float(te_v[idx]):7.3f} | {test['excess_reserves_musd'][idx]:10.1f}"
        )

    peak_obs_idx = int(np.argmax(np.asarray(te_s)))
    peak_pred_idx = int(np.argmax(te_pred))
    print(
        f"\n[PEAK CHECK] Peak obs={float(te_s[peak_obs_idx]):.4f} @ {te_dates[peak_obs_idx]} | "
        f"Peak pred={te_pred[peak_pred_idx]:.4f} @ {te_dates[peak_pred_idx]}"
    )
    print(
        f"[COUNTERFACTUAL @ {te_dates[-1]}] Actual (rates + WALCL expansion): {te_pred[-1]:.4f} "
        f"vs. Counterfactual (rate cuts only, v_t=0): {te_no_v[-1]:.4f}"
    )


if __name__ == "__main__":
    main()
