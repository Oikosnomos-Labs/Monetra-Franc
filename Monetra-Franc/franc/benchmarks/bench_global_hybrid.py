"""Country-Disjoint Global South Zero-Leakage Hybrid Benchmark (Origin-Anchored White-Box).

Two-stage physics-first training on 33 overlapping 5-year windows from 4 Global South economies:
  TRAIN   : IND (India), BRA (Brazil), MEX (Mexico), CHL (Chile)
  HOLDOUT : IDN (Indonesia: 2013-2017, 2020-2024, full 21y), ZAF (South Africa: 2008-2012, 2019-2023, full 17y)

Stage 1: Pure Physics Multi-EM Fit (R_theta = 0).
Stage 2: Warm-started from Stage 1 p_phys, adds origin-anchored, bias-free 3-head MLP
         (d_beta, d_rho, d_res) with L2 strictly on w2 and output_scale=1e-2 so ML learns
         genuine state-dependent (s, z, v) corrections without collapsing into a constant bias.
"""

from __future__ import annotations

import json
import jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from franc import (
    audit_hybrid_dominance,
    baseline_params,
    fit_hybrid_multi_episode,
    fit_multi_episode,
    monetary_sensitivity,
    rhs_hybrid,
    rollout_episode,
    rollout_hybrid_episode,
)
from franc.data_core import build_global_south_country_disjoint_suite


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


def _to_episode(data: dict[str, object], dt_step: float = 1.0) -> dict[str, object]:
    return {
        "s_obs": jnp.asarray(data["s_obs"]),
        "delta_i": jnp.asarray(data["delta_i"]),
        "v_struct": jnp.asarray(data["v_struct"]),
        "z_shock": jnp.asarray(data["z_shock"]),
        "dt_step": dt_step,
    }


def _audit_theorems_post_training(params, res_params, r_max: float = 0.35) -> tuple[float, float]:
    drhs_ddi = jax.grad(rhs_hybrid, argnums=1)
    max_m2_err = 0.0
    max_m4_err = 0.0
    for s_val in (0.05, 0.15, float(params.s_rev), 0.25, 0.55):
        actual = float(drhs_ddi(s_val, -1.0, 0.2, 0.35, params, res_params, r_max))
        expected = float(monetary_sensitivity(s_val, params))
        max_m2_err = max(max_m2_err, abs(actual - expected))
    for z_val in (0.0, 0.25, 1.0):
        f0 = float(rhs_hybrid(0.0, -2.0, 1.0, z_val, params, res_params, r_max))
        f1 = float(rhs_hybrid(1.0, 2.0, 1.0, z_val, params, res_params, r_max))
        max_m4_err = max(max_m4_err, abs(f0 - float(params.alpha(z_val))))
        max_m4_err = max(max_m4_err, abs(f1 - (-float(params.rho0(z_val)) / (1.0 + float(params.gamma_cr)))))
    return max_m2_err, max_m4_err


def _params_to_dict(params) -> dict[str, float]:
    return {field: round(float(getattr(params, field)), 6) for field in params._fields}


def _res_params_to_dict(rp) -> dict[str, object]:
    return {
        "w1": np.round(np.asarray(rp.w1), 6).tolist(),
        "b1": np.round(np.asarray(rp.b1), 6).tolist(),
        "w2": np.round(np.asarray(rp.w2), 6).tolist(),
    }


def main() -> None:
    print("=== Monetra Franc | Global-South Origin-Anchored White-Box Hybrid Benchmark ===")
    print(f"JAX: {jax.__version__} | Devices: {jax.devices()} | Precision: {jnp.asarray(1.0).dtype}")

    suite = build_global_south_country_disjoint_suite(cache_dir="data/wb_em_cache", window_len=5, stride=2)
    train_codes = suite["train_codes"]
    holdout_codes = suite["holdout_codes"]
    train_wins = suite["train_windows_5y"]
    print(
        f"[SPLIT] Country-Disjoint (0% overlap): TRAIN={list(train_codes)} ({len(train_wins)} sliding 5y windows) "
        f"| HOLDOUT={list(holdout_codes)}"
    )

    train_episodes = [_to_episode(w, dt_step=1.0) for w in train_wins]
    p0 = baseline_params()
    r_max = 0.35

    print("\n--- Stage 1: Pure Physics Multi-EM Fit (R_theta = 0, anchor=1.5e-3) ---")
    p_phys, m_phys_tr = fit_multi_episode(
        train_episodes,
        init_params=p0,
        lr=2e-2,
        steps=600,
        anchor_weight=1.5e-3,
        substeps=8,
    )
    print(f"[TRAIN Pure Physics EM] pooled_RMSE={m_phys_tr['pooled_rmse']:.4f} | pooled_MAE={m_phys_tr['pooled_mae']:.4f}")

    print("\n--- Stage 2: Origin-Anchored Bias-Free 3-Head Hybrid (warm-start from p_phys) ---")
    p_hyb, rp_hyb, m_hyb_tr = fit_hybrid_multi_episode(
        train_episodes,
        init_params=p_phys,
        hidden_dim=16,
        seed=0,
        output_scale=1e-2,
        r_max=r_max,
        lr_phys=3e-3,
        lr_nn=1.5e-2,
        steps=700,
        anchor_weight=5e-3,
        nn_drift_weight=1e-3,
        nn_l2_weight=1e-4,
        substeps=8,
    )
    print(
        f"[TRAIN Hybrid JAX AI]   pooled_RMSE={m_hyb_tr['pooled_rmse']:.4f} | pooled_MAE={m_hyb_tr['pooled_mae']:.4f} | "
        f"mean|ds_phys|={m_hyb_tr['mean_abs_ds_phys']:.5f} vs mean|ds_nn|={m_hyb_tr['mean_abs_ds_nn']:.5f} "
        f"(nn_share={100.0 * m_hyb_tr['nn_share']:.1f}%)\n"
        f"  [COLLAPSE AUDIT]      w1_norm={m_hyb_tr['w1_norm']:.4f} | w2_norm={m_hyb_tr['w2_norm']:.4f} | "
        f"mean|dβ|={m_hyb_tr['mean_abs_d_beta']:.4f} (std={m_hyb_tr['std_d_beta']:.4f}) | "
        f"mean|dρ|={m_hyb_tr['mean_abs_d_rho']:.4f} (std={m_hyb_tr['std_d_rho']:.4f})"
    )

    print("\n=== FROZEN UNSEEN-COUNTRY EVALUATION (ZERO LEAKAGE) ===")
    header = (
        f"{'Window':15s} | {'Model':15s} | {'r':>6s} | {'rho':>6s} | {'RMSE':>6s} | {'MAE':>6s} | "
        f"{'|ds_phys|':>9s} | {'|ds_nn|':>8s} | {'NN%':>5s} | {'|dβ|':>6s} | {'|dρ|':>6s}"
    )
    print(header)
    print("-" * len(header))

    for win_name, data in suite["unseen_windows"].items():
        ep = _to_episode(data, dt_step=1.0)
        y_true = np.asarray(ep["s_obs"])

        preds = [
            (
                "ZS Baseline",
                np.asarray(rollout_episode(p0, ep["s_obs"][0], ep["delta_i"], ep["v_struct"], ep["z_shock"], dt_step=1.0, substeps=8)),
                audit_hybrid_dominance(ep["s_obs"], ep["delta_i"], ep["v_struct"], ep["z_shock"], p0, None, r_max=r_max),
            ),
            (
                "Pure Phys EM",
                np.asarray(rollout_episode(p_phys, ep["s_obs"][0], ep["delta_i"], ep["v_struct"], ep["z_shock"], dt_step=1.0, substeps=8)),
                audit_hybrid_dominance(ep["s_obs"], ep["delta_i"], ep["v_struct"], ep["z_shock"], p_phys, None, r_max=r_max),
            ),
            (
                "Hybrid JAX AI",
                np.asarray(rollout_hybrid_episode(p_hyb, rp_hyb, ep["s_obs"][0], ep["delta_i"], ep["v_struct"], ep["z_shock"], dt_step=1.0, substeps=8, r_max=r_max)),
                audit_hybrid_dominance(ep["s_obs"], ep["delta_i"], ep["v_struct"], ep["z_shock"], p_hyb, rp_hyb, r_max=r_max),
            ),
        ]

        for model_name, y_pred, dom in preds:
            m = _metrics(y_true, y_pred)
            print(
                f"{win_name:15s} | {model_name:15s} | {m['r']:+6.3f} | {m['rho']:+6.3f} | {m['rmse']:6.4f} | {m['mae']:6.4f} | "
                f"{dom['mean_abs_ds_phys']:9.5f} | {dom['mean_abs_ds_nn']:8.5f} | {100.0 * dom['nn_share']:5.1f} | "
                f"{dom['mean_abs_d_beta']:6.4f} | {dom['mean_abs_d_rho']:6.4f}"
            )
        print("-" * len(header))

    max_m2_err, max_m4_err = _audit_theorems_post_training(p_hyb, rp_hyb, r_max=r_max)
    print(f"\n[AUDIT M2] Post-training max|d(rhs_hybrid)/d(di) - Gamma_tilde(s)| = {max_m2_err:.2e} (s_rev={float(p_hyb.s_rev):.6f})")
    print(f"[AUDIT M4] Post-training max|Nagumo boundary error|               = {max_m4_err:.2e}")

    summary_json = {
        "train_codes": list(train_codes),
        "train_windows_count": len(train_wins),
        "holdout_codes": list(holdout_codes),
        "pure_phys_em_params": _params_to_dict(p_phys),
        "hybrid_phys_params": _params_to_dict(p_hyb),
        "hybrid_r_max": r_max,
        "hybrid_train_nn_share": round(m_hyb_tr["nn_share"], 4),
        "hybrid_train_w1_norm": round(m_hyb_tr["w1_norm"], 4),
        "hybrid_train_w2_norm": round(m_hyb_tr["w2_norm"], 4),
        "hybrid_train_mean_abs_d_beta": round(m_hyb_tr["mean_abs_d_beta"], 4),
        "hybrid_train_std_d_beta": round(m_hyb_tr["std_d_beta"], 4),
        "hybrid_train_mean_abs_d_rho": round(m_hyb_tr["mean_abs_d_rho"], 4),
        "hybrid_train_std_d_rho": round(m_hyb_tr["std_d_rho"], 4),
        "hybrid_res_params": _res_params_to_dict(rp_hyb),
    }
    print("\n[GLOBAL-SOUTH PARAMS JSON — Ready to sync to Policy Studio]")
    print(json.dumps(summary_json, indent=2))


if __name__ == "__main__":
    main()
