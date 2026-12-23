"""Theorem-safety invariants for Monetra Franc origin-anchored White-Box Hybrid AI."""

import jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from franc import (
    ResidualNetParams,
    audit_hybrid_dominance,
    baseline_params,
    fit_hybrid_multi_episode,
    init_residual_params,
    monetary_sensitivity,
    residual_components,
    rhs_hybrid,
    rhs_ode,
    rollout_episode,
    rollout_hybrid_episode,
)
from franc.data_core import make_sliding_windows, normalize_em_panel_zero_leakage

IS_F64 = jnp.asarray(1.0).dtype == jnp.float64
TOL_TIGHT = 1e-12 if IS_F64 else 1e-6


def _random_nonzero_residual(seed: int = 42, hidden_dim: int = 16, scale: float = 2.0) -> ResidualNetParams:
    dtype = jnp.asarray(1.0).dtype
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(seed), 3)
    return ResidualNetParams(
        w1=jax.random.normal(k1, (3, hidden_dim), dtype=dtype) * scale,
        b1=jax.random.normal(k2, (hidden_dim,), dtype=dtype) * scale,
        w2=jax.random.normal(k3, (hidden_dim, 3), dtype=dtype) * scale,
    )


def test_hybrid_zero_init_matches_exact_physics():
    p = baseline_params()
    rp = init_residual_params(seed=0, hidden_dim=16, output_scale=0.0)

    db, dr, dres = residual_components(0.08, 0.30, 0.10, rp, r_max=0.35)
    assert float(db) == pytest.approx(0.0, abs=TOL_TIGHT)
    assert float(dr) == pytest.approx(0.0, abs=TOL_TIGHT)
    assert float(dres) == pytest.approx(0.0, abs=TOL_TIGHT)

    for s_val in (0.0, 0.05, 0.15, 0.30, 0.70, 1.0):
        h = float(rhs_hybrid(s_val, -1.5, 0.25, 0.40, p, rp, r_max=0.35))
        b = float(rhs_ode(s_val, -1.5, 0.25, 0.40, p))
        assert h == pytest.approx(b, abs=TOL_TIGHT)

    di_seq = jnp.array([-1.0, -2.0, -0.5, 0.5, 1.0])
    v_seq = jnp.array([0.0, 0.2, 0.4, 0.2, 0.0])
    z_seq = jnp.array([0.1, 0.3, 0.5, 0.2, 0.05])
    s_hyb = rollout_hybrid_episode(p, rp, 0.08, di_seq, v_seq, z_seq, dt_step=0.25, substeps=5)
    s_phys = rollout_episode(p, 0.08, di_seq, v_seq, z_seq, dt_step=0.25, substeps=5)
    assert np.allclose(np.asarray(s_hyb), np.asarray(s_phys), atol=TOL_TIGHT, rtol=0.0)


def test_hybrid_origin_anchored_no_constant_bias():
    rp = _random_nonzero_residual(seed=21, scale=2.0)
    db0, dr0, dres0 = residual_components(0.0, 0.0, 0.0, rp, r_max=0.35)
    assert float(db0) == pytest.approx(0.0, abs=TOL_TIGHT)
    assert float(dr0) == pytest.approx(0.0, abs=TOL_TIGHT)
    assert float(dres0) == pytest.approx(0.0, abs=TOL_TIGHT)

    # Away from origin, output must genuinely vary with state
    db1, dr1, _ = residual_components(0.10, 0.35, 0.0, rp, r_max=0.35)
    assert abs(float(db1)) > 1e-4 or abs(float(dr1)) > 1e-4


def test_hybrid_preserves_m4_nagumo_invariance_arbitrary_weights():
    p = baseline_params()
    rp = _random_nonzero_residual(seed=7, scale=2.0)

    for z_val in (0.0, 0.25, 1.0):
        f0 = float(rhs_hybrid(0.0, -2.0, 1.0, z_val, p, rp, r_max=0.35))
        assert f0 == pytest.approx(float(p.alpha(z_val)), abs=TOL_TIGHT)

        expected_f1 = -float(p.rho0(z_val)) / (1.0 + float(p.gamma_cr))
        f1 = float(rhs_hybrid(1.0, 2.0, 1.0, z_val, p, rp, r_max=0.35))
        assert f1 == pytest.approx(expected_f1, abs=TOL_TIGHT)


def test_hybrid_preserves_m2_sign_reversal_exact_derivative():
    p = baseline_params()
    rp = _random_nonzero_residual(seed=13, scale=2.0)
    drhs_ddi = jax.grad(rhs_hybrid, argnums=1)

    for s_val in (0.05, 0.15, 0.25, 0.55):
        actual = float(drhs_ddi(s_val, -1.2, 0.3, 0.35, p, rp, 0.35))
        expected = float(monetary_sensitivity(s_val, p))
        assert actual == pytest.approx(expected, abs=TOL_TIGHT)

    assert float(drhs_ddi(0.15, -1.2, 0.3, 0.35, p, rp, 0.35)) == pytest.approx(0.0, abs=TOL_TIGHT)


def test_hybrid_multi_episode_training_smoke_and_dominance():
    p_true = baseline_params()
    rp_true = _random_nonzero_residual(seed=99, hidden_dim=8, scale=0.45)

    ep1_di = jnp.array([0.0, 1.0, 1.5, -0.5, -1.5])
    ep1_v = jnp.zeros_like(ep1_di)
    ep1_z = jnp.array([0.0, 0.4, 0.7, 0.3, 0.1])
    ep1_s = rollout_hybrid_episode(p_true, rp_true, 0.03, ep1_di, ep1_v, ep1_z, dt_step=1.0, substeps=8, r_max=0.35)

    ep2_di = jnp.array([0.5, 2.0, 0.5, -1.0, -2.0])
    ep2_v = jnp.zeros_like(ep2_di)
    ep2_z = jnp.array([0.05, 0.5, 0.8, 0.25, 0.15])
    ep2_s = rollout_hybrid_episode(p_true, rp_true, 0.05, ep2_di, ep2_v, ep2_z, dt_step=1.0, substeps=8, r_max=0.35)

    episodes = [
        {"s_obs": ep1_s, "delta_i": ep1_di, "v_struct": ep1_v, "z_shock": ep1_z, "dt_step": 1.0},
        {"s_obs": ep2_s, "delta_i": ep2_di, "v_struct": ep2_v, "z_shock": ep2_z, "dt_step": 1.0},
    ]

    p0 = baseline_params()
    base_err = jnp.concatenate(
        [
            rollout_episode(p0, ep["s_obs"][0], ep["delta_i"], ep["v_struct"], ep["z_shock"], dt_step=1.0, substeps=8)
            - ep["s_obs"]
            for ep in episodes
        ]
    )
    base_rmse = float(jnp.sqrt(jnp.mean(base_err**2)))

    fit_p, fit_rp, metrics = fit_hybrid_multi_episode(
        episodes,
        init_params=p0,
        hidden_dim=8,
        seed=0,
        output_scale=1e-2,
        r_max=0.35,
        lr_phys=5e-3,
        lr_nn=2e-2,
        steps=100,
        anchor_weight=5e-3,
        nn_drift_weight=1e-3,
        nn_l2_weight=1e-4,
    )

    assert np.isfinite(metrics["pooled_rmse"])
    assert metrics["pooled_rmse"] < base_rmse
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree_util.tree_leaves(fit_p))
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree_util.tree_leaves(fit_rp))

    dom = audit_hybrid_dominance(ep1_s, ep1_di, ep1_v, ep1_z, fit_p, fit_rp, r_max=0.35)
    assert dom["mean_abs_ds_phys"] > 0.0
    assert 0.0 <= dom["nn_share"] < 1.0
    assert dom["w1_norm"] > 0.0 and dom["w2_norm"] > 0.0


def test_em_panel_zero_leakage_and_sliding_windows():
    years = list(range(2005, 2018))
    n = len(years)
    npl_a = np.linspace(4.5, 2.5, n)
    rate_a = np.linspace(9.0, 5.0, n)
    fx_a = np.linspace(9500.0, 13800.0, n)

    split_year = 2013
    test_mask = np.asarray([yr >= split_year for yr in years], dtype=bool)
    npl_b, rate_b, fx_b = npl_a.copy(), rate_a.copy(), fx_a.copy()
    npl_b[test_mask] *= 10.0
    rate_b[test_mask] *= 10.0
    fx_b[test_mask] *= 10.0

    panel_a = normalize_em_panel_zero_leakage(years, npl_a, rate_a, fx_a, split_year=split_year, country_code="IDN")
    panel_b = normalize_em_panel_zero_leakage(years, npl_b, rate_b, fx_b, split_year=split_year, country_code="IDN")

    assert panel_a["scalers"] == panel_b["scalers"]
    for key in ("s_obs", "delta_i", "v_struct", "z_shock"):
        assert np.array_equal(panel_a["train"][key], panel_b["train"][key])

    wins = make_sliding_windows(panel_a["full"], window_len=5, stride=2, country_code="IDN")
    assert all(len(w["dates"]) == 5 for w in wins)
    assert wins[0]["dates"][0] == "2005-01-01"
    assert wins[-1]["dates"][-1] == "2017-01-01"
