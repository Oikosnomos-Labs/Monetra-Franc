"""Mathematical invariant tests for Monetra Franc physics core (Modules M2–M8).

Enforces strict float64 tolerances on CPU/GPU and adapts cleanly to float32 on TPU.
"""

import jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from franc.physics import (
    baseline_params,
    connectivity,
    cubic_coeffs,
    interior_equilibria,
    monetary_sensitivity,
    mu0,
    raw_to_structural,
    rhs_ode,
    rk4_step,
    saddle_node_normal_form,
    simulate_trajectory,
    structural_to_raw,
    transition_rates,
)

IS_F64 = jnp.asarray(1.0).dtype == jnp.float64
TOL_TIGHT = 1e-12 if IS_F64 else 1e-6
TOL_RK4 = 1e-9 if IS_F64 else 1e-6


def test_params_round_trip_and_rho0_positivity():
    p = baseline_params()
    p_rt = raw_to_structural(structural_to_raw(p))
    for a, b in zip(jax.tree_util.tree_leaves(p), jax.tree_util.tree_leaves(p_rt)):
        assert float(a) == pytest.approx(float(b), rel=1e-5, abs=1e-6)
    assert float(p_rt.rho0(1.0)) > 0.0


def test_m2_sign_reversal_invariance_and_connectivity():
    p = baseline_params()
    assert float(p.s_rev) == pytest.approx(0.15, abs=TOL_TIGHT)
    for eps in (0.010, 0.025, 0.050):
        assert float(monetary_sensitivity(0.10, p, eps=eps)) > 0.0
        assert float(monetary_sensitivity(0.15, p, eps=eps)) == pytest.approx(0.0, abs=TOL_TIGHT)
        assert float(monetary_sensitivity(0.18, p, eps=eps)) < 0.0
    assert float(connectivity(0.40, p)) == pytest.approx(0.50, abs=TOL_TIGHT)
    assert float(connectivity(0.55, p)) == pytest.approx(0.00247262, abs=1e-6)


def test_m3_strict_4d_hazard_positivity():
    p = baseline_params()
    s_grid = jnp.linspace(0.0, 1.0, 101)
    min_hf, min_fh = float("inf"), float("inf")
    for z_val in np.linspace(0.0, 1.0, 11):
        for di_val in np.linspace(-2.0, 2.0, 9):
            for v_val in np.linspace(0.0, 1.0, 6):
                l_hf, l_fh = transition_rates(s_grid, di_val, v_val, z_val, p)
                min_hf = min(min_hf, float(jnp.min(l_hf)))
                min_fh = min(min_fh, float(jnp.min(l_fh)))
    assert min_hf == pytest.approx(0.005, abs=TOL_TIGHT)
    assert min_fh > 0.02


def test_m4_nagumo_invariance_and_region3_decay():
    p = baseline_params()
    for z_val in (0.0, 0.05, 0.5, 1.0):
        assert float(rhs_ode(0.0, -2.0, 1.0, z_val, p)) == pytest.approx(float(p.alpha(z_val)), abs=TOL_TIGHT)
        expected_f1 = -float(p.rho0(z_val)) / (1.0 + float(p.gamma_cr))
        assert float(rhs_ode(1.0, 2.0, 1.0, z_val, p)) == pytest.approx(expected_f1, abs=TOL_TIGHT)
    bound_055 = (float(p.tau_e) / 4.0) * np.exp(-(0.55 - float(p.s_crit)) / float(p.eps))
    assert abs(float(monetary_sensitivity(0.55, p))) <= bound_055


def test_m5_m6_cubic_vieta_jacobian_and_taylor_failure():
    p = baseline_params()
    z = 0.05
    c3, c2, c1, c0 = [float(x) for x in cubic_coeffs(z, p)]
    assert (c3 + c2 + c1 + c0) == pytest.approx(-float(p.rho0(z)), abs=TOL_TIGHT)

    eqs = interior_equilibria(z, p)
    assert len(eqs) == 3
    s1, s2, s3 = eqs
    assert sum(eqs) == pytest.approx(0.851389, abs=1e-6)
    assert s1 == pytest.approx(0.016162, abs=1e-5)
    assert s2 == pytest.approx(0.197698, abs=1e-5)
    assert s3 == pytest.approx(0.637529, abs=1e-5)

    dmu_ds = jax.grad(mu0, argnums=0)
    assert float(dmu_ds(s1, z, p)) < 0.0
    assert float(dmu_ds(s2, z, p)) > 0.0
    assert float(dmu_ds(s3, z, p)) < 0.0
    assert s2 > (1.0 / float(p.gamma_cr))


def test_m7_saddle_node_bifurcation_and_normal_form():
    nf = saddle_node_normal_form(baseline_params())
    assert nf["z_crit"] == pytest.approx(0.477125, abs=1e-5)
    assert nf["s_turn"] == pytest.approx(0.072149, abs=1e-5)
    assert nf["a_z"] == pytest.approx(0.01630091, abs=1e-6)
    assert nf["b_uu"] == pytest.approx(1.09161643, abs=1e-6)
    assert nf["scaling_const"] == pytest.approx(0.244400, abs=1e-4)


def test_m8_rk4_one_step_and_grad_finiteness():
    p = baseline_params()
    s1 = float(rk4_step(0.18, -2.0, 0.0, 0.05, dt=0.01, params=p))
    assert s1 == pytest.approx(0.1800201986, abs=TOL_RK4)

    _, traj = simulate_trajectory(0.18, -2.0, 0.0, 0.05, p, t_max=35.0, dt=0.01)
    assert float(traj[-1]) == pytest.approx(0.612692, abs=1e-4)

    def loss_fn(params):
        _, s_vec = simulate_trajectory(0.18, -2.0, 0.0, 0.05, params, t_max=2.0, dt=0.05)
        return jnp.mean((s_vec - 0.20) ** 2)

    for leaf in jax.tree_util.tree_leaves(jax.grad(loss_fn)(p)):
        assert jnp.isfinite(leaf)
