"""Tests for micro-to-macro corporate balance-sheet aggregation (Module M1)."""

import jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import pytest

from franc.balance_sheet import aggregate_fragility, liquidity_stress_ratio
from franc.physics import baseline_params


def test_m1_exact_equivalence_and_differentiable_grad():
    cf = jnp.array([10.0, 2.0, -1.0, 5.0])
    liq = jnp.array([5.0, 1.0, 0.5, 5.0])
    oblig = jnp.array([12.0, 5.0, 3.0, 10.0])  # Distressed: indices 1 and 2 -> s = 0.5

    ratios = liquidity_stress_ratio(cf, liq, oblig, xi=1.0, eps_reg=1e-6)
    assert jnp.all((ratios > 1.0) == ((cf + liq) < oblig))
    assert float(aggregate_fragility(cf, liq, oblig, differentiable=False)) == pytest.approx(0.5)

    grad_xi = jax.grad(lambda x: aggregate_fragility(cf, liq, oblig, xi=x, differentiable=True))(0.8)
    assert jnp.isfinite(grad_xi)

    p = baseline_params()
    assert (1.0 / (1.0 + float(p.gamma_cr) * 0.50)) == pytest.approx(1.0 / 4.75, rel=1e-6)
