"""Micro-to-macro corporate balance-sheet aggregation (Paper 0, Section 1.1)."""

from __future__ import annotations

import jax
import jax.numpy as jnp


def liquidity_stress_ratio(
    cash_flow: jax.Array,
    liquid_assets: jax.Array,
    obligations: jax.Array,
    xi: float | jax.Array = 1.0,
    eps_reg: float = 1e-6,
) -> jax.Array:
    """Compute firm-level liquidity stress ratio R_{j,t} = O_{j,t} / max(eps, CF + xi * L)."""
    denom = jnp.maximum(eps_reg, cash_flow + xi * liquid_assets)
    return obligations / denom


def aggregate_fragility(
    cash_flow: jax.Array,
    liquid_assets: jax.Array,
    obligations: jax.Array,
    weights: jax.Array | None = None,
    xi: float | jax.Array = 1.0,
    eps_reg: float = 1e-6,
    differentiable: bool = False,
    temperature: float = 0.05,
) -> jax.Array:
    """Aggregate corporate distress indicators into real-sector fragility s_t in [0, 1]."""
    ratios = liquidity_stress_ratio(cash_flow, liquid_assets, obligations, xi=xi, eps_reg=eps_reg)
    if differentiable:
        indicators = jax.nn.sigmoid((ratios - 1.0) / temperature)
    else:
        indicators = (ratios > 1.0).astype(ratios.dtype)

    if weights is None:
        return jnp.mean(indicators)

    norm_weights = weights / jnp.sum(weights)
    return jnp.sum(norm_weights * indicators)
