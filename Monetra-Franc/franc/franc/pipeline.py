"""High-level diagnostic and counterfactual pipelines for Monetra Franc."""

from __future__ import annotations

import jax.numpy as jnp

from franc.analyzer.calibrate import rollout_episode
from franc.analyzer.regime import explain_state
from franc.physics.ode import simulate_batch
from franc.physics.params import FrancParams, baseline_params


def run_regime_diagnosis(
    s: float,
    delta_i: float,
    v: float,
    z: float,
    params: FrancParams | None = None,
) -> dict[str, float | str]:
    """Run a single-state white-box Three-Region diagnosis."""
    p = baseline_params() if params is None else params
    return explain_state(s=s, delta_i=delta_i, v=v, z=z, params=p)


def run_counterfactual_grid(
    s0: float,
    z: float,
    delta_i_grid: list[float],
    v_grid: list[float],
    params: FrancParams | None = None,
    t_max: float = 35.0,
    dt: float = 0.01,
) -> dict[str, object]:
    """Simulate a batch of policy counterfactuals in parallel using jax.vmap."""
    p = baseline_params() if params is None else params
    n = len(delta_i_grid)
    s0_b = jnp.full((n,), s0)
    z_b = jnp.full((n,), z)
    di_b = jnp.asarray(delta_i_grid, dtype=jnp.float64)
    v_b = jnp.asarray(v_grid, dtype=jnp.float64)
    t_vec, s_batch = simulate_batch(s0_b, di_b, v_b, z_b, p, t_max=t_max, dt=dt)
    return {"t": t_vec, "trajectories": s_batch, "terminal_s": s_batch[:, -1]}


def compare_actual_vs_no_structural(
    params: FrancParams,
    s0: float,
    delta_i_seq: jnp.ndarray,
    v_seq: jnp.ndarray,
    z_seq: jnp.ndarray,
    dt_step: float = 0.25,
) -> dict[str, jnp.ndarray]:
    """Compare observed policy rollout against a counterfactual with structural intervention v_t = 0."""
    s_actual = rollout_episode(params, s0, delta_i_seq, v_seq, z_seq, dt_step=dt_step)
    s_no_v = rollout_episode(params, s0, delta_i_seq, jnp.zeros_like(v_seq), z_seq, dt_step=dt_step)
    return {"s_actual_policy": s_actual, "s_no_structural": s_no_v}
