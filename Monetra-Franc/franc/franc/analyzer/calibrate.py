"""Differentiable Optax calibration for Monetra Franc historical crisis episodes."""

from __future__ import annotations

from functools import partial
import jax
import jax.numpy as jnp
import optax

from franc.physics.ode import rk4_step
from franc.physics.params import FrancParams, baseline_params, raw_to_structural, structural_to_raw


@partial(jax.jit, static_argnames=("substeps",))
def rollout_episode(
    params: FrancParams,
    s0: jax.Array | float,
    delta_i_seq: jax.Array,
    v_seq: jax.Array,
    z_seq: jax.Array,
    dt_step: float = 0.25,
    substeps: int = 5,
) -> jax.Array:
    """Roll out s_t across a time-varying policy/shock sequence (default: quarterly dt=0.25 yr)."""
    dt_sub = dt_step / substeps

    def quarter_step(s_curr, ctrl):
        di, v, z = ctrl

        def sub_body(s_inner, _):
            return rk4_step(s_inner, di, v, z, dt_sub, params), None

        s_next, _ = jax.lax.scan(sub_body, s_curr, None, length=substeps)
        return s_next, s_next

    _, next_states = jax.lax.scan(quarter_step, jnp.asarray(s0), (delta_i_seq, v_seq, z_seq))
    return jnp.concatenate([jnp.atleast_1d(jnp.asarray(s0)), next_states[:-1]])


def fit_episode(
    s_obs: jax.Array,
    delta_i_seq: jax.Array,
    v_seq: jax.Array,
    z_seq: jax.Array,
    init_params: FrancParams | None = None,
    dt_step: float = 0.25,
    lr: float = 2e-2,
    steps: int = 300,
    anchor_weight: float = 1e-3,
) -> tuple[FrancParams, dict[str, float]]:
    """Calibrate FrancParams to an observed fragility series via Optax AdamW."""
    anchor = baseline_params() if init_params is None else init_params
    raw = structural_to_raw(anchor)
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(learning_rate=lr, weight_decay=0.0))
    opt_state = optimizer.init(raw)

    def loss_fn(r: FrancParams) -> jax.Array:
        p = raw_to_structural(r)
        s_pred = rollout_episode(p, s_obs[0], delta_i_seq, v_seq, z_seq, dt_step=dt_step)
        mse = jnp.mean((s_pred - s_obs) ** 2)
        anchor_leaves = jax.tree_util.tree_leaves(anchor)
        p_leaves = jax.tree_util.tree_leaves(p)
        reg = sum(jnp.sum((a - b) ** 2) for a, b in zip(p_leaves, anchor_leaves))
        return mse + anchor_weight * reg

    @jax.jit
    def train_step(r, state):
        loss, grads = jax.value_and_grad(loss_fn)(r)
        updates, state_next = optimizer.update(grads, state, r)
        return optax.apply_updates(r, updates), state_next, loss

    best_loss = float("inf")
    best_raw = raw
    for _ in range(steps):
        raw, opt_state, loss_val = train_step(raw, opt_state)
        val = float(loss_val)
        if val < best_loss:
            best_loss = val
            best_raw = raw

    fitted = raw_to_structural(best_raw)
    s_pred = rollout_episode(fitted, s_obs[0], delta_i_seq, v_seq, z_seq, dt_step=dt_step)
    rmse = float(jnp.sqrt(jnp.mean((s_pred - s_obs) ** 2)))
    mae = float(jnp.mean(jnp.abs(s_pred - s_obs)))
    return fitted, {"best_loss": best_loss, "rmse": rmse, "mae": mae}
