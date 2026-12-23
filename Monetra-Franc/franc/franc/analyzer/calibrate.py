"""Differentiable Optax calibration for Monetra Franc historical crisis episodes."""

from __future__ import annotations

from functools import partial
import jax
import jax.numpy as jnp
import optax

from franc.physics.ode import rk4_step
from franc.physics.params import FrancParams, baseline_params, raw_to_structural, structural_to_raw
from franc.physics.residual import (
    ResidualNetParams,
    audit_hybrid_dominance,
    init_residual_params,
    residual_rate,
    rollout_hybrid_episode,
)


def _prepare_episodes(episodes: list[dict[str, object]]) -> list[dict[str, object]]:
    if not episodes:
        raise ValueError("episodes must be a non-empty list.")
    prepared: list[dict[str, object]] = []
    for ep in episodes:
        prepared.append(
            {
                "s_obs": jnp.asarray(ep["s_obs"]),
                "delta_i": jnp.asarray(ep["delta_i"]),
                "v_struct": jnp.asarray(ep["v_struct"]),
                "z_shock": jnp.asarray(ep["z_shock"]),
                "dt_step": float(ep.get("dt_step", 1.0)),
                "weight": float(ep.get("weight", 1.0)),
            }
        )
    return prepared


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


def fit_multi_episode(
    episodes: list[dict[str, object]],
    init_params: FrancParams | None = None,
    lr: float = 3e-2,
    steps: int = 600,
    anchor_weight: float = 1e-4,
    substeps: int = 8,
) -> tuple[FrancParams, dict[str, float]]:
    """Jointly calibrate FrancParams across multiple episodes via Optax AdamW."""
    prepared = _prepare_episodes(episodes)
    total_weight = sum(float(ep["weight"]) for ep in prepared)
    anchor = baseline_params() if init_params is None else init_params
    raw = structural_to_raw(anchor)
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(learning_rate=lr, weight_decay=0.0))
    opt_state = optimizer.init(raw)

    def loss_fn(r: FrancParams) -> jax.Array:
        p = raw_to_structural(r)
        weighted_mse = jnp.asarray(0.0)
        for ep in prepared:
            s_obs = ep["s_obs"]
            s_pred = rollout_episode(
                p,
                s_obs[0],
                ep["delta_i"],
                ep["v_struct"],
                ep["z_shock"],
                dt_step=float(ep["dt_step"]),
                substeps=substeps,
            )
            weighted_mse = weighted_mse + float(ep["weight"]) * jnp.mean((s_pred - s_obs) ** 2)
        mse = weighted_mse / total_weight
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
    errs = []
    for ep in prepared:
        s_obs = ep["s_obs"]
        s_pred = rollout_episode(
            fitted,
            s_obs[0],
            ep["delta_i"],
            ep["v_struct"],
            ep["z_shock"],
            dt_step=float(ep["dt_step"]),
            substeps=substeps,
        )
        errs.append(s_pred - s_obs)
    all_err = jnp.concatenate(errs)
    pooled_rmse = float(jnp.sqrt(jnp.mean(all_err**2)))
    pooled_mae = float(jnp.mean(jnp.abs(all_err)))
    return fitted, {"best_loss": best_loss, "pooled_rmse": pooled_rmse, "pooled_mae": pooled_mae}


def fit_hybrid_multi_episode(
    episodes: list[dict[str, object]],
    init_params: FrancParams | None = None,
    init_res_params: ResidualNetParams | None = None,
    hidden_dim: int = 16,
    seed: int = 0,
    output_scale: float = 1e-2,
    r_max: float = 0.35,
    lr_phys: float = 3e-3,
    lr_nn: float = 1.5e-2,
    steps: int = 700,
    anchor_weight: float = 5e-3,
    nn_drift_weight: float = 1e-3,
    nn_l2_weight: float = 1e-4,
    substeps: int = 8,
) -> tuple[FrancParams, ResidualNetParams, dict[str, float]]:
    """Jointly train FrancParams and origin-anchored bias-free 3-head modulator MLP.

    Enforces a white-box physics-first hierarchy:
      - `output_scale > 0` breaks the zero-init saddle-point collapse (`w1 -> 0`).
      - `nn_l2_weight` regularizes strictly `rp.w2` (not `w1`/`b1`).
      - `anchor_weight` + `nn_drift_weight` preserve analytical dominance while
        allowing genuine state-dependent (s, z, v) nonlinear corrections.
      - M2 (exact s_rev & Gamma_tilde) and M4 (Nagumo [0, 1]) hold identically for ANY theta.
    """
    prepared = _prepare_episodes(episodes)
    total_weight = sum(float(ep["weight"]) for ep in prepared)
    anchor = baseline_params() if init_params is None else init_params
    raw_phys = structural_to_raw(anchor)
    res_init = (
        init_residual_params(seed=seed, hidden_dim=hidden_dim, output_scale=output_scale)
        if init_res_params is None
        else init_res_params
    )

    state = {"phys": raw_phys, "nn": res_init}
    labels = {
        "phys": jax.tree_util.tree_map(lambda _: "phys", raw_phys),
        "nn": jax.tree_util.tree_map(lambda _: "nn", res_init),
    }
    optimizer = optax.multi_transform(
        {
            "phys": optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(learning_rate=lr_phys, weight_decay=0.0)),
            "nn": optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(learning_rate=lr_nn, weight_decay=0.0)),
        },
        labels,
    )
    opt_state = optimizer.init(state)

    def loss_fn(st: dict[str, object]) -> jax.Array:
        p = raw_to_structural(st["phys"])
        rp = st["nn"]
        weighted_mse = jnp.asarray(0.0)
        weighted_nn_drift = jnp.asarray(0.0)
        for ep in prepared:
            s_obs = ep["s_obs"]
            di = ep["delta_i"]
            v = ep["v_struct"]
            z = ep["z_shock"]
            s_pred = rollout_hybrid_episode(
                p,
                rp,
                s_obs[0],
                di,
                v,
                z,
                dt_step=float(ep["dt_step"]),
                substeps=substeps,
                r_max=r_max,
            )
            w = float(ep["weight"])
            weighted_mse = weighted_mse + w * jnp.mean((s_pred - s_obs) ** 2)
            ds_nn = s_pred * (1.0 - s_pred) * residual_rate(
                s_pred,
                z,
                v,
                rp,
                r_max=r_max,
                gamma_cr=p.gamma_cr,
            )
            weighted_nn_drift = weighted_nn_drift + w * jnp.mean(ds_nn**2)

        mse = weighted_mse / total_weight
        nn_drift_pen = weighted_nn_drift / total_weight
        anchor_leaves = jax.tree_util.tree_leaves(anchor)
        p_leaves = jax.tree_util.tree_leaves(p)
        phys_reg = sum(jnp.sum((a - b) ** 2) for a, b in zip(p_leaves, anchor_leaves))
        # Regularize strictly the output weights w2 so w1/b1 cannot collapse to zero
        nn_l2 = jnp.sum(rp.w2**2)
        return mse + anchor_weight * phys_reg + nn_drift_weight * nn_drift_pen + nn_l2_weight * nn_l2

    @jax.jit
    def train_step(st, o_state):
        loss, grads = jax.value_and_grad(loss_fn)(st)
        updates, o_state_next = optimizer.update(grads, o_state, st)
        return optax.apply_updates(st, updates), o_state_next, loss

    best_loss = float("inf")
    best_state = state
    for _ in range(steps):
        state, opt_state, loss_val = train_step(state, opt_state)
        val = float(loss_val)
        if val < best_loss:
            best_loss = val
            best_state = state

    fitted_phys = raw_to_structural(best_state["phys"])
    fitted_nn = best_state["nn"]

    errs = []
    all_s, all_di, all_v, all_z = [], [], [], []
    for ep in prepared:
        s_obs = ep["s_obs"]
        di = ep["delta_i"]
        v = ep["v_struct"]
        z = ep["z_shock"]
        s_pred = rollout_hybrid_episode(
            fitted_phys,
            fitted_nn,
            s_obs[0],
            di,
            v,
            z,
            dt_step=float(ep["dt_step"]),
            substeps=substeps,
            r_max=r_max,
        )
        errs.append(s_pred - s_obs)
        all_s.append(s_pred)
        all_di.append(di)
        all_v.append(v)
        all_z.append(z)

    all_err = jnp.concatenate(errs)
    pooled_rmse = float(jnp.sqrt(jnp.mean(all_err**2)))
    pooled_mae = float(jnp.mean(jnp.abs(all_err)))
    dom = audit_hybrid_dominance(
        jnp.concatenate(all_s),
        jnp.concatenate(all_di),
        jnp.concatenate(all_v),
        jnp.concatenate(all_z),
        fitted_phys,
        fitted_nn,
        r_max=r_max,
    )
    metrics = {
        "best_loss": best_loss,
        "pooled_rmse": pooled_rmse,
        "pooled_mae": pooled_mae,
        **dom,
    }
    return fitted_phys, fitted_nn, metrics
