"""Theorem-safe white-box neural residual module for Monetra Franc (Paper 0 Hybrid).

Augments the verified analytical master ODE WITHOUT modifying M1-M8 invariants:

    ds/dt = mu_phys(s, delta_i, v, z; params) + s * (1 - s) * R_theta(s, z, v)

Guarantees by construction for ANY neural weights theta:
  - M2 exact invariance: R_theta strictly excludes delta_i, so
      d(ds/dt) / d(delta_i) == Gamma_tilde(s)
    and s_rev = tau_d / (tau_d + tau_e) remains exact to machine precision.
  - M4 Nagumo [0, 1] boundary invariance: factor s * (1 - s) vanishes at s=0 and s=1,
    preserving ds/dt|_{s=0} = alpha(z) and ds/dt|_{s=1} = -rho0(z) / (1 + gamma_cr).
  - Exact zero-init parity: output layer (w2, b2) initializes to zero so R_theta == 0
    before training (starts identically on Sean's analytical Paper 0 ODE).
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple
import jax
import jax.numpy as jnp

from franc.physics.ode import rhs_ode
from franc.physics.params import FrancParams


class ResidualNetParams(NamedTuple):
    """Lightweight pure-JAX residual MLP parameters (3 -> hidden_dim -> 1, tanh)."""

    w1: jax.Array
    b1: jax.Array
    w2: jax.Array
    b2: jax.Array


def init_residual_params(seed: int = 0, hidden_dim: int = 16) -> ResidualNetParams:
    """Initialize a dtype-consistent residual MLP with strictly zero output weights."""
    dtype = jnp.asarray(1.0).dtype
    key = jax.random.PRNGKey(seed)
    scale = jnp.sqrt(jnp.asarray(2.0 / (3 + hidden_dim), dtype=dtype))
    w1 = jax.random.normal(key, (3, hidden_dim), dtype=dtype) * scale
    b1 = jnp.zeros((hidden_dim,), dtype=dtype)
    w2 = jnp.zeros((hidden_dim, 1), dtype=dtype)
    b2 = jnp.zeros((1,), dtype=dtype)
    return ResidualNetParams(w1=w1, b1=b1, w2=w2, b2=b2)


def residual_rate(
    s: jax.Array | float,
    z: jax.Array | float,
    v: jax.Array | float,
    res_params: ResidualNetParams,
    r_max: float = 0.25,
) -> jax.Array:
    """Bounded residual rate R_theta(s, z, v) in (-r_max, r_max). Strictly NO delta_i input."""
    s_b, z_b, v_b = jnp.broadcast_arrays(jnp.asarray(s), jnp.asarray(z), jnp.asarray(v))
    x = jnp.stack([s_b, z_b, v_b], axis=-1)
    h = jnp.tanh(x @ res_params.w1 + res_params.b1)
    raw = (h @ res_params.w2 + res_params.b2)[..., 0]
    return r_max * jnp.tanh(raw)


def rhs_hybrid(
    s: jax.Array | float,
    delta_i: jax.Array | float,
    v: jax.Array | float,
    z: jax.Array | float,
    params: FrancParams,
    res_params: ResidualNetParams | None = None,
    r_max: float = 0.25,
    eps: jax.Array | float | None = None,
) -> jax.Array:
    """Hybrid white-box ODE RHS: mu_phys + s * (1 - s) * R_theta(s, z, v)."""
    s_arr = jnp.asarray(s)
    base = rhs_ode(s_arr, delta_i, v, z, params, eps=eps)
    if res_params is None:
        return base
    return base + s_arr * (1.0 - s_arr) * residual_rate(s_arr, z, v, res_params, r_max=r_max)


def rk4_step_hybrid(
    s: jax.Array | float,
    delta_i: jax.Array | float,
    v: jax.Array | float,
    z: jax.Array | float,
    dt: float,
    params: FrancParams,
    res_params: ResidualNetParams | None = None,
    r_max: float = 0.25,
    eps: jax.Array | float | None = None,
) -> jax.Array:
    """Single explicit 4th-order Runge-Kutta step for the hybrid ODE on [0, 1]."""
    k1 = rhs_hybrid(s, delta_i, v, z, params, res_params=res_params, r_max=r_max, eps=eps)
    k2 = rhs_hybrid(s + 0.5 * dt * k1, delta_i, v, z, params, res_params=res_params, r_max=r_max, eps=eps)
    k3 = rhs_hybrid(s + 0.5 * dt * k2, delta_i, v, z, params, res_params=res_params, r_max=r_max, eps=eps)
    k4 = rhs_hybrid(s + dt * k3, delta_i, v, z, params, res_params=res_params, r_max=r_max, eps=eps)
    s_next = s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return jnp.clip(s_next, 0.0, 1.0)


@partial(jax.jit, static_argnames=("substeps",))
def rollout_hybrid_episode(
    params: FrancParams,
    res_params: ResidualNetParams | None,
    s0: jax.Array | float,
    delta_i_seq: jax.Array,
    v_seq: jax.Array,
    z_seq: jax.Array,
    dt_step: float = 1.0,
    substeps: int = 8,
    r_max: float = 0.25,
) -> jax.Array:
    """Roll out s_t across a policy/shock sequence under the hybrid ODE.

    Follows the same convention as rollout_episode: returns length-T trajectory
    [s0, s_1, ..., s_{T-1}] where s_k is integrated from s_{k-1} with controls k-1.
    """
    dt_sub = dt_step / substeps

    def step_fn(s_curr, ctrl):
        di, v, z = ctrl

        def sub_body(s_inner, _):
            s_n = rk4_step_hybrid(
                s_inner,
                di,
                v,
                z,
                dt_sub,
                params,
                res_params=res_params,
                r_max=r_max,
            )
            return s_n, None

        s_next, _ = jax.lax.scan(sub_body, s_curr, None, length=substeps)
        return s_next, s_next

    _, next_states = jax.lax.scan(step_fn, jnp.asarray(s0), (delta_i_seq, v_seq, z_seq))
    return jnp.concatenate([jnp.atleast_1d(jnp.asarray(s0)), next_states[:-1]])


def audit_hybrid_dominance(
    s_seq: jax.Array,
    delta_i_seq: jax.Array,
    v_seq: jax.Array,
    z_seq: jax.Array,
    params: FrancParams,
    res_params: ResidualNetParams | None,
    r_max: float = 0.25,
) -> dict[str, float]:
    """Quantify analytical physics vs. neural residual drift magnitudes."""
    s_arr = jnp.asarray(s_seq)
    di_arr = jnp.asarray(delta_i_seq)
    v_arr = jnp.asarray(v_seq)
    z_arr = jnp.asarray(z_seq)

    ds_phys = rhs_ode(s_arr, di_arr, v_arr, z_arr, params)
    mean_phys = float(jnp.mean(jnp.abs(ds_phys)))
    if res_params is None:
        mean_nn = 0.0
    else:
        ds_nn = s_arr * (1.0 - s_arr) * residual_rate(s_arr, z_arr, v_arr, res_params, r_max=r_max)
        mean_nn = float(jnp.mean(jnp.abs(ds_nn)))

    nn_share = mean_nn / (mean_phys + mean_nn + 1e-12)
    return {
        "mean_abs_ds_phys": mean_phys,
        "mean_abs_ds_nn": mean_nn,
        "nn_share": nn_share,
    }
