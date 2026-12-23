"""Theorem-safe origin-anchored white-box hybrid modulator for Monetra Franc (Paper 0).

Augments the verified analytical master ODE WITHOUT modifying M1-M8 invariants:

    ds/dt = mu_phys(s, delta_i, v, z; params) + s * (1 - s) * R_theta(s, z, v; gamma_cr)

where a bias-free, origin-anchored 3-head pure-JAX MLP outputs state-dependent parameter
modulations (Delta beta_theta, Delta rho_theta, R_res_theta) using scaled features (5*s, z, v):

    h   = tanh(x @ w1 + b1) - tanh(b1)
    out = r_max * tanh(h @ w2)                    # strictly ZERO at (s, z, v) = (0, 0, 0)
    R_theta = d_beta - d_rho / (1 + gamma_cr * s) + d_res

Guarantees by construction for ANY neural weights theta:
  - M2 exact invariance: all 3 heads strictly exclude delta_i, so
      d(ds/dt) / d(delta_i) == Gamma_tilde(s)
    and s_rev = tau_d / (tau_d + tau_e) remains exact to machine precision (0.00e+00).
  - M4 Nagumo [0, 1] boundary invariance: factor s * (1 - s) vanishes at s=0 and s=1.
  - Zero-bias origin anchoring: h(0, 0, 0) == 0 and out(0, 0, 0) == (0, 0, 0) for ANY
    weights (w1, b1, w2), preventing the MLP from collapsing into a constant parameter shift.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple
import jax
import jax.numpy as jnp

from franc.physics.ode import rhs_ode
from franc.physics.params import FrancParams


class ResidualNetParams(NamedTuple):
    """Origin-anchored, bias-free 3-head modulator MLP (3 -> hidden_dim -> 3, tanh)."""

    w1: jax.Array
    b1: jax.Array
    w2: jax.Array


def init_residual_params(
    seed: int = 0,
    hidden_dim: int = 16,
    output_scale: float = 0.0,
) -> ResidualNetParams:
    """Initialize a dtype-consistent origin-anchored 3-head MLP.

    - `output_scale == 0.0`: exact zero-init parity with Paper 0 ODE (`w2 = 0`).
    - `output_scale > 0.0`: small symmetry-breaking output weights to avoid the
      zero-init saddle-point collapse (`w1 -> 0`) during joint Optax training.
    """
    dtype = jnp.asarray(1.0).dtype
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(seed), 3)
    scale = jnp.sqrt(jnp.asarray(2.0 / (3 + hidden_dim), dtype=dtype))
    w1 = jax.random.normal(k1, (3, hidden_dim), dtype=dtype) * scale
    b1 = jax.random.normal(k2, (hidden_dim,), dtype=dtype) * jnp.asarray(0.1, dtype=dtype)
    if output_scale == 0.0:
        w2 = jnp.zeros((hidden_dim, 3), dtype=dtype)
    else:
        w2 = jax.random.normal(k3, (hidden_dim, 3), dtype=dtype) * jnp.asarray(output_scale, dtype=dtype)
    return ResidualNetParams(w1=w1, b1=b1, w2=w2)


def residual_components(
    s: jax.Array | float,
    z: jax.Array | float,
    v: jax.Array | float,
    res_params: ResidualNetParams,
    r_max: float = 0.35,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return bounded origin-anchored parameter-modulation heads (d_beta, d_rho, d_res).

    Features use scaled fragility (5*s, z, v) to preserve sensitivity inside
    real-world NPL bands s in [0.01, 0.15]. Strictly NO delta_i input and NO output bias.
    """
    s_b, z_b, v_b = jnp.broadcast_arrays(jnp.asarray(s), jnp.asarray(z), jnp.asarray(v))
    x = jnp.stack([5.0 * s_b, z_b, v_b], axis=-1)
    h = jnp.tanh(x @ res_params.w1 + res_params.b1) - jnp.tanh(res_params.b1)
    out = r_max * jnp.tanh(h @ res_params.w2)
    return out[..., 0], out[..., 1], out[..., 2]


def residual_rate(
    s: jax.Array | float,
    z: jax.Array | float,
    v: jax.Array | float,
    res_params: ResidualNetParams,
    r_max: float = 0.35,
    gamma_cr: jax.Array | float = 7.5,
) -> jax.Array:
    """Combined effective residual rate: d_beta - d_rho / (1 + gamma_cr * s) + d_res."""
    s_arr = jnp.asarray(s)
    d_beta, d_rho, d_res = residual_components(s_arr, z, v, res_params, r_max=r_max)
    return d_beta - d_rho / (1.0 + gamma_cr * s_arr) + d_res


def rhs_hybrid(
    s: jax.Array | float,
    delta_i: jax.Array | float,
    v: jax.Array | float,
    z: jax.Array | float,
    params: FrancParams,
    res_params: ResidualNetParams | None = None,
    r_max: float = 0.35,
    eps: jax.Array | float | None = None,
) -> jax.Array:
    """Hybrid white-box ODE RHS: mu_phys + s * (1 - s) * R_theta(s, z, v; gamma_cr)."""
    s_arr = jnp.asarray(s)
    base = rhs_ode(s_arr, delta_i, v, z, params, eps=eps)
    if res_params is None:
        return base
    return base + s_arr * (1.0 - s_arr) * residual_rate(
        s_arr,
        z,
        v,
        res_params,
        r_max=r_max,
        gamma_cr=params.gamma_cr,
    )


def rk4_step_hybrid(
    s: jax.Array | float,
    delta_i: jax.Array | float,
    v: jax.Array | float,
    z: jax.Array | float,
    dt: float,
    params: FrancParams,
    res_params: ResidualNetParams | None = None,
    r_max: float = 0.35,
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
    r_max: float = 0.35,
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
    r_max: float = 0.35,
) -> dict[str, float]:
    """Quantify analytical physics vs. neural modulation drift and state-dependence diagnostics."""
    s_arr = jnp.asarray(s_seq)
    di_arr = jnp.asarray(delta_i_seq)
    v_arr = jnp.asarray(v_seq)
    z_arr = jnp.asarray(z_seq)

    ds_phys = rhs_ode(s_arr, di_arr, v_arr, z_arr, params)
    mean_phys = float(jnp.mean(jnp.abs(ds_phys)))
    if res_params is None:
        mean_nn = 0.0
        mean_d_beta = 0.0
        mean_d_rho = 0.0
        std_d_beta = 0.0
        std_d_rho = 0.0
        w1_norm = 0.0
        w2_norm = 0.0
    else:
        d_beta, d_rho, _ = residual_components(s_arr, z_arr, v_arr, res_params, r_max=r_max)
        ds_nn = s_arr * (1.0 - s_arr) * residual_rate(
            s_arr,
            z_arr,
            v_arr,
            res_params,
            r_max=r_max,
            gamma_cr=params.gamma_cr,
        )
        mean_nn = float(jnp.mean(jnp.abs(ds_nn)))
        mean_d_beta = float(jnp.mean(jnp.abs(d_beta)))
        mean_d_rho = float(jnp.mean(jnp.abs(d_rho)))
        std_d_beta = float(jnp.std(d_beta))
        std_d_rho = float(jnp.std(d_rho))
        w1_norm = float(jnp.linalg.norm(res_params.w1))
        w2_norm = float(jnp.linalg.norm(res_params.w2))

    nn_share = mean_nn / (mean_phys + mean_nn + 1e-12)
    return {
        "mean_abs_ds_phys": mean_phys,
        "mean_abs_ds_nn": mean_nn,
        "nn_share": nn_share,
        "mean_abs_d_beta": mean_d_beta,
        "mean_abs_d_rho": mean_d_rho,
        "std_d_beta": std_d_beta,
        "std_d_rho": std_d_rho,
        "w1_norm": w1_norm,
        "w2_norm": w2_norm,
    }
