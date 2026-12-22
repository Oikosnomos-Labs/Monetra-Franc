"""Master 1D ODE, Three-Region monetary sensitivity, and Pure JAX RK4 integrator."""

from __future__ import annotations

from functools import partial
import jax
import jax.numpy as jnp

from franc.physics.params import FrancParams


def connectivity(
    s: jax.Array | float,
    params: FrancParams,
    eps: jax.Array | float | None = None,
) -> jax.Array:
    """Credit intermediation connectivity C(s) = 1 / (1 + exp((s - s_crit) / eps))."""
    width = params.eps if eps is None else eps
    arg = jnp.clip((jnp.asarray(s) - params.s_crit) / width, -60.0, 60.0)
    return jax.nn.sigmoid(-arg)


def mu0(s: jax.Array | float, z: jax.Array | float, params: FrancParams) -> jax.Array:
    """Autonomous non-monetary drift mu_0(s, z)."""
    s_arr = jnp.asarray(s)
    return (1.0 - s_arr) * (params.alpha(z) + params.beta * s_arr) - (params.rho0(z) * s_arr) / (
        1.0 + params.gamma_cr * s_arr
    )


def monetary_sensitivity(
    s: jax.Array | float,
    params: FrancParams,
    eps: jax.Array | float | None = None,
) -> jax.Array:
    """Three-Region monetary transmission kernel Gamma_tilde(s) = d(ds/dt) / d(Delta i)."""
    s_arr = jnp.asarray(s)
    psi = params.tau_d * (1.0 - s_arr) - params.tau_e * s_arr
    return s_arr * (1.0 - s_arr) * connectivity(s_arr, params, eps=eps) * psi


def transition_rates(
    s: jax.Array | float,
    delta_i: jax.Array | float,
    v: jax.Array | float,
    z: jax.Array | float,
    params: FrancParams,
    eps: jax.Array | float | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Return (Lambda_{H->F}, Lambda_{F->H}) two-state Markov transition rates (yr^-1)."""
    s_arr = jnp.asarray(s)
    contact = s_arr * (1.0 - s_arr) * connectivity(s_arr, params, eps=eps) * delta_i
    lambda_hf = params.alpha(z) + params.beta * s_arr + params.tau_d * contact - params.zeta_vH * s_arr * v
    lambda_fh = (
        params.rho0(z) / (1.0 + params.gamma_cr * s_arr)
        + params.tau_e * contact
        + params.zeta_vF * (1.0 - s_arr) * v
    )
    return lambda_hf, lambda_fh


def rhs_ode(
    s: jax.Array | float,
    delta_i: jax.Array | float,
    v: jax.Array | float,
    z: jax.Array | float,
    params: FrancParams,
    eps: jax.Array | float | None = None,
) -> jax.Array:
    """Full 1D continuous-time master ODE right-hand side ds/dt."""
    s_arr = jnp.asarray(s)
    return (
        mu0(s_arr, z, params)
        + monetary_sensitivity(s_arr, params, eps=eps) * delta_i
        - params.zeta_v * s_arr * (1.0 - s_arr) * v
    )


def rk4_step(
    s: jax.Array | float,
    delta_i: jax.Array | float,
    v: jax.Array | float,
    z: jax.Array | float,
    dt: float,
    params: FrancParams,
    eps: jax.Array | float | None = None,
) -> jax.Array:
    """Single explicit 4th-order Runge-Kutta step on [0, 1] with floating-point safety clip."""
    k1 = rhs_ode(s, delta_i, v, z, params, eps=eps)
    k2 = rhs_ode(s + 0.5 * dt * k1, delta_i, v, z, params, eps=eps)
    k3 = rhs_ode(s + 0.5 * dt * k2, delta_i, v, z, params, eps=eps)
    k4 = rhs_ode(s + dt * k3, delta_i, v, z, params, eps=eps)
    s_next = s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return jnp.clip(s_next, 0.0, 1.0)


@partial(jax.jit, static_argnames=("steps",))
def _scan_rk4(
    s0: jax.Array,
    delta_i: jax.Array,
    v: jax.Array,
    z: jax.Array,
    dt: float,
    steps: int,
    params: FrancParams,
) -> jax.Array:
    def body(s_curr, _):
        s_next = rk4_step(s_curr, delta_i, v, z, dt, params)
        return s_next, s_next

    _, traj = jax.lax.scan(body, s0, None, length=steps)
    return jnp.concatenate([jnp.atleast_1d(s0), traj])


def simulate_trajectory(
    s0: float | jax.Array,
    delta_i: float | jax.Array,
    v: float | jax.Array,
    z: float | jax.Array,
    params: FrancParams,
    t_max: float = 40.0,
    dt: float = 0.01,
) -> tuple[jax.Array, jax.Array]:
    """Integrate the 1D master ODE via compiled jax.lax.scan RK4."""
    steps = int(round(t_max / dt))
    t_vec = jnp.linspace(0.0, t_max, steps + 1)
    s_vec = _scan_rk4(
        jnp.asarray(s0),
        jnp.asarray(delta_i),
        jnp.asarray(v),
        jnp.asarray(z),
        dt,
        steps,
        params,
    )
    return t_vec, s_vec


def simulate_batch(
    s0_batch: jax.Array,
    delta_i_batch: jax.Array,
    v_batch: jax.Array,
    z_batch: jax.Array,
    params: FrancParams,
    t_max: float = 40.0,
    dt: float = 0.01,
) -> tuple[jax.Array, jax.Array]:
    """Vectorized batch trajectory simulation over multiple scenarios via jax.vmap."""
    steps = int(round(t_max / dt))
    t_vec = jnp.linspace(0.0, t_max, steps + 1)
    vmapped = jax.vmap(_scan_rk4, in_axes=(0, 0, 0, 0, None, None, None))
    s_batch = vmapped(s0_batch, delta_i_batch, v_batch, z_batch, dt, steps, params)
    return t_vec, s_batch
