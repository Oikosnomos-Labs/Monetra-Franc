"""Exact cubic equilibrium solver and saddle-node bifurcation analysis (Paper 0, Section 4)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from franc.physics.params import FrancParams


def cubic_coeffs(z: jax.Array | float, params: FrancParams) -> jax.Array:
    """Return [c3, c2, c1, c0] of exact numerator polynomial P(s; z) = 0."""
    a = params.alpha(z)
    r = params.rho0(z)
    c3 = -params.beta * params.gamma_cr
    c2 = params.gamma_cr * (params.beta - a) - params.beta
    c1 = params.beta - a + a * params.gamma_cr - r
    c0 = a
    return jnp.stack([c3, c2, c1, c0])


def cubic_discriminant(z: jax.Array | float, params: FrancParams) -> jax.Array:
    """Exact cubic discriminant Delta_3(z) of P(s; z) = 0."""
    A, B, C, D = cubic_coeffs(z, params)
    return (
        18.0 * A * B * C * D
        - 4.0 * (B**3) * D
        + (B**2) * (C**2)
        - 4.0 * A * (C**3)
        - 27.0 * (A**2) * (D**2)
    )


def interior_equilibria(z: float, params: FrancParams) -> list[float]:
    """Return sorted real equilibria of mu_0(s, z) = 0 inside (0, 1) using float64 roots."""
    coeffs = np.asarray(cubic_coeffs(z, params), dtype=np.float64)
    roots = np.roots(coeffs)
    real_roots = [
        float(rt.real)
        for rt in roots
        if abs(rt.imag) < 1e-8 and 0.0 < rt.real < 1.0
    ]
    return sorted(real_roots)


@jax.jit
def find_z_crit(params: FrancParams, z_lo: float = 0.0, z_hi: float = 1.0) -> jax.Array:
    """Locate lower-fold saddle-node bifurcation z_crit via jax.lax.fori_loop bisection."""
    def body(_, state):
        lo, hi = state
        mid = 0.5 * (lo + hi)
        is_pos = cubic_discriminant(mid, params) > 0.0
        return jnp.where(is_pos, mid, lo), jnp.where(is_pos, hi, mid)

    lo_f, hi_f = jax.lax.fori_loop(0, 90, body, (jnp.asarray(z_lo), jnp.asarray(z_hi)))
    return 0.5 * (lo_f + hi_f)


def safety_margin(z: float, params: FrancParams) -> float:
    """Return basin safety margin Delta s*(z) = s_2*(z) - s_1*(z) when >= 2 roots exist, else 0.0."""
    eqs = interior_equilibria(z, params)
    return (eqs[1] - eqs[0]) if len(eqs) >= 2 else 0.0


def saddle_node_normal_form(params: FrancParams) -> dict[str, float]:
    """Compute exact saddle-node fold (s_turn, z_crit) and normal form coefficients."""
    z_c = float(find_z_crit(params))
    c3, c2, c1, _ = [float(x) for x in cubic_coeffs(z_c, params)]
    deriv_roots = np.roots([3.0 * c3, 2.0 * c2, c1])
    s_turn = float(min(rt.real for rt in deriv_roots if 0.0 < rt.real < 1.0))

    g = float(params.gamma_cr)
    r_c = float(params.rho0(z_c))
    a_z = (1.0 - s_turn) * float(params.delta_zH) + (float(params.delta_zF) * s_turn) / (1.0 + g * s_turn)
    mu_ss = -2.0 * float(params.beta) + (2.0 * r_c * g) / ((1.0 + g * s_turn) ** 3)
    b_uu = 0.5 * mu_ss
    return {
        "z_crit": z_c,
        "s_turn": s_turn,
        "a_z": a_z,
        "b_uu": b_uu,
        "scaling_const": float(2.0 * np.sqrt(a_z / b_uu)),
    }
