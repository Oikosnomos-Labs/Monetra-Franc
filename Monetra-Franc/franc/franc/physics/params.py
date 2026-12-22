"""Structural parameter PyTree and positivity-preserving reparameterization."""

from __future__ import annotations

from typing import NamedTuple
import jax
import jax.numpy as jnp


class FrancParams(NamedTuple):
    """Calibrated baseline parameters for Monetra Franc (Paper 0, time unit: years)."""

    alpha0: jax.Array | float = 0.005      # Baseline healthy-to-distressed rate (yr^-1)
    delta_zH: jax.Array | float = 0.010    # External shock sensitivity on distress inflow (yr^-1)
    beta: jax.Array | float = 0.36         # Trade-credit + bank-rollover contagion (yr^-1)
    rho0_base: jax.Array | float = 0.78    # Baseline recovery rate at z=0, s=0 (yr^-1)
    delta_zF: jax.Array | float = 0.15     # External shock erosion on recovery rate (yr^-1)
    gamma_cr: jax.Array | float = 7.5      # Credit rationing saturation parameter
    tau_d: jax.Array | float = 0.06        # Domestic floating-debt rate sensitivity (yr^-1 / pp)
    tau_e: jax.Array | float = 0.34        # FX / imported-input rate sensitivity (yr^-1 / pp)
    s_crit: jax.Array | float = 0.40       # Credit network connectivity threshold
    eps: jax.Array | float = 0.025         # Logistic transition sharpness
    zeta_vH: jax.Array | float = 0.15      # Structural protection weight on inflow (yr^-1)
    zeta_vF: jax.Array | float = 0.35      # Structural restructuring weight on outflow (yr^-1)

    @property
    def zeta_v(self) -> jax.Array:
        return jnp.asarray(self.zeta_vH) + jnp.asarray(self.zeta_vF)

    @property
    def s_rev(self) -> jax.Array:
        return jnp.asarray(self.tau_d) / (jnp.asarray(self.tau_d) + jnp.asarray(self.tau_e))

    def alpha(self, z: jax.Array | float) -> jax.Array:
        return jnp.asarray(self.alpha0) + jnp.asarray(self.delta_zH) * jnp.asarray(z)

    def rho0(self, z: jax.Array | float) -> jax.Array:
        return jnp.asarray(self.rho0_base) - jnp.asarray(self.delta_zF) * jnp.asarray(z)


def baseline_params() -> FrancParams:
    """Return baseline Paper 0 parameters as JAX arrays."""
    return FrancParams(
        alpha0=jnp.asarray(0.005),
        delta_zH=jnp.asarray(0.010),
        beta=jnp.asarray(0.36),
        rho0_base=jnp.asarray(0.78),
        delta_zF=jnp.asarray(0.15),
        gamma_cr=jnp.asarray(7.5),
        tau_d=jnp.asarray(0.06),
        tau_e=jnp.asarray(0.34),
        s_crit=jnp.asarray(0.40),
        eps=jnp.asarray(0.025),
        zeta_vH=jnp.asarray(0.15),
        zeta_vF=jnp.asarray(0.35),
    )


def _inv_softplus(y: jax.Array | float, min_pos: float = 1e-6) -> jax.Array:
    """Numerically safe inverse of softplus(x) + min_pos."""
    y_safe = jnp.maximum(jnp.asarray(y) - min_pos, 1e-6)
    return jnp.where(y_safe > 20.0, y_safe, jnp.log(jnp.expm1(y_safe)))


def _inv_sigmoid(y: jax.Array | float) -> jax.Array:
    """Numerically safe logit inverse of sigmoid(x)."""
    y_safe = jnp.clip(jnp.asarray(y), 1e-6, 1.0 - 1e-6)
    return jnp.log(y_safe / (1.0 - y_safe))


def raw_to_structural(raw: FrancParams, min_pos: float = 1e-6) -> FrancParams:
    """Map unconstrained parameters to strictly valid structural parameters.

    Enforces:
      - All rate/sensitivity parameters strictly positive via softplus(x) + min_pos.
      - s_crit strictly inside (0, 1) via sigmoid.
      - rho0(1) = rho0_base - delta_zF > 0 strictly via rho0_base = delta_zF + pos(raw.rho0_base).
    """
    pos = lambda x: jax.nn.softplus(x) + min_pos
    delta_zF = pos(raw.delta_zF)
    rho0_base = delta_zF + pos(raw.rho0_base)
    return FrancParams(
        alpha0=pos(raw.alpha0),
        delta_zH=pos(raw.delta_zH),
        beta=pos(raw.beta),
        rho0_base=rho0_base,
        delta_zF=delta_zF,
        gamma_cr=pos(raw.gamma_cr),
        tau_d=pos(raw.tau_d),
        tau_e=pos(raw.tau_e),
        s_crit=jax.nn.sigmoid(raw.s_crit),
        eps=pos(raw.eps),
        zeta_vH=pos(raw.zeta_vH),
        zeta_vF=pos(raw.zeta_vF),
    )


def structural_to_raw(params: FrancParams, min_pos: float = 1e-6) -> FrancParams:
    """Exact inverse of raw_to_structural for warm-started Optax optimization."""
    inv_pos = lambda y: _inv_softplus(y, min_pos=min_pos)
    rho0_margin = jnp.asarray(params.rho0_base) - jnp.asarray(params.delta_zF)
    return FrancParams(
        alpha0=inv_pos(params.alpha0),
        delta_zH=inv_pos(params.delta_zH),
        beta=inv_pos(params.beta),
        rho0_base=inv_pos(rho0_margin),
        delta_zF=inv_pos(params.delta_zF),
        gamma_cr=inv_pos(params.gamma_cr),
        tau_d=inv_pos(params.tau_d),
        tau_e=inv_pos(params.tau_e),
        s_crit=_inv_sigmoid(params.s_crit),
        eps=inv_pos(params.eps),
        zeta_vH=inv_pos(params.zeta_vH),
        zeta_vF=inv_pos(params.zeta_vF),
    )
