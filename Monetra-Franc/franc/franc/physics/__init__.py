"""Core deterministic physics laws for Monetra Franc (Paper 0)."""

from franc.physics.params import FrancParams, baseline_params, raw_to_structural, structural_to_raw
from franc.physics.ode import (
    connectivity,
    mu0,
    monetary_sensitivity,
    transition_rates,
    rhs_ode,
    rk4_step,
    simulate_trajectory,
    simulate_batch,
)
from franc.physics.bifurcation import (
    cubic_coeffs,
    cubic_discriminant,
    interior_equilibria,
    find_z_crit,
    safety_margin,
    saddle_node_normal_form,
)
from franc.physics.residual import (
    ResidualNetParams,
    init_residual_params,
    residual_components,
    residual_rate,
    rhs_hybrid,
    rk4_step_hybrid,
    rollout_hybrid_episode,
    audit_hybrid_dominance,
)

__all__ = [
    "FrancParams",
    "baseline_params",
    "raw_to_structural",
    "structural_to_raw",
    "connectivity",
    "mu0",
    "monetary_sensitivity",
    "transition_rates",
    "rhs_ode",
    "rk4_step",
    "simulate_trajectory",
    "simulate_batch",
    "cubic_coeffs",
    "cubic_discriminant",
    "interior_equilibria",
    "find_z_crit",
    "safety_margin",
    "saddle_node_normal_form",
    "ResidualNetParams",
    "init_residual_params",
    "residual_components",
    "residual_rate",
    "rhs_hybrid",
    "rk4_step_hybrid",
    "rollout_hybrid_episode",
    "audit_hybrid_dominance",
]
