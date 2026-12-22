"""White-box regime classification and 4-channel drift attribution."""

from __future__ import annotations

from franc.physics.bifurcation import find_z_crit, safety_margin
from franc.physics.ode import connectivity, monetary_sensitivity, mu0, rhs_ode
from franc.physics.params import FrancParams


def classify_regime(s: float, params: FrancParams) -> str:
    """Classify real-sector fragility s into Region I, Boundary, II, or III."""
    s_rev = float(params.s_rev)
    s_crit = float(params.s_crit)
    if abs(s - s_rev) < 1e-9:
        return "Boundary (s = s_rev): Neutral"
    if s < s_rev:
        return "Region I: Normal Transmission"
    if s < s_crit:
        return "Region II: Sign-Reversal"
    return "Region III: Credit Freeze"


def explain_state(
    s: float,
    delta_i: float,
    v: float,
    z: float,
    params: FrancParams,
) -> dict[str, float | str]:
    """Return a transparent white-box decomposition of ds/dt and regime margins."""
    s_rev = float(params.s_rev)
    s_crit = float(params.s_crit)
    z_crit = float(find_z_crit(params))

    inflow_drift = float((1.0 - s) * (params.alpha(z) + params.beta * s))
    recovery_drift = float(-(params.rho0(z) * s) / (1.0 + params.gamma_cr * s))
    monetary_drift = float(monetary_sensitivity(s, params) * delta_i)
    structural_drift = float(-params.zeta_v * s * (1.0 - s) * v)

    return {
        "regime": classify_regime(s, params),
        "s": float(s),
        "ds_dt": float(rhs_ode(s, delta_i, v, z, params)),
        "connectivity_C_s": float(connectivity(s, params)),
        "gamma_tilde": float(monetary_sensitivity(s, params)),
        "distance_to_s_rev": float(s_rev - s),
        "distance_to_s_crit": float(s_crit - s),
        "z_crit": z_crit,
        "distance_to_z_crit": float(z_crit - z),
        "basin_safety_margin": float(safety_margin(z, params)),
        "channel_inflow_contagion": inflow_drift,
        "channel_bank_recovery": recovery_drift,
        "channel_monetary_policy": monetary_drift,
        "channel_structural_reform": structural_drift,
        "autonomous_mu0": float(mu0(s, z, params)),
    }
