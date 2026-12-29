"""Layer-1 standalone verification benchmark for Monetra Franc (Modules M2, M5, M7, M8).

Adapts numerical tolerances automatically between float64 (CPU/GPU) and float32 (TPU).
"""

import jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp

from franc import (
    baseline_params,
    cubic_coeffs,
    explain_state,
    interior_equilibria,
    rk4_step,
    saddle_node_normal_form,
    simulate_trajectory,
)


def main() -> None:
    is_f64 = jnp.asarray(1.0).dtype == jnp.float64
    tol_tight = 1e-12 if is_f64 else 1e-6
    tol_rk4 = 1e-9 if is_f64 else 1e-6

    p = baseline_params()
    dtype_label = "float64" if is_f64 else "float32 (TPU-safe)"
    print("=== Monetra Franc (Gen 0 / Paper 0) — Layer 1 Verification ===")
    print(f"JAX: {jax.__version__} | Devices: {jax.devices()} | Precision: {dtype_label}")

    assert abs(float(p.s_rev) - 0.15) < tol_tight
    print(f"[M2 PASS] s_rev = {float(p.s_rev):.6f}")

    c3, c2, c1, c0 = [float(x) for x in cubic_coeffs(0.05, p)]
    eqs = interior_equilibria(0.05, p)
    assert abs((c3 + c2 + c1 + c0) + float(p.rho0(0.05))) < tol_tight
    assert abs(sum(eqs) - 0.851389) < 1e-6
    print(f"[M5 PASS] Equilibria(z=0.05) = {[round(x, 6) for x in eqs]} | Vieta = {sum(eqs):.6f}")

    nf = saddle_node_normal_form(p)
    assert abs(nf["z_crit"] - 0.477125) < 1e-5
    assert abs(nf["s_turn"] - 0.072149) < 1e-5
    print(f"[M7 PASS] z_crit = {nf['z_crit']:.6f} | s_turn = {nf['s_turn']:.6f} | scale = {nf['scaling_const']:.6f}")

    s1 = float(rk4_step(0.18, -2.0, 0.0, 0.05, dt=0.01, params=p))
    assert abs(s1 - 0.1800201986) < tol_rk4
    _, traj = simulate_trajectory(0.18, -2.0, 0.0, 0.05, p, t_max=35.0, dt=0.01)
    assert abs(float(traj[-1]) - 0.612692) < 1e-4
    print(f"[M8 PASS] RK4 1-step = {s1:.10f} | Region IIa s(35) = {float(traj[-1]):.6f}")

    rep = explain_state(0.18, -2.0, 0.0, 0.05, p)
    print(f"[EXPLAIN] {rep['regime']} | ds/dt = {rep['ds_dt']:+.6f} | margin = {rep['basin_safety_margin']:.6f}")


if __name__ == "__main__":
    main()
