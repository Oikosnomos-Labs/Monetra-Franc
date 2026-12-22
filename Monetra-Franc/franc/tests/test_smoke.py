"""End-to-end smoke tests for analyzer, Optax calibration, pipeline, and zero-leakage splitting."""

import jax
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from franc import (
    baseline_params,
    compare_actual_vs_no_structural,
    fit_episode,
    rollout_episode,
    run_counterfactual_grid,
    run_regime_diagnosis,
)
from franc.data_core import normalize_gfc_panel_zero_leakage


def test_smoke_diagnosis_and_counterfactuals():
    rep = run_regime_diagnosis(s=0.18, delta_i=-2.0, v=0.0, z=0.05)
    assert rep["regime"] == "Region II: Sign-Reversal"
    assert rep["ds_dt"] > 0.0

    grid = run_counterfactual_grid(s0=0.24, z=0.05, delta_i_grid=[0.0, 2.0], v_grid=[0.0, 0.20])
    assert grid["terminal_s"].shape == (2,)
    assert float(grid["terminal_s"][1]) < float(grid["terminal_s"][0])


def test_smoke_optax_calibration_on_synthetic_episode():
    p = baseline_params()
    di_seq = jnp.array([-0.5, -1.5, -2.0, -2.0, -1.5, -1.0, 0.0, 0.0])
    v_seq = jnp.array([0.0, 0.0, 0.1, 0.4, 0.4, 0.25, 0.1, 0.0])
    z_seq = jnp.array([0.05, 0.25, 0.45, 0.50, 0.35, 0.20, 0.10, 0.05])
    s_obs = rollout_episode(p, 0.06, di_seq, v_seq, z_seq, dt_step=0.25)

    fitted, metrics = fit_episode(s_obs, di_seq, v_seq, z_seq, steps=40, lr=1e-2)
    assert metrics["rmse"] < 0.05
    cmp = compare_actual_vs_no_structural(fitted, float(s_obs[0]), di_seq, v_seq, z_seq)
    assert float(cmp["s_no_structural"][-1]) > float(cmp["s_actual_policy"][-1])


def test_zero_leakage_scaler_invariance_to_future_shocks():
    """Verify mathematically that perturbing future test data by 10x never changes scalers or train."""
    dates = [f"{yr}-{mo}-01" for yr in range(2006, 2011) for mo in ("01", "04", "07", "10")]
    n = len(dates)
    drblacbs_a = np.linspace(1.1, 4.5, n)
    drsfrmacbs_a = np.linspace(1.6, 10.2, n)
    fedfunds_a = np.linspace(5.0, 0.15, n)
    walcl_a = np.linspace(850_000.0, 2_400_000.0, n)
    walcl_a[:4] = np.nan  # Mimic pre-Dec 2002 missing WALCL observations
    sloos_a = np.linspace(5.0, 80.0, n)
    excsres_a = np.linspace(1_500.0, 1_100_000.0, n)

    split_date = "2008-07-01"
    test_mask = np.asarray([d >= split_date for d in dates], dtype=bool)

    drblacbs_b = drblacbs_a.copy()
    drsfrmacbs_b = drsfrmacbs_a.copy()
    fedfunds_b = fedfunds_a.copy()
    walcl_b = walcl_a.copy()
    sloos_b = sloos_a.copy()
    drblacbs_b[test_mask] *= 10.0
    drsfrmacbs_b[test_mask] *= 10.0
    fedfunds_b[test_mask] *= 10.0
    walcl_b[test_mask] *= 10.0
    sloos_b[test_mask] *= 10.0

    panel_a = normalize_gfc_panel_zero_leakage(
        dates, drblacbs_a, drsfrmacbs_a, fedfunds_a, walcl_a, sloos_a, excsres_a, split_date=split_date
    )
    panel_b = normalize_gfc_panel_zero_leakage(
        dates, drblacbs_b, drsfrmacbs_b, fedfunds_b, walcl_b, sloos_b, excsres_a, split_date=split_date
    )

    assert panel_a["scalers"] == panel_b["scalers"]
    assert np.all(panel_a["train"]["v_struct"][:4] == 0.0)
    for key in ("s_obs", "delta_i", "v_struct", "z_shock"):
        assert np.array_equal(panel_a["train"][key], panel_b["train"][key])


def test_zero_leakage_pre_walcl_episode_2001():
    """Verify pre-Dec 2002 episodes (all-NaN WALCL in train) return v_struct=0 and preserve zero-leakage."""
    dates = [f"{yr}-{mo}-01" for yr in range(1998, 2003) for mo in ("01", "04", "07", "10")]
    n = len(dates)
    drblacbs = np.linspace(1.5, 3.8, n)
    drsfrmacbs = np.linspace(1.8, 2.6, n)
    fedfunds = np.linspace(5.5, 1.2, n)
    walcl = np.full(n, np.nan)
    sloos = np.linspace(5.0, 55.0, n)
    excsres = np.linspace(1_000.0, 2_000.0, n)

    split_date = "2000-07-01"
    test_mask = np.asarray([d >= split_date for d in dates], dtype=bool)
    drblacbs_b = drblacbs.copy()
    sloos_b = sloos.copy()
    drblacbs_b[test_mask] *= 10.0
    sloos_b[test_mask] *= 10.0

    panel_a = normalize_gfc_panel_zero_leakage(
        dates, drblacbs, drsfrmacbs, fedfunds, walcl, sloos, excsres, split_date=split_date
    )
    panel_b = normalize_gfc_panel_zero_leakage(
        dates, drblacbs_b, drsfrmacbs, fedfunds, walcl, sloos_b, excsres, split_date=split_date
    )

    assert np.isnan(panel_a["scalers"]["walcl_base_musd"])
    assert panel_a["scalers"]["fed_neutral_pct"] == panel_b["scalers"]["fed_neutral_pct"]
    assert np.all(panel_a["full"]["v_struct"] == 0.0)
    for key in ("s_obs", "delta_i", "v_struct", "z_shock"):
        assert np.array_equal(panel_a["train"][key], panel_b["train"][key])
