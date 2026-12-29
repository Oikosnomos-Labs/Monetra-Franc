# Monetra Franc (Gen 0 / Paper 0)

**White-Box Structural Macro-Financial AI for Three-Region Monetary Transmission in Pure Differentiable JAX**

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![CI](https://github.com/Oikosnomos-Labs/Monetra-Franc/actions/workflows/ci.yml/badge.svg)](https://github.com/Oikosnomos-Labs/Monetra-Franc/actions/workflows/ci.yml)
[![Built with JAX](https://img.shields.io/badge/Built%20with-JAX-orange.svg)](https://github.com/jax-ml/jax)
[![Split: Zero-Leakage Temporal](https://img.shields.io/badge/Split-Zero--Leakage%202--Period-E2AC02.svg)](#strict-zero-leakage-protocol)
[![Website](https://img.shields.io/badge/Lab-oikosnomoslabs.vercel.app-111111.svg)](https://oikosnomoslabs.vercel.app)

---

## Overview

**Monetra Franc** (`Fr`) is the Paper 0 deterministic structural core from **Oikosnomos Labs** (Malang, Indonesia), built around *The Yovan–Sean Framework*. Implemented purely in differentiable **JAX** and **Optax**, it contains **only engine code, unit tests, and zero-leakage crisis benchmarks** (no black-box replacements, no plotting clutter).

Instead of replacing economic theory with opaque correlations, `Monetra Franc` embeds exact corporate balance-sheet solvency aggregation, Three-Region monetary transmission ($s_{\text{rev}} = 0.15$, $s_{\text{crit}} = 0.40$), and saddle-node bifurcation mechanics ($z_{\text{crit}} = 0.477125$) directly into `jax.jit` / `jax.lax.scan` / `jax.vmap` primitives—and optionally reinforces the analytical drift via a **theorem-safe, origin-anchored, bias-free 3-head white-box modulator MLP** ($\Delta\beta_\theta, \Delta\rho_\theta, R_{\text{res},\theta}$):

$$\frac{ds}{dt} = \mu_{\text{phys}}(s, \Delta i, v, z) + s(1-s)\left(\Delta\beta_\theta - \frac{\Delta\rho_\theta}{1 + \gamma_{\text{cr}} s} + R_{\text{res},\theta}\right)$$

Because the hidden layer is origin-anchored ($h = \tanh(x W_1 + b_1) - \tanh(b_1)$, bias-free output $W_2$), excludes $\Delta i$, and is gated by $s(1-s)$, the network **cannot collapse into a constant parameter bias** while both **M2** (exact `s_rev` & $\tilde{\Gamma}(s)$) and **M4** (Nagumo `[0, 1]` boundary invariance) hold to machine precision (`0.00e+00`) for **any** weights $\theta$. `audit_hybrid_dominance` reports `mean|ds_phys|`, `mean|ds_nn|`, `std(dβ)`, `std(dρ)`, and `||W1||`/`||W2||`.

---

## Architecture — Four Coupled Layers

```text
Input (Corporate Balance-Sheet Distress s_0 + External Shock z_t + Policy Rate Δi_t & Liquidity v_t)
   │
   ▼
Layer 01 │ franc/balance_sheet/  — Firm-level liquidity stress R_{j,t} -> aggregate fragility s_t ∈ [0, 1]
   │
   ▼
Layer 02 │ franc/physics/        — Master 1D ODE, C(s), Three-Region Γ̃(s), exact cubic & saddle-node fold
   │
   ▼
Layer 03 │ franc/data_core/      — Official FRED loader with strict train-only zero-leakage scalers
   │
   ▼
Layer 04 │ franc/analyzer/       — White-box 4-channel attribution, Optax calibration & counterfactuals
```

---

## Repository Structure

```text
Monetra-Franc/
├── README.md
├── LICENSE                        # Full Apache License 2.0
├── NOTICE                         # Open-source, FRED & World Bank data attribution
├── CITATION.cff                   # Machine-readable citation metadata
├── .zenodo.json                   # Zenodo Software archival metadata (creators & affiliation)
├── .gitignore
├── .github/
│   └── workflows/
│       └── ci.yml                 # Automated pytest + Layer-1 verification on push/PR
└── franc/
    ├── pyproject.toml
    ├── franc/
    │   ├── __init__.py
    │   ├── cli.py
    │   ├── pipeline.py
    │   ├── physics/
    │   │   ├── __init__.py
    │   │   ├── params.py          # FrancParams PyTree + softplus/sigmoid (rho0(1) > 0)
    │   │   ├── ode.py             # C(s), mu0, Gamma_tilde, RK4 (jax.lax.scan + jax.vmap)
    │   │   ├── bifurcation.py     # Exact cubic P(s;z), Vieta, Delta_3(z), z_crit, normal form
    │   │   └── residual.py        # Theorem-safe white-box residual R_theta(s,z,v) & dominance audit
    │   ├── balance_sheet/
    │   │   ├── __init__.py
    │   │   └── aggregator.py      # R_{j,t} -> s_t (exact indicator & differentiable sigmoid)
    │   └── data_core/
    │       ├── __init__.py
    │       └── fred_loader.py     # FRED + World Bank Global South loaders (country-disjoint & temporal)
    │   └── analyzer/
    │       ├── __init__.py
    │       ├── regime.py          # Active Region I/II/III detector & 4-channel drift attribution
    │       └── calibrate.py       # Single/multi-episode & hybrid Optax AdamW calibration
    ├── benchmarks/
    │   ├── README.md
    │   ├── test_franc_lapisan1.py # Standalone Layer-1 mathematical audit (M2, M5, M7, M8)
    │   ├── bench_us2008_gfc.py    # Strict zero-leakage US 2008 GFC (Bernanke era) benchmark
    │   ├── bench_multi_crisis.py  # 5-year multi-crisis zero-leakage suite (US, Italy, Indonesia)
    │   └── bench_global_hybrid.py # Country-disjoint Global South hybrid benchmark (IND,BRA,MEX,CHL -> IDN,ZAF)
    ├── notebooks/
    │   └── README.md
    └── tests/
        ├── test_physics.py        # M2–M8 invariants & jax.grad finiteness (CPU/GPU f64 & TPU f32 safe)
        ├── test_hybrid.py         # Theorem-safe hybrid M2/M4 invariance, training smoke & EM zero-leakage
        ├── test_balance_sheet.py  # M1 equivalence & differentiable xi gradient
        └── test_smoke.py          # Pipeline, Optax smoke & future-shock zero-leakage invariance test
```

---

## Strict Zero-Leakage Protocol

Analogous to homology-disjoint evaluation in molecular benchmarks, **`bench_us2008_gfc.py`** enforces a strict 2-period temporal split on **6 official FRED series** (`DRBLACBS`, `DRSFRMACBS`, `FEDFUNDS`, `WALCL`, `DRTSCILM`, `EXCSRESNS`):

| Split | Period | Role |
| :--- | :--- | :--- |
| **`TRAIN` (Pre-Lehman)** | `1991-Q1 .. 2008-Q2` (`70` quarters, incl. 1991 & 2001 Dot-Com corporate cycles) | All scalers (`fed_neutral`, `walcl_base`) and Optax parameters are fit **exclusively** here. Uses direct zero-magic-number FRED proportions (`s = DRBLACBS / 100`, `z = max(DRTSCILM, 0) / 100`, `v = 0` pre-Dec 2002). |
| **`UNSEEN TEST` (Post-Lehman)** | `2008-Q3 .. 2012-Q4` (`18` quarters) | Parameters and scalers are **frozen**. Evaluated via forward rollout (`r`, `ρ`, `RMSE`, `MAE`, observed vs. predicted peak), independent `Excess Reserves` checks, and `v_t = 0` vs. official Fed balance-sheet (`WALCL`) counterfactuals. |

Zero-leakage is mathematically enforced by `tests/test_smoke.py::test_zero_leakage_scaler_invariance_to_future_shocks`, which verifies that multiplying all future test data by `10×` produces **bit-for-bit identical** scalers and training arrays.

---

## Quickstart (Google Colab / CPU / GPU / TPU)

```bash
git clone https://github.com/Oikosnomos-Labs/Monetra-Franc.git
cd Monetra-Franc/franc
pip install -e ".[dev]"

# 1. Automated mathematical & zero-leakage verification suite (CPU/GPU recommended for float64)
pytest

# 2. Layer-1 standalone audit (M1–M8)
python benchmarks/test_franc_lapisan1.py

# 3. Strict zero-leakage US 2008 GFC benchmark (fetches official FRED CSVs & caches to data/fred_cache)
python benchmarks/bench_us2008_gfc.py

# 4. Multi-crisis 5-year zero-leakage suite (US 2001, US 2008, Italy Eurozone, Indonesia Taper Tantrum + 2020 diagnostics)
python benchmarks/bench_multi_crisis.py

# 5. Global-South-First country-disjoint White-Box Hybrid benchmark (TRAIN: IND, BRA, MEX, CHL -> UNSEEN: IDN, ZAF)
python benchmarks/bench_global_hybrid.py
```

Default continuous forecast horizon is **`t_max = 5.0` years** (aligned with real financial cycles; `M8` analytical test explicitly uses `t_max = 35.0`).

*TPU Note:* `Monetra Franc` runs natively on TPU (`float32`). Exact `float64` tolerances (`1e-12` / `1e-9`) are enforced automatically on CPU/GPU and relaxed gracefully to `1e-6` on TPU hardware.

---

## Attribution & License

* Source code is released under the **Apache License 2.0** ([`LICENSE`](LICENSE)). See [`NOTICE`](NOTICE) for full open-source, FRED, and World Bank Open Data attribution.
* Citation metadata is provided in [`CITATION.cff`](CITATION.cff) (GitHub **"Cite this repository"** ready) and [`.zenodo.json`](.zenodo.json) (Zenodo Software archival metadata).
* AI-assisted development tools were used for code scaffolding and documentation formatting; all mathematical formulations, symbolic/numerical invariants (`M1–M8`), zero-leakage protocols, and empirical benchmarks were independently audited and verified by the authors.
* **Oikosnomos Labs** is an independent research laboratory and is not affiliated with or endorsed by Google, DeepMind, the Federal Reserve System, or the World Bank Group.

---

## Maintainers

Developed at **[Oikosnomos Labs](https://oikosnomoslabs.vercel.app)** (Malang, Indonesia) by:
* **Sean Aaron Orlando** — Mathematical Foundations & Analytical Theory Lead
* **Yovan Fabiano Maitlen** — Founder, Chief AI/Economics Architect & Pure JAX Systems Lead
