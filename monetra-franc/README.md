# Monetra Franc (Gen 0 / Paper 0)

**Pure JAX White-Box Engine for Three-Region Monetary Transmission & Real-Sector Fragility**

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Built with JAX](https://img.shields.io/badge/Built%20with-JAX-orange.svg)](https://github.com/jax-ml/jax)
[![Status: Starter Scaffold](https://img.shields.io/badge/Status-Starter%20Scaffold-E2AC02.svg)](#repository-structure)
[![Website](https://img.shields.io/badge/Lab-oikosnomoslabs.vercel.app-111111.svg)](https://oikosnomoslabs.vercel.app)

---

## Overview

**Monetra Franc** (`Fr`) is the Paper 0 deterministic structural core of **Oikosnomos Labs** (*The Yovan–Sean Framework*), built in pure differentiable **JAX**. It models real-sector corporate balance-sheet fragility ($s_t \in [0, 1]$), Three-Region monetary transmission ($s_{\text{rev}}$, $s_{\text{crit}}$), and saddle-node bifurcation dynamics ($z_{\text{crit}}$).

> **Note:** All `.py` files in this starter repository are intentionally empty placeholders ready to be implemented step-by-step.

---

## Repository Structure

```text
monetra-franc/
├── pyproject.toml
├── README.md
├── LICENSE
├── .gitignore
├── src/
│   └── monetra_franc/
│       ├── __init__.py          # (starter) Public API
│       ├── params.py            # (starter) FrancParams PyTree + softplus reparameterization
│       ├── micro_aggregator.py  # (starter) Corporate balance sheets -> R_{j,t} -> s_t
│       ├── ode.py               # (starter) Master 1D ODE, C(s), Gamma_tilde(s), RK4 (jax.lax.scan + vmap)
│       ├── bifurcation.py       # (starter) Exact cubic P(s;z), Vieta, Delta_3(z), z_crit, normal form
│       ├── explain.py           # (starter) Active regime detector & 4-channel drift attribution
│       └── calibrate.py         # (starter) Optax calibration for illustrative crisis episodes
├── scripts/
│   ├── generate_figures.py      # (starter) Render Paper 0 vector PDF figures (Fig. 1–4) from Pure JAX
│   └── real_case_audit.py       # (starter) Real crisis case calibration & counterfactuals (Fig. 5)
├── tests/
│   └── test_franc_invariants.py # (starter) Automated pytest lock for verified modules M1–M8
├── data/                        # Historical crisis panel inputs
├── figures/                     # Output publication vector PDFs
├── notebooks/                   # Interactive & Colab notebooks
└── docs/                        # Technical notes
```

---

## Installation

```bash
pip install -e ".[dev]"
```

---

## Maintainers

Developed at **[Oikosnomos Labs](https://oikosnomoslabs.vercel.app)** (Malang, Indonesia) by:
* **Yovan F. Maitlen** — Founder, Chief AI/Economics Architect & Pure JAX Systems Lead
* **Sean Aaron. O** — Mathematical Foundations & Analytical Theory Lead
