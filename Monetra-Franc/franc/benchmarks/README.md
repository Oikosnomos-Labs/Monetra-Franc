# Monetra Franc Benchmarks

- `test_franc_lapisan1.py` — Layer-1 mathematical & invariant audit (`M1–M8`).
- `bench_us2008_gfc.py` — Historical crisis calibration & counterfactual benchmark (US 2008 GFC, Bernanke era).
- `bench_multi_crisis.py` — Multi-crisis 5-year zero-leakage suite (US 2001 Dot-Com, US 2008 GFC, Italy Eurozone Debt Crisis, Indonesia 2013–17 Taper Tantrum, plus Indonesia 2020–24 & US 2020–24 COVID boundary diagnostics).
- `bench_global_hybrid.py` — Global-South-First country-disjoint White-Box Hybrid benchmark (`TRAIN: IND, BRA, MEX, CHL` → `UNSEEN HOLDOUT: IDN, ZAF`). Compares Zero-Shot Baseline vs. Pure Physics Multi-EM Fit vs. White-Box Hybrid JAX AI (`mu_phys + s(1-s) * R_theta(s, z, v)`) with post-training M2/M4 theorem & drift-dominance audits.
