# Reproduction Guide

This file describes how to reproduce all numerical results, tables, and figures
from the manuscript "A Structural-Spectral Framework for Epidemic Threshold
Prediction on Temporal Networks" (Kouokam & Kanyou, submitted to *Chaos*, 2026).

---

## Environment

- Python 3.10 or later
- Dependencies listed in `code/requirements.txt`

Install with:
```bash
pip install -r code/requirements.txt
```

Tested on Ubuntu 22.04 and macOS 13.  
Estimated total runtime: ~15 minutes (synthetic) + ~30 minutes (empirical).

---

## Part 1 — Synthetic benchmark (Tables 2–5, Figures 1–6)

Run from the root of this package:

```bash
python code/simulation_v3.py
```

This script:
1. Generates 40 temporal network configurations (5 classes × 8 configs)
2. Estimates epidemic thresholds via susceptibility-peak Algorithm 1
3. Calibrates Form.(A), Form.(M), Form.(H) by log-space ridge regression
4. Produces stratified train/test split (25/15), LOO-CV, 500-sample bootstrap CI
5. Runs ablation study and robustness analysis (μ ∈ {0.3, 0.5, 0.7})
6. Saves all results to `data/synthetic/` and figures to `figures/`

**Expected outputs:**
- `data/synthetic/results_v3_all.csv` — all 40 configurations
- `data/synthetic/results_v3_MARE_summary.csv` — Table 3 (MARE summary)
- `data/synthetic/results_v3_VIF.csv` — Table 2 (VIF analysis)
- `data/synthetic/results_v3_robustness.csv` — Table 5 (robustness)
- `figures/fig1_spectral_dynamics.pdf` — Figure 1
- `figures/fig2_correlation_VIF.pdf` — Figure 2
- `figures/fig3_scatter.pdf` — Figure 3
- `figures/fig4_mare_by_type.pdf` — Figure 4
- `figures/fig5_bootstrap_robustness.pdf` — Figure 5
- `figures/fig6_ablation.pdf` — Figure 6

Pre-computed results are already included in `data/synthetic/` for reference.

---

## Part 2 — Empirical validation (Table 6, Figure 7)

### Step 2a — Download SocioPatterns data

The SocioPatterns datasets are distributed under CC BY-NC-SA and cannot be
redistributed here. Download the following files from
http://www.sociopatterns.org/datasets/ and decompress them into
`data/sociopatterns/`:

| Dataset | File to download | Rename to |
|---|---|---|
| Hospital (Lyon) | `tij_hospital.dat_.gz` | `tij_LH10.dat` |
| Primary School (Lyon) | `primaryschool.csv.gz` | `tij_LyonSchool.dat` |
| High School (Marseille) | `High-School_data_2013.csv.gz` | `tij_Thiers13.dat` |
| SFHH Conference | `ht09_contact_list.dat_.gz` | `tij_SFHH.dat` |

### Step 2b — Run empirical validation

```bash
python code/sociopatterns_validation.py
```

This script applies Form.(A) and Form.(H) **without re-calibration** to
each empirical dataset and reports MARE against the simulated threshold.

**Expected outputs:**
- `data/empirical/empirical_validation.csv` — Table 6
- `figures/fig7_empirical_scatter.pdf` — Figure 7

Pre-computed results for HOSPITAL, HIGH SCHOOL, and SFHH CONF are already
included in `data/empirical/empirical_validation.csv`.

---

## Calibrated coefficients (from Part 1)

The following coefficients are hard-coded in `sociopatterns_validation.py`
(calibrated on the 25-configuration training set, ridge λ_r = 0.05):

| Formula | Coefficients |
|---|---|
| Form.(A) | [−2.4624, 0.1977, 0.1318, 0.0583] |
| Form.(H) | [−2.0321, 0.2001, 0.0466] |

These match the values reported in Table 4 of the manuscript.

---

## Contact

Etienne Kouokam — etienne.kouokam@facsciences-uy1.cm  
ORCID: 0000-0002-4064-0200
