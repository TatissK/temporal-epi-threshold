# temporal-epi-threshold

**A Structural-Spectral Framework for Epidemic Threshold Prediction on Temporal Networks**

E. Kouokam · C. Kanyou — University of Yaoundé I, Cameroon
Submitted to *Chaos: An Interdisciplinary Journal of Nonlinear Science* (AIP Publishing)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20162282.svg)](https://doi.org/10.5281/zenodo.20162282)

---

## Overview

This repository contains all code, data, and reproduction scripts for the above manuscript.
We propose three low-redundancy spectral descriptors of temporal contact networks
and two closed-form prediction formulas for the SIS epidemic threshold,
calibrated by ridge regression and validated by LOO-CV, bootstrap CI, and ablation study.

## Repository structure

```
temporal-epi-threshold/
├── README.md
├── requirements.txt
├── simulation_v3.py          # Main simulation and calibration script
├── sociopatterns_validation.py  # Empirical validation on SocioPatterns data
├── data/
│   ├── synthetic/
│   │   ├── results_v3_all.csv         # All 40 configurations (descriptors + thresholds)
│   │   ├── results_v3_MARE_summary.csv
│   │   ├── results_v3_VIF.csv
│   │   └── results_v3_robustness.csv
│   └── sociopatterns/        # Place SocioPatterns .dat files here (see below)
├── figures/
│   ├── fig1_spectral_dynamics.pdf
│   ├── fig2_correlation_VIF.pdf
│   ├── fig3_scatter.pdf
│   ├── fig4_mare_by_type.pdf
│   ├── fig5_bootstrap_robustness.pdf
│   ├── fig6_ablation.pdf
│   └── fig7_empirical_scatter.pdf
└── manuscript/
    ├── Kouokam_TemporalEpi_EN_v9.tex
    └── cover_letter_Chaos_v2.tex
```

## Reproduction

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run synthetic benchmark (reproduces Tables 2–5 and Figures 1–6)

```bash
python simulation_v3.py
```

### 3. Empirical validation on SocioPatterns data (reproduces Figure 7 and Table 6)

Download the following datasets from http://www.sociopatterns.org/datasets/
and place the decompressed `.dat` files in `data/sociopatterns/`:

| Dataset | File | Reference |
|---|---|---|
| Hospital | `tij_LH10.dat` | Vanhems et al. (2013) |
| Primary School | `tij_LyonSchool.dat` | Gemmetto et al. (2014) |
| High School | `tij_Thiers13.dat` | Fournet & Barrat (2014) |
| SFHH Conference | `tij_SFHH.dat` | Génois & Barrat (2018) |

All SocioPatterns datasets are distributed under CC BY-NC-SA licence.

Then run:

```bash
python sociopatterns_validation.py
```

## Key results

| Formula | MARE (test) | LOO-MARE | 95% CI |
|---|---|---|---|
| Form. (A) | 32.8% | 30.4% | [23.7%, 42.6%] |
| Form. (H) | 33.7% | 30.6% | [23.3%, 44.8%] |
| QMF baseline | 192.4% | 192.2% | — |

Empirical validation (HIGH SCHOOL, in-regime): Form. (H) MARE = **20.3%** vs QMF > 300%.

## Citation

```bibtex
@article{kouokam2026spectral,
  title   = {A Structural-Spectral Framework for Epidemic Threshold
             Prediction on Temporal Networks},
  author  = {Kouokam, Etienne and Kanyou, Claude},
  journal = {Chaos: An Interdisciplinary Journal of Nonlinear Science},
  year    = {2026},
  note    = {Submitted}
}
```

## Licence

Code: MIT Licence  
SocioPatterns data: CC BY-NC-SA (see http://www.sociopatterns.org)
