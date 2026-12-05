<p align="center">
  <img src="assets/sbmr_banner.png" alt="sbmr — 3D Spatial Bayesian Meta-Regression" width="100%" />
</p>

<p align="center">
  <a href="https://marivascruz.github.io/spatial-metaregression/"><img src="https://img.shields.io/badge/Interactive%203D%20Portal-LIVE-0d9488?style=for-the-badge" alt="Interactive Portal" /></a>
  <a href="https://marivascruz.github.io/spatial-metaregression/docs/spatial_metaregression_manuscript.pdf"><img src="https://img.shields.io/badge/Manuscript-PDF%20(13%20pp.)-0284c7?style=for-the-badge" alt="Manuscript PDF" /></a>
  <img src="https://img.shields.io/badge/Python-3.9%2B-3b82f6?style=for-the-badge" alt="Python" />
  <img src="https://img.shields.io/badge/License-MIT-10b981?style=for-the-badge" alt="MIT License" />
</p>

# `sbmr`: 3D Spatial Bayesian Meta-Regression on AlphaFold Protein Pockets

**`sbmr`** is a fast, calibrated, pseudocount-free Python toolkit for **Three-Dimensional Spatial Bayesian Meta-Regression** on AlphaFold protein structures — uniting **13-axis geometric cavity & druggability detection** with dual-channel rare-variant Bayesian inference to uncover missed disease loci, resolve opposing-polarity domains, and localize human genetic validation directly onto small-molecule binding pockets.

> **Interactive 4-Cohort Study Portal (44 Live 3D Structures + 3Blue1Brown Video + Manuscript):**
> 👉 **[https://marivascruz.github.io/spatial-metaregression/](https://marivascruz.github.io/spatial-metaregression/)**

---

## Why `sbmr`?

Conventional gene-burden tests and spatially flat meta-regression models collapse rare alleles across entire coding sequences, diluting localized active-site signals and canceling opposing gain- and loss-of-function domains. Building on the structure-informed rare-variant paradigm pioneered by Nason *et al.*'s **3D Neighborhood Test (3DNT)** (*medRxiv* 2026), `sbmr` introduces:

1. **13-Axis AlphaFold Pocket & Druggability Detector (`sbmr.pocket_geometry`)**
   - Numba-accelerated heavy-atom LIGSITE-style concavity scan (`8–30 ms/protein`; **163,171 pockets** across 21,686 human AlphaFold v6 PDBs; **96.6% recall within 6 Å** and **85.2% exact lining recall** on 2,375 curated UniProt active/binding-site residues).
2. **Dual-Channel `sBBMR` (Case–Control Exomes, `run_spatial_bbmr`)**
   - Exact pseudocount-free **Beta-Binomial Laplace** likelihood (exact Bernoulli on singletons), empirical-Bayes coverage-stratum offsets, and cohort multi-carrier overdispersion ($\hat{\phi}_c$).
   - **Channel A (`Pocket × AlphaMissense`):** $\psi_{i,k}^{\text{sev}} = \psi_{i,k}^{\text{3D}} \cdot x_{\text{AM},i}$ — benign missense variants inside the exact same cavity act as built-in local coverage & stratification controls!
   - **Channel B (`Pure 3D Pocket`):** $\psi_{i,k}^{\text{raw}} = \psi_{i,k}^{\text{3D}}$ — captures gain-of-function, allosteric, and protective pockets.
3. **Exact Closed-Form Random-Effects `sBGMR-RE` (Quantitative Traits, `run_spatial_bgmr`)**
   - Exact conjugate Woodbury marginal likelihood with **DerSimonian–Laird variant-level random-effects heterogeneity** ($\hat{\tau}_{\text{var},g}^2$) and mild standardized residual Winsorization ($|z_{\text{RE}}| \le 3.5$), scanning **19,009 genes and 11.92M coding variants in 50.5 seconds** at `0.0002` conditional permutation FPR (`4/18,912`, max `+2.76`) while resolving **opposing-polarity 3D pocket architectures** (`PTPN11`, `NPR2`, `FBN1`, `FGFR3`).
4. **Strict Multiplicity, Null Calibration & Multi-Allele Convergence**
   - Exact **Conditional 3D Gain** above full 3-covariate non-spatial $M_7$ ($\mathrm{LoF} + \mathrm{AM} + \mathrm{Constraint}$), low-rank 3D RBF Gaussian process, uniform-prior BMA multiplicity control across all $K_g$ cavities, **Leave-One-Variant-Out (`LOVO`)** verification, and built-in `--permute-3d` full-exome coordinate-permutation null auditing (**0.0000 conditional FPR** across 51,711 case–control pairs in Bipolar, Epilepsy, and IBD; **0 giant-gene false positives**).

---

## Installation

```bash
pip install git+https://github.com/marivascruz/sbmr.git
```

For local development & tests:
```bash
git clone https://github.com/marivascruz/sbmr.git
cd sbmr
pip install -e ".[dev]"
pytest -v
```

---

## Quickstart

### 1. Detect 3D Pockets & Druggability on Any AlphaFold Structure

```bash
sbmr detect-pockets AF-P00533-F1-model_v4.pdb.gz --top 5
```

```python
from sbmr import analyze_protein_3d

with open("AF-Q13547-F1-model_v4.pdb.gz", "rb") as f:  # e.g., HDAC3
    res = analyze_protein_3d(f.read())

for i, row in enumerate(res["pocket_stats"][:3], 1):
    print(f"Pocket #{i}: Vol={row[1]:.0f} A^3, D={row[6]:.3f}, pLDDT={row[5]:.1f}")
```

### 2. Run `sBBMR` (Case–Control) or `sBGMR` (Quantitative)

```python
from sbmr import load_pocket_cache, run_spatial_bbmr, run_spatial_bgmr

pocket_cache = load_pocket_cache("afv6_human_3d_pocket_atlas.h5")

# Case-control exomes (Bipolar, Epilepsy, IBD, etc.)
genes_cc, pockets_cc, cal_cc = run_spatial_bbmr(
    variants_3d_df, pocket_cache=pocket_cache, n_workers=8, min_variants=25
)

# Quantitative traits (Standing Height, biomarkers, etc.)
genes_qt, pockets_qt, cal_qt = run_spatial_bgmr(
    height_3d_df, pocket_cache=pocket_cache, n_workers=8, min_variants=25
)
```

Try the self-contained 5-second synthetic demo (no external files required):
```bash
python examples/quickstart_synthetic_demo.py
```

---

## Key Highlights Across Four Exome Cohorts

| Cohort | Engine | Calibration (Perm Cond FPR) | Flagship 3D Rescues & Druggable Binder Pockets |
| :--- | :--- | :--- | :--- |
| **Bipolar Disorder** (BipEx v2: 64.4k / 168.1k) | `sBBMR` | **0.0000** (`0/17,869`) • 0 giants | Top 6 exome Pocket×AM all synaptic/Ca²⁺/protease; rescues **`SPTBN4`** (`1,400 Å³`), **`ADAM10`** ($\mathrm{Zn}^{2+}$), **`HPD`** (nitisinone); fine-maps **`SHANK1`** (`1,016 Å³`, 191-aa convergence) |
| **Epilepsy** (Epi25: EPI/DEE/GGE/NAFE) | `sBBMR` | **0.0000** (`0/16,933`) • 0 giants | Rescues **7 Mendelian genes** (**`GRIN1`** `1,496 Å³` Gly688/732, `IRF2BPL`, `KCNT1`, `SCN8A`, `SCN2A`, `SETD1B`, `RHOBTB2`) + novel white-space K48 DUB **`MINDY2`** (`Cys266`/`His448`, 0 ligands) |
| **IBD** (IBD / CD / UC) | `sBBMR` | **0.0000** (`0/16,909`) • 0 giants | Rescues **`SEL1L`** (Paneth ERAD), **`WDR81`** (UC autophagy), **`AGMAT`**, protective heme **`CYP3A5`** (`Cys441`) & **`SF3B1`** (`H3B-8800`); maps **`NOD2`** ADP & **`PLCG1`** (`His335/380`) |
| **Standing Height** (826,066 WES) | `sBGMR-RE` | **0.0002** (`4/18,912`, max `+2.76`) • `TTN −0.32` • 50.5 s | Rescues **17–22 genes** led by #1 exome cond gain **`PCSK5`** (`2,056 Å³ / 15.8 Å Ø`, `LOVO +8.71`), **`ASH1L`**, **`LOX`**, **`UHRF1`** (`D=0.88`), **`NOG`**, **`DOT1L`**, **`PTCH1`**, **`GPSM2`** + **10 opposing-polarity** loci (**`PTPN11`**, vosoritide **`NPR2`**, **`FBN1`**) & **`FGFR3`** |

<p align="center">
  <img src="assets/sbmr_icon_512.png" alt="sbmr emblem" width="120" />
</p>

---

## Citation & Related Work

- **Rivas, M. A.** *Three-Dimensional Spatial Bayesian Meta-Regression on AlphaFold Structures Uncovers Missed Disease Signals.* Stanford University Department of Biomedical Data Science (2026). [Manuscript PDF](https://marivascruz.github.io/spatial-metaregression/docs/spatial_metaregression_manuscript.pdf) · [Interactive Study Portal](https://marivascruz.github.io/spatial-metaregression/)
- **Nason, E. *et al.*** *Systematic identification of disease-associated 3D neighborhoods in protein structures (3DNT).* *medRxiv* https://doi.org/10.64898/2026.05.29.26354366 (2026).
