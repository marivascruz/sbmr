#!/usr/bin/env python3
"""
Quickstart Demo for sbmr:
  1. Synthetic Case-Control Exome (`run_spatial_bbmr`) demonstrating how a localized
     3D binding pocket rescues a signal diluted across a large protein while null genes stay < 0.
  2. Synthetic Quantitative Trait (`run_spatial_bgmr`) demonstrating BOTH rescued pocket
     discovery AND opposing-polarity 3D pocket resolution (+SD pocket vs -SD pocket).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from sbmr import run_spatial_bbmr, run_spatial_bgmr


def make_synthetic_protein_coords(rng: np.random.Generator, n_var: int = 120):
    """Create 3D coordinates with two distinct folded domains centered at (-18,0,0) and (+18,0,0)."""
    half = n_var // 2
    c1 = rng.normal(loc=[-18.0, 0.0, 0.0], scale=5.5, size=(half, 3))
    c2 = rng.normal(loc=[18.0, 0.0, 0.0], scale=5.5, size=(n_var - half, 3))
    xyz = np.vstack([c1, c2]).astype(np.float32)
    aa_pos = np.arange(1, n_var + 1, dtype=np.int32)
    return xyz, aa_pos


def demo_sbbmr():
    rng = np.random.default_rng(2026)
    rows = []
    # 18 null genes + 1 localized-pocket risk gene (10 pathogenic alleles inside pocket #1)
    for g_idx in range(19):
        gene = "POCKET_RESCUE" if g_idx == 0 else f"NULL_GENE_{g_idx:02d}"
        xyz, aa = make_synthetic_protein_coords(rng, n_var=110)
        am = rng.uniform(0.05, 0.96, size=len(aa))
        d_p1 = np.linalg.norm(xyz - np.array([-18.0, 0.0, 0.0]), axis=1)
        in_p1 = d_p1 <= 7.0
        for i in range(len(aa)):
            m = int(rng.choice([1, 1, 1, 2, 3, 5]))
            p_case = 0.28
            if gene == "POCKET_RESCUE" and in_p1[i] and am[i] >= 0.55:
                p_case = 0.88
            y = int(rng.binomial(m, p_case))
            rows.append({
                "gene_id": f"ENSG{g_idx:011d}",
                "gene_name": gene,
                "group": "demo",
                "consequence": "missense_variant",
                "ac_case": y,
                "an_case": 20000,
                "ac_ctrl": m - y,
                "an_ctrl": 51428,
                "af_pooled": m / 71428.0,
                "prob_0": float(rng.uniform(0.05, 0.85)),
                "am_pathogenicity": float(am[i]),
                "pdb_filename": f"SYN_{gene}.pdb.gz",
                "aa_pos": int(aa[i]),
                "aa_change": f"A{aa[i]}V",
                "x3d": float(xyz[i, 0]),
                "y3d": float(xyz[i, 1]),
                "z3d": float(xyz[i, 2]),
                "plddt": 90.0,
                "burial": 0.5,
                "pocket_id": 0 if in_p1[i] else -1,
                "pocket_lining": 0.85 if in_p1[i] else 0.0,
                "pocket_prox": 0.85 if in_p1[i] else 0.1,
                "max_psp": 9.0 if in_p1[i] else 2.0,
            })
    df = pd.DataFrame(rows)
    genes, _, cal = run_spatial_bbmr(df, pocket_cache={}, n_workers=1, min_variants=25)
    print("\n=== sBBMR Quickstart Results ===")
    cols = ["gene_name", "log10_BF_nonspatial", "log10_BF_spatial_pocket", "log10_BF_spatial_cond", "top_pocket_BF_lovo"]
    print(genes.sort_values("log10_BF_spatial_pocket", ascending=False)[cols].head(5).to_string(index=False))


def demo_sbgmr():
    rng = np.random.default_rng(777)
    rows = []
    for g_idx in range(15):
        gene = "OPPOSING_POCKETS" if g_idx == 0 else f"NULL_QUANT_{g_idx:02d}"
        xyz, aa = make_synthetic_protein_coords(rng, n_var=120)
        am = rng.uniform(0.05, 0.96, size=len(aa))
        d1 = np.linalg.norm(xyz - np.array([-18.0, 0.0, 0.0]), axis=1)
        d2 = np.linalg.norm(xyz - np.array([18.0, 0.0, 0.0]), axis=1)
        for i in range(len(aa)):
            se = float(rng.uniform(0.10, 0.28))
            mu = 0.0
            if gene == "OPPOSING_POCKETS":
                if d1[i] <= 6.5 and am[i] >= 0.50:
                    mu = +0.75   # Height-increasing pocket (+SD)
                elif d2[i] <= 6.5 and am[i] >= 0.50:
                    mu = -0.80   # Height-decreasing pocket (-SD)
            eff = float(rng.normal(mu, se))
            rows.append({
                "gene_id": f"ENSG{g_idx:011d}",
                "gene_name": gene,
                "group": "height_demo",
                "consequence": "missense_variant",
                "effect": eff,
                "se": se,
                "aaf": 1e-4,
                "prob_0": float(rng.uniform(0.05, 0.85)),
                "am_pathogenicity": float(am[i]),
                "pdb_filename": f"SYN_{gene}.pdb.gz",
                "aa_pos": int(aa[i]),
                "aa_change": f"G{aa[i]}R",
                "x3d": float(xyz[i, 0]),
                "y3d": float(xyz[i, 1]),
                "z3d": float(xyz[i, 2]),
                "plddt": 92.0,
                "burial": 0.5,
                "pocket_id": 0 if d1[i] <= 6.5 else (1 if d2[i] <= 6.5 else -1),
                "pocket_lining": 0.85 if (d1[i] <= 6.5 or d2[i] <= 6.5) else 0.0,
                "pocket_prox": 0.85 if (d1[i] <= 6.5 or d2[i] <= 6.5) else 0.1,
                "max_psp": 9.0 if (d1[i] <= 6.5 or d2[i] <= 6.5) else 2.0,
            })
    df = pd.DataFrame(rows)
    genes, _, _ = run_spatial_bgmr(df, pocket_cache={}, n_workers=1, min_variants=25)
    print("\n=== sBGMR Exact Closed-Form Quickstart Results ===")
    cols = ["gene_name", "log10_BF_nonspatial", "log10_BF_spatial_pocket", "log10_BF_spatial_cond", "has_opposing_pockets", "top_pocket_BF_lovo"]
    print(genes.sort_values("log10_BF_spatial_cond", ascending=False)[cols].head(5).to_string(index=False))


if __name__ == "__main__":
    demo_sbbmr()
    demo_sbgmr()
