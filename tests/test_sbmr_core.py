"""Unit tests for sbmr: 13-axis pocket detection, sBBMR case-control rescue, and exact closed-form sBGMR."""
from __future__ import annotations

import gzip

import numpy as np
import pandas as pd

from sbmr import analyze_protein_3d, run_spatial_bbmr, run_spatial_bgmr


def test_analyze_protein_3d_detects_synthetic_cavity():
    """Construct a synthetic gzipped AlphaFold PDB forming a dense concave cleft and verify 13-axis PSP cavity recovery."""
    lines = []
    atom_id = 1
    res_id = 1
    # Dense protein shell (r in 6.4..10.6 A) around a ~4 A free-radius binding pocket centered at (0,0,0)
    for x in np.linspace(-10.5, 10.5, 13):
        for y in np.linspace(-10.5, 10.5, 13):
            for z in np.linspace(-10.5, 10.5, 13):
                r = float(np.sqrt(x * x + y * y + z * z))
                if 6.4 <= r <= 10.6 and not (x > 4.5 and (y * y + z * z) < 16.0):
                    lines.append(
                        f"ATOM  {atom_id:5d}  CA  LEU A{res_id:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 92.00           C\n"
                    )
                    atom_id += 1
                    lines.append(
                        f"ATOM  {atom_id:5d}  CB  LEU A{res_id:4d}    {x*0.95:8.3f}{y*0.95:8.3f}{z*0.95:8.3f}  1.00 92.00           C\n"
                    )
                    atom_id += 1
                    res_id += 1
    pdb_gz = gzip.compress("".join(lines).encode("ascii"))
    res = analyze_protein_3d(pdb_gz)
    assert res["L"] > 100
    stats = res["pocket_stats"]
    centers = res["pocket_centers"]
    assert len(stats) >= 1, "Expected at least one geometric cavity inside synthetic protein cleft"
    assert float(stats[0, 1]) >= 64.0, "Expected cavity volume >= 64 A^3"
    assert float(stats[0, 6]) >= 0.50, "Expected druggability >= 0.50"
    assert float(np.linalg.norm(centers[0])) < 5.0


def test_sbbmr_recovers_planted_pocket_and_calibrates_null():
    """Verify sBBMR rescues a localized druggable-pocket signal while keeping null genes flat below 0."""
    rng = np.random.default_rng(123)
    rows = []
    pocket_cache = {}
    for g_idx in range(24):
        gene = "TARGET_POCKET" if g_idx == 0 else f"NULL_{g_idx:02d}"
        pdb_fn = f"P{g_idx}"
        n = 110
        xyz = np.vstack([
            rng.normal([-16.0, 0.0, 0.0], 2.8, size=(28, 3)),
            rng.normal([16.0, 0.0, 0.0], 5.5, size=(82, 3)),
        ]).astype(np.float32)
        am = rng.uniform(0.05, 0.98, size=n)
        d1 = np.linalg.norm(xyz - np.array([-16.0, 0.0, 0.0]), axis=1)
        in_p = d1 <= 7.0
        # Register explicit geometric pocket #1 in pocket_cache
        l_idx = np.where(in_p)[0]
        ps = np.array([[50.0, 400.0, 9.5, 11.0, 0.65, 92.0, 0.85]], dtype=np.float32)
        pc = np.array([[-16.0, 0.0, 0.0]], dtype=np.float32)
        remap = np.arange(len(l_idx), dtype=np.int16)
        lo = np.array([0, len(l_idx)], dtype=np.int32)
        pocket_cache[pdb_fn] = (ps, pc, remap, lo, xyz[l_idx], (l_idx + 1).astype(np.int16))

        for i in range(n):
            m = int(rng.choice([1, 2, 4, 6]))
            p_case = 0.92 if (gene == "TARGET_POCKET" and in_p[i] and am[i] >= 0.45) else 0.25
            y = int(rng.binomial(m, p_case))
            rows.append({
                "gene_id": f"G{g_idx}", "gene_name": gene, "group": "test",
                "consequence": "missense_variant",
                "ac_case": y, "an_case": 10000, "ac_ctrl": m - y, "an_ctrl": 30000,
                "af_pooled": m / 40000.0, "prob_0": 0.4, "am_pathogenicity": float(am[i]),
                "pdb_filename": pdb_fn, "aa_pos": i + 1, "aa_change": f"A{i+1}T",
                "x3d": float(xyz[i, 0]), "y3d": float(xyz[i, 1]), "z3d": float(xyz[i, 2]),
                "plddt": 90.0, "burial": 0.5,
                "pocket_id": 0 if in_p[i] else -1,
                "pocket_lining": 0.85 if in_p[i] else 0.0,
                "pocket_prox": 0.85 if in_p[i] else 0.05,
                "max_psp": 9.0 if in_p[i] else 1.0,
            })
    genes, _, _ = run_spatial_bbmr(pd.DataFrame(rows), pocket_cache=pocket_cache, n_workers=1, min_variants=25)
    hit = genes[genes["gene_name"] == "TARGET_POCKET"].iloc[0]
    nulls = genes[genes["gene_name"] != "TARGET_POCKET"]
    assert hit["log10_BF_spatial_pocket"] >= 2.0
    assert hit["log10_BF_spatial_cond"] >= 2.0
    assert hit["top_pocket_BF_lovo"] >= 1.5
    assert nulls["log10_BF_spatial_cond"].median() <= 0.1


def test_sbgmr_opposing_polarity_pockets():
    """Verify exact closed-form sBGMR resolves opposing-polarity (+SD vs -SD) 3D pockets cleanly."""
    rng = np.random.default_rng(456)
    rows = []
    for g_idx in range(12):
        gene = "OPP_TARGET" if g_idx == 0 else f"QNULL_{g_idx:02d}"
        n = 110
        xyz = np.vstack([
            rng.normal([-18.0, 0.0, 0.0], 3.5, size=(35, 3)),
            rng.normal([18.0, 0.0, 0.0], 3.5, size=(35, 3)),
            rng.normal([0.0, 18.0, 0.0], 5.0, size=(40, 3)),
        ])
        am = rng.uniform(0.10, 0.98, size=n)
        d1 = np.linalg.norm(xyz - np.array([-18.0, 0.0, 0.0]), axis=1)
        d2 = np.linalg.norm(xyz - np.array([18.0, 0.0, 0.0]), axis=1)
        for i in range(n):
            se = 0.14
            mu = 0.0
            if gene == "OPP_TARGET":
                if d1[i] <= 6.5 and am[i] >= 0.5:
                    mu = +0.85
                elif d2[i] <= 6.5 and am[i] >= 0.5:
                    mu = -0.85
            rows.append({
                "gene_id": f"QG{g_idx}", "gene_name": gene, "group": "qtest",
                "consequence": "missense_variant",
                "effect": float(rng.normal(mu, se)), "se": se, "aaf": 1e-4, "mac": 5,
                "prob_0": 0.4, "am_pathogenicity": float(am[i]),
                "pdb_filename": f"QP{g_idx}", "aa_pos": i + 1, "aa_change": f"G{i+1}V",
                "x3d": float(xyz[i, 0]), "y3d": float(xyz[i, 1]), "z3d": float(xyz[i, 2]),
                "plddt": 92.0, "burial": 0.5,
                "pocket_id": 0 if d1[i] <= 6.5 else (1 if d2[i] <= 6.5 else -1),
                "pocket_lining": 0.85 if (d1[i] <= 6.5 or d2[i] <= 6.5) else 0.0,
                "pocket_prox": 0.85 if (d1[i] <= 6.5 or d2[i] <= 6.5) else 0.05,
                "max_psp": 9.0 if (d1[i] <= 6.5 or d2[i] <= 6.5) else 1.0,
            })
    genes, _, _ = run_spatial_bgmr(pd.DataFrame(rows), pocket_cache={}, n_workers=1, min_variants=25)
    hit = genes[genes["gene_name"] == "OPP_TARGET"].iloc[0]
    nulls = genes[genes["gene_name"] != "OPP_TARGET"]
    assert hit["log10_BF_spatial_cond"] >= 3.0
    assert bool(hit["has_opposing_pockets"]) is True
    assert nulls["log10_BF_spatial_cond"].median() <= 0.1


def test_sbgmr_re_suppresses_isolated_outlier_spike():
    """Verify random-effects sBGMR-RE suppresses an isolated high-|Z| single-variant spike under H0_spatial."""
    rng = np.random.default_rng(789)
    rows = []
    for g_idx in range(10):
        gene = "SINGLE_SPIKE" if g_idx == 0 else f"RNULL_{g_idx:02d}"
        n = 120
        xyz = rng.normal([0.0, 0.0, 0.0], 14.0, size=(n, 3))
        am = rng.uniform(0.10, 0.98, size=n)
        for i in range(n):
            se = 0.025 if (gene == "SINGLE_SPIKE" and i == 0) else 0.15
            eff = 0.45 if (gene == "SINGLE_SPIKE" and i == 0) else float(rng.normal(0.0, se))  # Z = +18.0 isolated spike!
            rows.append({
                "gene_id": f"RG{g_idx}", "gene_name": gene, "group": "rtest",
                "consequence": "missense_variant",
                "effect": eff, "se": se, "aaf": 1e-4, "mac": 20 if i == 0 else 4,
                "prob_0": 0.4, "am_pathogenicity": 0.50 if i == 0 else float(am[i]),
                "pdb_filename": f"RP{g_idx}", "aa_pos": i + 1, "aa_change": f"A{i+1}V",
                "x3d": float(xyz[i, 0]), "y3d": float(xyz[i, 1]), "z3d": float(xyz[i, 2]),
                "plddt": 92.0, "burial": 0.5, "pocket_id": -1,
                "pocket_lining": 0.0, "pocket_prox": 0.05, "max_psp": 1.0,
            })
    df = pd.DataFrame(rows)
    g_fe, _, _ = run_spatial_bgmr(df, pocket_cache={}, n_workers=1, min_variants=25, use_spatial_re=False)
    g_re, _, _ = run_spatial_bgmr(df, pocket_cache={}, n_workers=1, min_variants=25, use_spatial_re=True)
    fe_spike = float(g_fe.loc[g_fe["gene_name"] == "SINGLE_SPIKE", "log10_BF_spatial_cond"].iloc[0])
    re_spike = float(g_re.loc[g_re["gene_name"] == "SINGLE_SPIKE", "log10_BF_spatial_cond"].iloc[0])
    assert fe_spike > 2.0, f"Expected fixed-effects single-variant spike >2, got {fe_spike}"
    assert re_spike < 1.0, f"Expected random-effects sBGMR-RE to suppress single spike <1.0, got {re_spike}"
