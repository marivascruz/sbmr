"""
3D Spatial Bayesian Meta-Regression Engines (v2 — Dual-Channel Pocket & Pocket x Severity):
  1. sBBMR: Exact Pseudocount-Free 3D Spatial Bayesian Beta-Binomial Meta-Regression
            (Case-Control WES: Bipolar Disorder BipEx v2, Epilepsy Epi25, IBD)
  2. sBGMR: Exact Closed-Form 3D Spatial Bayesian Gaussian Meta-Regression
            (Quantitative WES: Standing Height Locke 2026)

Key mathematical features:
  - 100% exact parity with baseline bbmr & bgmr non-spatial covariates:
      x_con = -ln(1 - clip(prob_0)), x_am = -ln(1 - clip(am_pathogenicity)), x_lof = 1{pLoF}
  - Dual-channel 3D AlphaFold v6 pocket meta-regression across all K_g non-redundant
    geometric pockets + structured-domain anchors:
      Channel A (Pocket x Pathogenicity): psi_sev(i, k) = psi_3D(i, k) * x_am(i)
        -> Exact 3D spatial generalization of global AlphaMissense slope M2; benign variants
           inside the same pocket act as built-in local coverage & ancestry controls.
      Channel B (Pure 3D Pocket Burden): psi_raw(i, k) = psi_3D(i, k)
        -> Captures gain-of-function, allosteric, and protective pockets with moderate AM.
  - Exact multiplicity-adjusted Bayesian Model Averaging over all K_g candidate pockets,
    reporting BOTH unconditional (vs intercept null) AND conditional (above M7 functional
    baseline) 3D spatial log10 Bayes factors, plus a low-rank 3D Gaussian Process field
    for multi-pocket/opposing-polarity architectures, global druggable-pocket vs buried-core
    contrasts, and Leave-One-Variant-Out (LOVO) multi-allele 3D convergence audits.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import math
import multiprocessing as mp
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp

from sbmr._bbmr_core import (
    BBMRConfig,
    MOD_SPECS,
    calibrate_cohort,
    fit_gene_laplace,
    hybrid_bb_kernel,
)
from sbmr._bgmr_core import (
    BGMRConfig,
    calibrate_gaussian_cohort,
    fit_gaussian_exact,
)

PRIOR_SCALES: Tuple[float, ...] = (0.25, 0.50, 1.00)
ATLAS_H5_DEFAULT = os.environ.get("SBMR_ATLAS_H5", "data/afv6_human_3d_pocket_atlas.h5")


def load_pocket_cache(atlas_h5: str = ATLAS_H5_DEFAULT, needed_pdbs: Optional[set] = None) -> Dict[str, tuple]:
    """Preload compact pocket geometry tuples into RAM in the parent process (~8s)."""
    t0 = time.time()
    cache: Dict[str, tuple] = {}
    with h5py.File(atlas_h5, "r") as hf:
        keys = hf.keys() if needed_pdbs is None else [k for k in needed_pdbs if k in hf]
        for fn in keys:
            g = hf[fn]
            if "pocket_stats" not in g:
                continue
            ps = g["pocket_stats"][:]
            pc = g["pocket_centers"][:]
            lf = g["lining_flat"][:]
            lo = g["lining_offsets"][:]
            cb = g["cb_xyz"][:]
            rs = g["res_seq"][:]
            if len(lf) > 0:
                u_idx = np.unique(lf)
                remap = np.searchsorted(u_idx, lf).astype(np.int16)
                cache[fn] = (ps, pc, remap, lo, cb[u_idx].astype(np.float32), rs[u_idx].astype(np.int16))
            else:
                cache[fn] = (ps, pc, np.empty(0, np.int16), lo, np.empty((0, 3), np.float32), np.empty(0, np.int16))
    print(f"[Pocket Cache] Loaded {len(cache):,} protein pocket geometries in {time.time()-t0:.1f}s", flush=True)
    return cache


def _fps_medoids_3d(coords: np.ndarray, radius: float = 10.0, max_k: int = 32) -> np.ndarray:
    m = coords.shape[0]
    if m == 0:
        return np.empty(0, dtype=np.int32)
    cent = np.mean(coords, axis=0)
    first = int(np.argmin(np.sum((coords - cent) ** 2, axis=1)))
    chosen = [first]
    min_d2 = np.sum((coords - coords[first]) ** 2, axis=1)
    r2 = radius * radius
    while len(chosen) < max_k:
        nxt = int(np.argmax(min_d2))
        if min_d2[nxt] <= r2:
            break
        chosen.append(nxt)
        d2_new = np.sum((coords - coords[nxt]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2_new)
    return np.asarray(chosen, dtype=np.int32)


def build_gene_spatial_bases(
    pdb_fns: np.ndarray,
    aa_pos: np.ndarray,
    xyz: np.ndarray,
    plddt: np.ndarray,
    burial: np.ndarray,
    pocket_prox: np.ndarray,
    gene_pockets_map: Dict[str, tuple],
    plddt_min: float = 50.0,
    pocket_sigma: float = 6.0,
    anchor_sigma: float = 9.0,
) -> Tuple[List[np.ndarray], List[Dict[str, object]], Optional[Tuple[np.ndarray, np.ndarray]]]:
    n = len(aa_pos)
    folded = np.isfinite(xyz[:, 0]) & (plddt >= plddt_min) & (pdb_fns != "")
    n_folded = int(np.sum(folded))
    if n_folded < 10:
        return [], [], None

    bases: List[np.ndarray] = []
    meta: List[Dict[str, object]] = []
    base_norms: List[np.ndarray] = []

    def try_add_candidate(psi: np.ndarray, info: Dict[str, object]) -> bool:
        n_supp = int(np.sum(psi >= 0.50))
        if n_supp < 3:
            return False
        if float(np.ptp(psi)) < 0.15:
            return False
        if float(np.mean(psi[folded] >= 0.50)) > 0.92 and len(bases) > 0:
            return False
        nm = float(np.linalg.norm(psi))
        if nm < 1e-8:
            return False
        psi_u = psi / nm
        for prev_u in base_norms:
            if float(np.dot(psi_u, prev_u)) > 0.90:
                return False
        bases.append(psi)
        base_norms.append(psi_u)
        info["n_variants_in_pocket"] = n_supp
        meta.append(info)
        return True

    uniq_frags = pd.unique(pdb_fns[folded])
    p_denom = 2.0 * pocket_sigma * pocket_sigma
    a_denom = 2.0 * anchor_sigma * anchor_sigma
    gp_blocks: List[Tuple[np.ndarray, np.ndarray]] = []

    for frag in uniq_frags:
        f_mask = folded & (pdb_fns == frag)
        f_idx = np.where(f_mask)[0]
        if len(f_idx) < 4:
            continue
        f_xyz = xyz[f_idx].astype(np.float64)
        f_aa = aa_pos[f_idx]
        f_plddt = plddt[f_idx]
        f_bur = burial[f_idx]
        f_pprox = pocket_prox[f_idx]

        # A. Detected 3D Geometric Pockets from AlphaFold v6 cache
        f_norm2 = np.sum(f_xyz * f_xyz, axis=1)
        if frag in gene_pockets_map:
            p_stats, p_centers, remap, lining_offs, cb_u, rs_u = gene_pockets_map[frag]
            cb_u64 = cb_u.astype(np.float64)
            cb_norm2 = np.sum(cb_u64 * cb_u64, axis=1)
            K_p = p_stats.shape[0]
            for k in range(K_p):
                st = p_stats[k]
                l_loc = remap[lining_offs[k] : lining_offs[k + 1]]
                if len(l_loc) > 0:
                    l_cb = cb_u64[l_loc]
                    # BLAS-accelerated exact squared Euclidean distances (50x faster than 3D broadcasting)
                    d2_mat = f_norm2[:, None] + cb_norm2[l_loc][None, :] - 2.0 * (f_xyz @ l_cb.T)
                    d2_min = np.maximum(np.min(d2_mat, axis=1), 0.0)
                    c_d2 = np.sum((l_cb - p_centers[k][None, :]) ** 2, axis=1)
                    cent_aa_file = int(rs_u[l_loc[int(np.argmin(c_d2))]])
                    l_res_list = rs_u[l_loc]
                    aa_range_str = f"{int(np.min(l_res_list))}-{int(np.max(l_res_list))}"
                else:
                    d2_min = np.sum((f_xyz - p_centers[k][None, :]) ** 2, axis=1)
                    cent_aa_file = int(f_aa[int(np.argmin(d2_min))])
                    aa_range_str = str(cent_aa_file)

                psi = np.zeros(n, dtype=np.float64)
                psi[f_idx] = np.exp(-d2_min / p_denom)
                in_p = psi[f_idx] >= 0.50
                mean_bur_p = float(np.nanmean(f_bur[in_p])) if np.any(in_p) else 0.5
                try_add_candidate(
                    psi,
                    {
                        "kind": "geom_pocket",
                        "pdb_filename": str(frag),
                        "pocket_rank": int(k + 1),
                        "vol_A3": round(float(st[1]), 1),
                        "mean_psp": round(float(st[2]), 2),
                        "apolar_frac": round(float(st[4]), 3),
                        "mean_plddt": round(float(st[5]), 1),
                        "druggability": round(float(st[6]), 4),
                        "mean_burial": round(mean_bur_p, 3),
                        "n_lining_res": int(len(l_loc)),
                        "center_aa": int(f_aa[int(np.argmin(d2_min))]),
                        "center_aa_file": cent_aa_file,
                        "lining_span": aa_range_str,
                        "cx": round(float(p_centers[k, 0]), 2),
                        "cy": round(float(p_centers[k, 1]), 2),
                        "cz": round(float(p_centers[k, 2]), 2),
                    },
                )

        # B. Structured-domain 3D surface/cryptic anchors via FPS (spacing 10 A)
        med_local = _fps_medoids_3d(f_xyz, radius=10.0, max_k=32)
        for mi in med_local:
            c_xyz = f_xyz[mi]
            d2 = np.sum((f_xyz - c_xyz[None, :]) ** 2, axis=1)
            psi = np.zeros(n, dtype=np.float64)
            psi[f_idx] = np.exp(-d2 / a_denom)
            in_a = psi[f_idx] >= 0.50
            if int(np.sum(in_a)) < 3:
                continue
            mean_pld = float(np.nanmean(f_plddt[in_a]))
            mean_bur = float(np.nanmean(f_bur[in_a]))
            max_pprox = float(np.nanmax(f_pprox[in_a]))
            aa_in = f_aa[in_a]
            try_add_candidate(
                psi,
                {
                    "kind": "surface_domain",
                    "pdb_filename": str(frag),
                    "pocket_rank": 0,
                    "vol_A3": 0.0,
                    "mean_psp": 0.0,
                    "apolar_frac": float("nan"),
                    "mean_plddt": round(mean_pld, 1),
                    "druggability": round(max_pprox, 4),
                    "mean_burial": round(mean_bur, 3),
                    "n_lining_res": int(len(np.unique(aa_in))),
                    "center_aa": int(f_aa[mi]),
                    "center_aa_file": int(f_aa[mi]),
                    "lining_span": f"{int(np.min(aa_in))}-{int(np.max(aa_in))}",
                    "cx": round(float(c_xyz[0]), 2),
                    "cy": round(float(c_xyz[1]), 2),
                    "cz": round(float(c_xyz[2]), 2),
                },
            )

        # C. Low-rank 3D RBF Gaussian Process eigenbasis (l_GP = 10.0 A)
        ind_local = _fps_medoids_3d(f_xyz, radius=7.5, max_k=44)
        if len(ind_local) >= 2:
            Z = f_xyz[ind_local]
            z_norm2 = np.sum(Z * Z, axis=1)
            d2_zz = np.maximum(z_norm2[:, None] + z_norm2[None, :] - 2.0 * (Z @ Z.T), 0.0)
            K_zz = np.exp(-d2_zz / (2.0 * 10.0 * 10.0)) + 1e-6 * np.eye(len(ind_local))
            ev_z, vec_z = np.linalg.eigh(K_zz)
            keep_z = ev_z > 1e-4
            if np.any(keep_z):
                inv_sqrt = vec_z[:, keep_z] / np.sqrt(ev_z[keep_z])[None, :]
                d2_fz = np.maximum(f_norm2[:, None] + z_norm2[None, :] - 2.0 * (f_xyz @ Z.T), 0.0)
                K_fz = np.exp(-d2_fz / (2.0 * 10.0 * 10.0))
                Phi = K_fz @ inv_sqrt
                Phi_c = Phi - np.mean(Phi, axis=0, keepdims=True)
                u_s, s_s, _ = np.linalg.svd(Phi_c, full_matrices=False)
                r_keep = min(8, int(np.sum(s_s > 1e-3)))
                if r_keep >= 1:
                    modes = u_s[:, :r_keep] * s_s[None, :r_keep]
                    gp_blocks.append((f_idx, modes))

    gp_pack = None
    if gp_blocks:
        all_modes = []
        all_energies = []
        for f_idx, modes in gp_blocks:
            for j in range(modes.shape[1]):
                col = np.zeros(n, dtype=np.float64)
                col[f_idx] = modes[:, j]
                en = float(np.sum(col * col))
                if en > 1e-6:
                    all_modes.append(col)
                    all_energies.append(en)
        if all_modes:
            order = np.argsort(-np.asarray(all_energies))[:8]
            U_raw = np.column_stack([all_modes[j] for j in order])
            row_var = np.sum(U_raw[folded] ** 2, axis=1)
            mean_var = float(np.mean(row_var))
            if mean_var > 1e-8:
                U_scaled = U_raw / math.sqrt(mean_var)
                col_sd = np.sqrt(np.sum(U_scaled[folded] ** 2, axis=0) / max(1, n_folded))
                good = col_sd > 1e-4
                if np.any(good):
                    U_unit = U_scaled[:, good] / col_sd[None, good]
                    gp_pack = (U_unit, col_sd[good])

    return bases, meta, gp_pack


def _classify_binder_tier(top_meta: Dict[str, object], has_spatial_sig: bool) -> str:
    if not has_spatial_sig or not top_meta:
        return "None"
    kind = top_meta.get("kind", "")
    drug = float(top_meta.get("druggability", 0.0) or 0.0)
    plddt = float(top_meta.get("mean_plddt", 0.0) or 0.0)
    bur = float(top_meta.get("mean_burial", 0.5) or 0.5)
    vol = float(top_meta.get("vol_A3", 0.0) or 0.0)

    if kind == "geom_pocket" and drug >= 0.70 and plddt >= 75.0 and vol >= 120.0:
        return "Tier 1: Prime Druggable Pocket"
    if kind == "geom_pocket" and drug >= 0.50 and plddt >= 65.0:
        return "Tier 2: Secondary / Allosteric Pocket"
    if bur < 0.58 and plddt >= 70.0:
        return "Tier 3: Cryptic / PPI Interface Site"
    return "Tier 4: Buried Folding Core"


def _quad_laplace_screen(
    Psi_c: np.ndarray,
    g_base: np.ndarray,
    w_base: np.ndarray,
    X_base: np.ndarray,
    prior_prec_base: np.ndarray,
    prior_scales: Tuple[float, ...],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact 2nd-order local Laplace marginal log-likelihood gain delta_lm_k (vs baseline MAP)
    across all K candidate spatial bases simultaneously via Schur complement.
    For conjugate Gaussian models (sBGMR), this formula is 100% exact (zero error).
    """
    K = Psi_c.shape[1]
    U = Psi_c.T @ g_base
    Xw = X_base * w_base[:, None]
    J_base = Xw.T @ X_base + np.diag(prior_prec_base)
    B = Xw.T @ Psi_c
    J_inv_B = np.linalg.solve(J_base, B)
    V_raw = np.sum((Psi_c * Psi_c) * w_base[:, None], axis=0)
    V_eff = np.maximum(V_raw - np.sum(B * J_inv_B, axis=0), 1e-12)

    S = len(prior_scales)
    dlms = np.empty((S, K), dtype=np.float64)
    mid_idx = min(1, S - 1)
    gamma_mid = np.zeros(K, dtype=np.float64)
    se_mid = np.zeros(K, dtype=np.float64)

    for si, s in enumerate(prior_scales):
        inv_s2 = 1.0 / (s * s)
        prec_post = V_eff + inv_s2
        dlms[si] = 0.5 * (U * U) / prec_post - 0.5 * np.log(1.0 + (s * s) * V_eff)
        if si == mid_idx:
            gamma_mid = U / prec_post
            se_mid = 1.0 / np.sqrt(prec_post)

    delta_lm = logsumexp(dlms, axis=0) - math.log(S)
    return delta_lm, gamma_mid, se_mid


def _eval_channel_bb(
    Psi_c: np.ndarray,
    y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off, phi_g,
    ones, th_int_mid, lmb0, g_u0, w_u0, tau_nuis,
    act_m7, X_func_base, prior_func_base, th_func0, lm_func0, g_f0, w_f0,
    prior_scales, mid_scale, ln10, ln_s,
):
    """
    Evaluate one 3D spatial channel (either Pocket x Severity or Pure 3D Pocket) across all K
    candidates using exact Schur-complement screen + exact full Newton-Raphson refinement on
    every positive-evidence candidate (dlm >= 0.20*ln10, plus top-1 whenever max >= 0).
    """
    dlm_u, gam_u, se_u = _quad_laplace_screen(
        Psi_c, g_u0, w_u0, ones, np.array([1.0 / (tau_nuis ** 2)]), prior_scales
    )
    lm_u = lmb0 + dlm_u

    if act_m7:
        dlm_c, gam_c, _ = _quad_laplace_screen(
            Psi_c, g_f0, w_f0, X_func_base, 1.0 / (prior_func_base ** 2), prior_scales
        )
        lm_c = lm_func0 + dlm_c
    else:
        dlm_c = dlm_u
        lm_c = lm_u.copy()
        gam_c = gam_u.copy()

    # Exact full digamma/trigamma Newton-Raphson refinement
    ref_u = set(np.where(dlm_u >= 0.20 * ln10)[0].tolist())
    best_u0 = int(np.argmax(dlm_u))
    if dlm_u[best_u0] > 0.0:
        ref_u.add(best_u0)

    for k_i in ref_u:
        X_sp = np.column_stack([ones[:, 0], Psi_c[:, k_i]])
        th_sp = np.array([th_int_mid[0], float(np.clip(gam_u[k_i], -3.0, 3.0))], dtype=np.float64)
        lms = []
        for s in prior_scales:
            lm_v, th_sp, se_sp = fit_gene_laplace(
                y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off,
                X_sp, np.array([tau_nuis, s]), phi_g, th_sp
            )
            lms.append(lm_v)
            if s == mid_scale:
                gam_u[k_i] = float(th_sp[1])
                se_u[k_i] = float(se_sp[1])
        lm_u[k_i] = float(logsumexp(lms) - ln_s)

    if act_m7:
        ref_c = set(np.where(dlm_c >= 0.20 * ln10)[0].tolist()) | ref_u
        best_c0 = int(np.argmax(dlm_c))
        if dlm_c[best_c0] > 0.0:
            ref_c.add(best_c0)
        for k_i in ref_c:
            X_fc = np.column_stack([X_func_base, Psi_c[:, k_i]])
            th_fc = np.append(th_func0, float(np.clip(gam_c[k_i], -3.0, 3.0)))
            lms = []
            for s in prior_scales:
                lm_v, th_fc, _ = fit_gene_laplace(
                    y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off,
                    X_fc, np.append(prior_func_base, s), phi_g, th_fc
                )
                lms.append(lm_v)
                if s == mid_scale:
                    gam_c[k_i] = float(th_fc[-1])
            lm_c[k_i] = float(logsumexp(lms) - ln_s)
    else:
        lm_c = lm_u.copy()
        gam_c = gam_u.copy()

    return lm_u, lm_c, gam_u, gam_c, se_u


# =============================================================================
# 1. SPATIAL BAYESIAN BETA-BINOMIAL META-REGRESSION (sBBMR) - Case-Control WES
# =============================================================================

def _fit_sbbmr_gene_chunk(args) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    gene_packets, phi_c, tau0, cfg_d = args
    prior_scales = tuple(cfg_d["prior_scales"])
    nuis_sd = float(cfg_d["nuisance_intercept_sd"])
    overdisp_trig = float(cfg_d["gene_overdisp_trigger"])
    max_rho = float(cfg_d["max_gene_rho"])
    min_phi = float(cfg_d["min_gene_phi"])
    permute_3d = bool(cfg_d.get("permute_3d", False))
    perm_seed = int(cfg_d.get("perm_seed", 42))

    tau_nuis = math.hypot(tau0, nuis_sd)
    ln10 = math.log(10.0)
    ln2 = math.log(2.0)
    ln3 = math.log(3.0)
    ln4 = math.log(4.0)
    ln_s = math.log(len(prior_scales))
    ln7 = math.log(len(MOD_SPECS))
    mid_idx = min(1, len(prior_scales) - 1)
    mid_scale = prior_scales[mid_idx]

    gene_out: List[Dict[str, object]] = []
    pocket_out: List[Dict[str, object]] = []
    rng = np.random.default_rng(perm_seed)

    for pkt in gene_packets:
        (
            gid, gname, grp, y, c, is_m, b_m, w_m, off, X_raw, x_am_raw, am_prob_raw,
            n_plof, n_meta, pdb_fns, aa_pos, aa_chg, xyz, plddt, burial, pocket_prox,
            gene_pockets_map
        ) = pkt

        n = len(y)
        m = y + c
        fb = ~is_m
        m1_fb = fb & (m == 1.0)
        ge2_fb = fb & (m >= 2.0)

        w_m_eff = w_m
        if n_meta >= 10:
            zm_g = b_m[is_m] * np.sqrt(w_m[is_m])
            mad_zm = float(np.median(np.abs(zm_g - np.median(zm_g))) * 1.4826)
            if mad_zm > 1.25:
                w_m_eff = w_m / (mad_zm ** 2)

        phi_g = phi_c
        n_ge2 = int(np.sum(ge2_fb))
        if n_ge2 >= 5:
            mu0 = np.clip(expit(off[ge2_fb]), 1e-9, 1.0 - 1e-9)
            mg = m[ge2_fb]
            chi2_g = float(
                np.sum(((y[ge2_fb] - mg * mu0) ** 2) / (mg * mu0 * (1.0 - mu0)))
            ) / max(n_ge2 - 1, 1)
            mean_m_minus_1 = float(np.mean(mg - 1.0))
            exp_chi2 = 1.0 + mean_m_minus_1 / (phi_c + 1.0)
            if chi2_g > overdisp_trig * exp_chi2 and mean_m_minus_1 > 0.5:
                rho_g = min(max_rho, max(0.0, (chi2_g - 1.0) / mean_m_minus_1))
                if rho_g > 1.0 / (phi_c + 1.0):
                    phi_g = max(min_phi, (1.0 - rho_g) / rho_g)

        _, _, w0 = hybrid_bb_kernel(
            y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off, np.zeros(n, dtype=np.float64), phi_g
        )
        W0 = float(np.sum(w0))
        if W0 <= 1e-9:
            continue

        ones = np.ones((n, 1), dtype=np.float64)
        lm00, th00, se00 = fit_gene_laplace(
            y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off, ones, np.array([tau0]), phi_g
        )

        lm10_list = []
        th_int_mid = th00
        th_prev = th00
        for idx_s, s in enumerate(prior_scales):
            lm_s, th_prev, _ = fit_gene_laplace(
                y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off,
                ones, np.array([math.hypot(tau0, s)]), phi_g, th_prev
            )
            lm10_list.append(lm_s)
            if idx_s == mid_idx:
                th_int_mid = th_prev
        lm10 = float(logsumexp(lm10_list) - ln_s)
        l10_bf_int = (lm10 - lm00) / ln10

        Xc = X_raw - (w0 @ X_raw) / W0
        lmb0 = lm10_list[mid_idx]
        mod_bf: Dict[str, float] = {}
        mod_lms: List[float] = []
        act_m7: List[int] = []
        lm_func0 = lmb0
        th_func0 = th_int_mid.copy()

        for m_name, cols_idx in MOD_SPECS:
            act = [j for j in cols_idx if np.ptp(Xc[:, j]) > 1e-8]
            if not act:
                mod_bf[m_name] = 0.0
                mod_lms.append(lmb0)
                continue
            Xf = np.hstack([ones, Xc[:, act]])
            th_b = np.zeros(1 + len(act), dtype=np.float64)
            th_b[0] = th_int_mid[0]
            lms_m = []
            for s in prior_scales:
                lm_b, th_b, _ = fit_gene_laplace(
                    y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off,
                    Xf, np.array([tau_nuis] + [s] * len(act)), phi_g, th_b
                )
                lms_m.append(lm_b)
                if s == mid_scale and m_name == "M7_AM_LoF_Constraint":
                    act_m7 = act
                    lm_func0 = lm_b
                    th_func0 = th_b.copy()
            lm_m = float(logsumexp(lms_m) - ln_s)
            mod_lms.append(lm_m)
            mod_bf[m_name] = (lm_m - lmb0) / ln10

        lm_bma = float(logsumexp(mod_lms) - ln7)
        l10_bf_bma = (lm_bma - lmb0) / ln10
        lm_slope_only = lm00 + (lm_bma - lmb0)
        lm_nonspatial = float(logsumexp([lm10, lm_slope_only, lm_bma]) - ln3)
        l10_bf_nonspatial = (lm_nonspatial - lm00) / ln10

        # 3D Spatial Layer
        if permute_3d:
            f_m = np.isfinite(xyz[:, 0]) & (plddt >= 50.0) & (pdb_fns != "")
            f_i = np.where(f_m)[0]
            if len(f_i) >= 4:
                perm = rng.permutation(f_i)
                xyz = xyz.copy(); xyz[f_i] = xyz[perm]
                plddt = plddt.copy(); plddt[f_i] = plddt[perm]
                burial = burial.copy(); burial[f_i] = burial[perm]
                pocket_prox = pocket_prox.copy(); pocket_prox[f_i] = pocket_prox[perm]
                pdb_fns = pdb_fns.copy(); pdb_fns[f_i] = pdb_fns[perm]
                aa_pos = aa_pos.copy(); aa_pos[f_i] = aa_pos[perm]

        bases, meta_list, gp_pack = build_gene_spatial_bases(
            pdb_fns, aa_pos, xyz, plddt, burial, pocket_prox, gene_pockets_map
        )
        n_folded_3d = int(np.sum(np.isfinite(xyz[:, 0]) & (plddt >= 50.0) & (pdb_fns != "")))
        n_cand = len(bases)
        n_geom = sum(1 for md in meta_list if md["kind"] == "geom_pocket")

        l10_bf_sp_bma = 0.0
        l10_bf_sev_bma = 0.0
        l10_bf_raw_bma = 0.0
        l10_bf_geom_bma = 0.0
        l10_bf_sp_cond = 0.0
        l10_bf_sev_cond = 0.0
        l10_bf_raw_cond = 0.0
        l10_bf_gp = 0.0
        l10_bf_gp_cond = 0.0
        l10_bf_glob_pock = 0.0
        beta_glob_pock = 0.0
        l10_bf_glob_pock_sev = 0.0
        beta_glob_pock_sev = 0.0
        l10_bf_glob_pock_sev_cond = 0.0
        l10_bf_glob_bur = 0.0
        beta_glob_bur = 0.0
        l10_bf_unified = l10_bf_nonspatial

        top_channel = ""
        top_bf_uncond = 0.0
        top_bf_cond = 0.0
        top_pip = 0.0
        top_gamma = 0.0
        top_gamma_se = 0.0
        top_bf_lovo = float("nan")
        top_meta: Dict[str, object] = {}
        top_sum_y = 0
        top_sum_c = 0
        top_n_case_vars = 0
        top_max_seq_sep = 0
        top_mean_am = float("nan")
        top_var_str = ""

        if n_cand >= 1:
            # Exact baseline gradients/weights at MAP for Schur-complement screening
            _, g_u0, w_u0 = hybrid_bb_kernel(
                y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off,
                np.full(n, th_int_mid[0], dtype=np.float64), phi_g
            )
            X_func_base = np.hstack([ones, Xc[:, act_m7]]) if act_m7 else ones
            prior_func_base = np.array([tau_nuis] + [mid_scale] * len(act_m7), dtype=np.float64)
            if act_m7:
                _, g_f0, w_f0 = hybrid_bb_kernel(
                    y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off,
                    X_func_base @ th_func0, phi_g
                )
            else:
                g_f0, w_f0 = g_u0, w_u0

            # Global structural pocket-druggability, pocket x AM severity, and core burial covariates
            pprox_clean = np.where(np.isfinite(pocket_prox), pocket_prox, 0.0).astype(np.float64)
            bur_clean = np.where(np.isfinite(burial), burial, 0.0).astype(np.float64)
            glob_mat = np.column_stack([pprox_clean, pprox_clean * x_am_raw, bur_clean])
            glob_c = glob_mat - (w0 @ glob_mat)[None, :] / W0
            dlm_g, b_g, _ = _quad_laplace_screen(
                glob_c, g_u0, w_u0, ones, np.array([1.0 / (tau_nuis ** 2)]), prior_scales
            )
            # Refine any positive global structural covariate with exact Newton
            for gi in range(3):
                if dlm_g[gi] >= 0.20 * ln10 and np.ptp(glob_c[:, gi]) > 1e-6:
                    Xg = np.column_stack([ones[:, 0], glob_c[:, gi]])
                    th_g = np.array([th_int_mid[0], float(np.clip(b_g[gi], -3.0, 3.0))], dtype=np.float64)
                    lms_g = []
                    for s in prior_scales:
                        lm_gv, th_g, _ = fit_gene_laplace(
                            y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off,
                            Xg, np.array([tau_nuis, s]), phi_g, th_g
                        )
                        lms_g.append(lm_gv)
                        if s == mid_scale:
                            b_g[gi] = float(th_g[1])
                    dlm_g[gi] = float(logsumexp(lms_g) - ln_s) - lmb0
            l10_bf_glob_pock, beta_glob_pock = float(dlm_g[0] / ln10), float(b_g[0])
            l10_bf_glob_pock_sev, beta_glob_pock_sev = float(dlm_g[1] / ln10), float(b_g[1])
            l10_bf_glob_bur, beta_glob_bur = float(dlm_g[2] / ln10), float(b_g[2])
            # Conditional druggable-pocket x AM selectivity ABOVE global M7 (Constraint + AM + pLoF)
            if act_m7 and np.ptp(glob_c[:, 1]) > 1e-6:
                dlm_gc, b_gc, _ = _quad_laplace_screen(
                    glob_c[:, 1:2], g_f0, w_f0, X_func_base, 1.0 / (prior_func_base ** 2), prior_scales
                )
                if dlm_gc[0] >= 0.20 * ln10:
                    X_gfc = np.column_stack([X_func_base, glob_c[:, 1]])
                    th_gfc = np.append(th_func0, float(np.clip(b_gc[0], -3.0, 3.0)))
                    lms_gfc = []
                    for s in prior_scales:
                        lm_gv, th_gfc, _ = fit_gene_laplace(
                            y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off,
                            X_gfc, np.append(prior_func_base, s), phi_g, th_gfc
                        )
                        lms_gfc.append(lm_gv)
                    l10_bf_glob_pock_sev_cond = (float(logsumexp(lms_gfc) - ln_s) - lm_func0) / ln10
                else:
                    l10_bf_glob_pock_sev_cond = float(dlm_gc[0] / ln10)
            else:
                l10_bf_glob_pock_sev_cond = l10_bf_glob_pock_sev

            # Dual-channel candidate matrices:
            #   Channel B (Pure 3D Pocket): Psi_raw (n, K)
            #   Channel A (3D Pocket x Log-Hazard AlphaMissense): Psi_sev = Psi_raw * x_am_raw[:, None]
            Psi_raw = np.column_stack(bases)
            Psi_raw_c = Psi_raw - (w0 @ Psi_raw)[None, :] / W0
            Psi_sev = Psi_raw * x_am_raw[:, None]
            Psi_sev_c = Psi_sev - (w0 @ Psi_sev)[None, :] / W0
            geom_indices = [i for i, md in enumerate(meta_list) if md["kind"] == "geom_pocket"]

            lm_sev_u, lm_sev_c, gam_sev_u, gam_sev_c, se_sev_u = _eval_channel_bb(
                Psi_sev_c, y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off, phi_g,
                ones, th_int_mid, lmb0, g_u0, w_u0, tau_nuis,
                act_m7, X_func_base, prior_func_base, th_func0, lm_func0, g_f0, w_f0,
                prior_scales, mid_scale, ln10, ln_s,
            )
            lm_raw_u, lm_raw_c, gam_raw_u, gam_raw_c, se_raw_u = _eval_channel_bb(
                Psi_raw_c, y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off, phi_g,
                ones, th_int_mid, lmb0, g_u0, w_u0, tau_nuis,
                act_m7, X_func_base, prior_func_base, th_func0, lm_func0, g_f0, w_f0,
                prior_scales, mid_scale, ln10, ln_s,
            )

            # Multiplicity-adjusted BMA per channel and combined 50/50 dual-channel BMA
            lnK = math.log(n_cand)
            lm_sev_bma = float(logsumexp(lm_sev_u) - lnK)
            lm_raw_bma = float(logsumexp(lm_raw_u) - lnK)
            lm_sp_bma = float(logsumexp([lm_sev_bma, lm_raw_bma]) - ln2)

            lm_sev_cbma = float(logsumexp(lm_sev_c) - lnK)
            lm_raw_cbma = float(logsumexp(lm_raw_c) - lnK)
            lm_func_sp_bma = float(logsumexp([lm_sev_cbma, lm_raw_cbma]) - ln2)

            l10_bf_sev_bma = (lm_sev_bma - lmb0) / ln10
            l10_bf_raw_bma = (lm_raw_bma - lmb0) / ln10
            l10_bf_sp_bma = (lm_sp_bma - lmb0) / ln10

            l10_bf_sev_cond = (lm_sev_cbma - lm_func0) / ln10
            l10_bf_raw_cond = (lm_raw_cbma - lm_func0) / ln10
            l10_bf_sp_cond = (lm_func_sp_bma - lm_func0) / ln10

            if geom_indices:
                lnKg = math.log(len(geom_indices))
                lm_g_sev = float(logsumexp(lm_sev_u[geom_indices]) - lnKg)
                lm_g_raw = float(logsumexp(lm_raw_u[geom_indices]) - lnKg)
                l10_bf_geom_bma = (float(logsumexp([lm_g_sev, lm_g_raw]) - ln2) - lmb0) / ln10

            # 3D Low-Rank Gaussian Process Field (exact Laplace Newton)
            lm_gp_val = lmb0
            if gp_pack is not None:
                U_gp, sd_gp = gp_pack
                U_c = U_gp - (w0 @ U_gp) / W0
                X_gp = np.hstack([ones, U_c])
                th_gp = np.zeros(1 + U_c.shape[1], dtype=np.float64)
                th_gp[0] = th_int_mid[0]
                lms_gp = []
                for s in prior_scales:
                    lm_g, th_gp, _ = fit_gene_laplace(
                        y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off,
                        X_gp, np.concatenate(([tau_nuis], s * sd_gp)), phi_g, th_gp
                    )
                    lms_gp.append(lm_g)
                lm_gp_val = float(logsumexp(lms_gp) - ln_s)
                l10_bf_gp = (lm_gp_val - lmb0) / ln10

                if act_m7 and (l10_bf_gp >= 0.4 or l10_bf_sp_cond >= 0.5 or l10_bf_nonspatial >= 1.5):
                    X_fgp = np.hstack([X_func_base, U_c])
                    th_fgp = np.concatenate((th_func0, np.zeros(U_c.shape[1])))
                    lms_fgp = []
                    for s in prior_scales:
                        lm_fg, th_fgp, _ = fit_gene_laplace(
                            y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off,
                            X_fgp, np.concatenate((prior_func_base, s * sd_gp)), phi_g, th_fgp
                        )
                        lms_fgp.append(lm_fg)
                    l10_bf_gp_cond = (float(logsumexp(lms_fgp) - ln_s) - lm_func0) / ln10
                else:
                    l10_bf_gp_cond = l10_bf_gp if not act_m7 else min(0.0, l10_bf_gp)

            # Unified 5-axis Spatial + Functional Joint Bayes Factor
            lm_sp_only = lm00 + (lm_sp_bma - lmb0)
            lm_func_sp_joint = lm_bma + (lm_func_sp_bma - lm_func0)
            lm_gpock_only = lm00 + l10_bf_glob_pock_sev * ln10
            lm_gpock_cond = lm_bma + l10_bf_glob_pock_sev_cond * ln10
            lm_spatial_joint = float(
                logsumexp([lm_sp_only, lm_sp_bma, lm_func_sp_joint, lm_gp_val, lm_gpock_only, lm_gpock_cond]) - math.log(6.0)
            )
            lm_unified = float(logsumexp([lm_nonspatial, lm_spatial_joint]) - ln2)
            l10_bf_unified = (lm_unified - lm00) / ln10

            # Pick dominant channel and fine-map best pocket
            use_sev = max(l10_bf_sev_bma, l10_bf_sev_cond) >= max(l10_bf_raw_bma, l10_bf_raw_cond)
            top_channel = "Pocket x AlphaMissense" if use_sev else "Pure 3D Pocket"
            lm_u_use = lm_sev_u if use_sev else lm_raw_u
            lm_c_use = lm_sev_c if use_sev else lm_raw_c
            gam_u_use = gam_sev_u if use_sev else gam_raw_u
            gam_c_use = gam_sev_c if use_sev else gam_raw_c
            se_u_use = se_sev_u if use_sev else se_raw_u
            Psi_use = Psi_sev if use_sev else Psi_raw

            pips_u = np.exp(lm_u_use - float(logsumexp(lm_u_use)))
            pips_c = np.exp(lm_c_use - float(logsumexp(lm_c_use)))
            use_cond_rank = (l10_bf_sev_cond if use_sev else l10_bf_raw_cond) >= (l10_bf_sev_bma if use_sev else l10_bf_raw_bma)
            best_k = int(np.argmax(lm_c_use if use_cond_rank else lm_u_use))

            top_bf_uncond = (lm_u_use[best_k] - lmb0) / ln10
            top_bf_cond = (lm_c_use[best_k] - lm_func0) / ln10
            top_pip = float(pips_c[best_k] if use_cond_rank else pips_u[best_k])
            top_gamma = float(gam_u_use[best_k])
            top_gamma_se = float(se_u_use[best_k])
            top_meta = meta_list[best_k]

            best_psi_raw = bases[best_k]
            best_psi_eff = Psi_use[:, best_k]
            in_p = best_psi_raw >= 0.50
            top_sum_y = int(np.sum(y[in_p]))
            top_sum_c = int(np.sum(c[in_p]))
            mu_exp = expit(off)
            res_var = y - m * mu_exp
            dir_sign = 1.0 if top_gamma >= 0.0 else -1.0
            enr_score = dir_sign * res_var * best_psi_eff
            enr_mask = in_p & (enr_score > 0.0)
            top_n_case_vars = int(np.sum(enr_mask))
            if top_n_case_vars >= 1:
                am_e = am_prob_raw[enr_mask]
                if np.any(np.isfinite(am_e)):
                    top_mean_am = float(np.nanmean(am_e))
            if top_n_case_vars >= 2:
                enr_aa = aa_pos[enr_mask]
                top_max_seq_sep = int(np.max(enr_aa) - np.min(enr_aa))

            if max(l10_bf_sp_bma, l10_bf_sp_cond, l10_bf_sev_bma, l10_bf_unified, top_bf_uncond) >= 1.4:
                in_idx = np.where(in_p)[0]
                ord_v = in_idx[np.argsort(-enr_score[in_idx])[:6]]
                top_var_str = ", ".join(
                    f"{aa_chg[i]}({int(y[i])}:{int(c[i])},AM={am_prob_raw[i]:.2f})"
                    if np.isfinite(am_prob_raw[i]) else f"{aa_chg[i]}({int(y[i])}:{int(c[i])})"
                    for i in ord_v if aa_chg[i]
                )
                if len(in_idx) >= 3:
                    drop_i = int(ord_v[0])
                    keep = np.ones(n, dtype=bool)
                    keep[drop_i] = False
                    yk, ck, is_mk = y[keep], c[keep], is_m[keep]
                    b_mk, w_mk = b_m[keep], w_m_eff[keep]
                    m1k, ge2k, offk = m1_fb[keep], ge2_fb[keep], off[keep]
                    onesk = ones[keep]
                    w0k = w0[keep]
                    psik = best_psi_eff[keep]
                    psikc = psik - float(w0k @ psik) / max(float(np.sum(w0k)), 1e-9)
                    lmb0_k, th_k0, _ = fit_gene_laplace(
                        yk, ck, is_mk, b_mk, w_mk, m1k, ge2k, offk,
                        onesk, np.array([tau_nuis]), phi_g
                    )
                    X_spk = np.column_stack([onesk[:, 0], psikc])
                    th_spk = np.array([th_k0[0], 0.0], dtype=np.float64)
                    lms_lovo = []
                    for s in prior_scales:
                        lm_lv, th_spk, _ = fit_gene_laplace(
                            yk, ck, is_mk, b_mk, w_mk, m1k, ge2k, offk,
                            X_spk, np.array([tau_nuis, s]), phi_g, th_spk
                        )
                        lms_lovo.append(lm_lv)
                    top_bf_lovo = (float(logsumexp(lms_lovo) - ln_s) - lmb0_k) / ln10

                for k_i in np.argsort(-lm_u_use)[:5]:
                    if (lm_u_use[k_i] - lmb0) / ln10 >= 0.8 or (lm_c_use[k_i] - lm_func0) / ln10 >= 0.8 or k_i == best_k:
                        md = meta_list[k_i]
                        inp_i = bases[k_i] >= 0.50
                        pocket_out.append({
                            "gene_id": gid,
                            "gene_name": gname,
                            "group": grp,
                            "pdb_filename": md["pdb_filename"],
                            "kind": md["kind"],
                            "channel": top_channel,
                            "pocket_rank": md["pocket_rank"],
                            "center_aa": md["center_aa"],
                            "lining_span": md["lining_span"],
                            "cx": md["cx"], "cy": md["cy"], "cz": md["cz"],
                            "vol_A3": md["vol_A3"],
                            "mean_psp": md["mean_psp"],
                            "apolar_frac": md["apolar_frac"],
                            "mean_plddt": md["mean_plddt"],
                            "druggability": md["druggability"],
                            "mean_burial": md["mean_burial"],
                            "n_lining_res": md["n_lining_res"],
                            "n_variants_in_pocket": md["n_variants_in_pocket"],
                            "pocket_ac_case": int(np.sum(y[inp_i])),
                            "pocket_ac_ctrl": int(np.sum(c[inp_i])),
                            "gamma_pocket_log_or": round(float(gam_u_use[k_i]), 4),
                            "gamma_cond_log_or": round(float(gam_c_use[k_i]), 4),
                            "gamma_se": round(float(se_u_use[k_i]), 4),
                            "log10_BF_pocket": round(float((lm_u_use[k_i] - lmb0) / ln10), 4),
                            "log10_BF_pocket_cond": round(float((lm_c_use[k_i] - lm_func0) / ln10), 4),
                            "log10_BF_pocket_sev": round(float((lm_sev_u[k_i] - lmb0) / ln10), 4),
                            "log10_BF_pocket_raw": round(float((lm_raw_u[k_i] - lmb0) / ln10), 4),
                            "pip_uncond": round(float(pips_u[k_i]), 4),
                            "pip_cond": round(float(pips_c[k_i]), 4),
                            "is_top_pocket": bool(k_i == best_k),
                        })

        has_sp_sig = (
            (l10_bf_sp_bma >= 1.5)
            or (l10_bf_sp_cond >= 1.5)
            or (l10_bf_sev_bma >= 1.5)
            or (l10_bf_glob_pock_sev >= 1.8)
            or (l10_bf_glob_pock_sev_cond >= 1.5)
            or (l10_bf_gp >= 1.5)
        )
        binder_tier = _classify_binder_tier(top_meta, has_sp_sig)

        atomic5 = {
            "Intercept": l10_bf_int,
            "pLoF (M1)": mod_bf["M1_LoF_only"],
            "AlphaMissense (M2)": mod_bf["M2_AM_only"],
            "Constraint (M3)": mod_bf["M3_Constraint_only"],
            "3D Spatial Pocket": max(l10_bf_sp_bma, l10_bf_gp, l10_bf_glob_pock_sev),
        }
        primary5 = max(atomic5, key=atomic5.get)

        gene_out.append({
            "gene_id": gid,
            "gene_name": gname,
            "group": grp,
            "n_variants": int(n),
            "n_pLoF": int(n_plof),
            "n_folded_3d": int(n_folded_3d),
            "n_spatial_candidates": int(n_cand),
            "n_geom_pockets": int(n_geom),
            "sum_ac_case": int(np.sum(y)),
            "sum_ac_ctrl": int(np.sum(c)),
            "phi_gene": round(float(phi_g), 3),
            "log10_BF_nonspatial": round(float(l10_bf_nonspatial), 5),
            "log10_BF_intercept": round(float(l10_bf_int), 5),
            "log10_BF_beta_BMA": round(float(l10_bf_bma), 5),
            "log10_BF_beta_M1_LoF": round(float(mod_bf["M1_LoF_only"]), 5),
            "log10_BF_beta_M2_AM": round(float(mod_bf["M2_AM_only"]), 5),
            "log10_BF_beta_M3_Con": round(float(mod_bf["M3_Constraint_only"]), 5),
            "log10_BF_spatial_pocket": round(float(l10_bf_sp_bma), 5),
            "log10_BF_pocket_sev": round(float(l10_bf_sev_bma), 5),
            "log10_BF_pocket_raw": round(float(l10_bf_raw_bma), 5),
            "log10_BF_geom_pocket": round(float(l10_bf_geom_bma), 5),
            "log10_BF_spatial_cond": round(float(l10_bf_sp_cond), 5),
            "log10_BF_pocket_sev_cond": round(float(l10_bf_sev_cond), 5),
            "log10_BF_pocket_raw_cond": round(float(l10_bf_raw_cond), 5),
            "log10_BF_spatial_GP": round(float(l10_bf_gp), 5),
            "log10_BF_spatial_GP_cond": round(float(l10_bf_gp_cond), 5),
            "log10_BF_global_pocket": round(float(l10_bf_glob_pock), 5),
            "beta_global_pocket": round(float(beta_glob_pock), 4),
            "log10_BF_global_pocket_sev": round(float(l10_bf_glob_pock_sev), 5),
            "log10_BF_global_pocket_sev_cond": round(float(l10_bf_glob_pock_sev_cond), 5),
            "beta_global_pocket_sev": round(float(beta_glob_pock_sev), 4),
            "log10_BF_global_burial": round(float(l10_bf_glob_bur), 5),
            "beta_global_burial": round(float(beta_glob_bur), 4),
            "log10_BF_unified_3D": round(float(l10_bf_unified), 5),
            "delta_log10_BF_3D": round(float(l10_bf_unified - l10_bf_nonspatial), 5),
            "primary_driver_5axis": primary5,
            "top_pocket_channel": top_channel,
            "top_pocket_kind": top_meta.get("kind", ""),
            "top_pocket_pdb": top_meta.get("pdb_filename", ""),
            "top_pocket_rank": int(top_meta.get("pocket_rank", 0)) if top_meta else 0,
            "top_pocket_center_aa": int(top_meta.get("center_aa", -1)) if top_meta else -1,
            "top_pocket_span": top_meta.get("lining_span", ""),
            "top_pocket_vol_A3": float(top_meta.get("vol_A3", 0.0)) if top_meta else 0.0,
            "top_pocket_druggability": float(top_meta.get("druggability", 0.0)) if top_meta else 0.0,
            "top_pocket_plddt": float(top_meta.get("mean_plddt", 0.0)) if top_meta else 0.0,
            "top_pocket_burial": float(top_meta.get("mean_burial", float("nan"))) if top_meta else float("nan"),
            "top_pocket_pip": round(float(top_pip), 4),
            "top_pocket_gamma": round(float(top_gamma), 4),
            "top_pocket_gamma_se": round(float(top_gamma_se), 4),
            "top_pocket_direction": "Risk (+)" if top_gamma >= 0.0 else "Protective (-)",
            "top_pocket_BF": round(float(top_bf_uncond), 4),
            "top_pocket_BF_cond": round(float(top_bf_cond), 4),
            "top_pocket_BF_lovo": round(float(top_bf_lovo), 4) if np.isfinite(top_bf_lovo) else float("nan"),
            "top_pocket_mean_am": round(float(top_mean_am), 3) if np.isfinite(top_mean_am) else float("nan"),
            "top_pocket_ac_case": int(top_sum_y),
            "top_pocket_ac_ctrl": int(top_sum_c),
            "top_pocket_n_enriched_vars": int(top_n_case_vars),
            "top_pocket_max_seq_sep": int(top_max_seq_sep),
            "top_pocket_variants": top_var_str,
            "binder_opportunity_tier": binder_tier,
        })

    return gene_out, pocket_out


def run_spatial_bbmr(
    df_in: pd.DataFrame,
    atlas_h5: str = ATLAS_H5_DEFAULT,
    pocket_cache: Optional[Dict[str, tuple]] = None,
    n_workers: int = 8,
    min_variants: int = 25,
    permute_3d: bool = False,
    perm_seed: int = 42,
    use_hybrid_gaussian_meta: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[Dict[str, object]]]:
    t0 = time.time()
    cfg = BBMRConfig(
        min_variants=min_variants,
        n_workers=n_workers,
        use_hybrid_gaussian_meta=use_hybrid_gaussian_meta,
    )
    plof_set = set(cfg.plof_consequences) | {"pLoF"}
    eps = cfg.clip_prob_eps

    df = df_in[(df_in["ac_case"] + df_in["ac_ctrl"]) >= 1].copy().reset_index(drop=True)
    if "group" not in df.columns:
        df["group"] = "all"
    if "beta_hybrid" in df.columns and "beta" not in df.columns:
        df["beta"] = df["beta_hybrid"]
    if "var_hybrid" in df.columns and "var_beta" not in df.columns:
        df["var_beta"] = df["var_hybrid"]

    # EXACT bbmr log-hazard covariate transforms:
    #   x_con = -ln(1 - clip(prob_0))
    #   x_am  = -ln(1 - clip(am_pathogenicity))
    #   x_lof = 1{consequence in pLoF}
    p_con_raw = pd.to_numeric(df["prob_0"], errors="coerce")
    p_con_fill = float(p_con_raw.mean()) if p_con_raw.notna().any() else 0.1
    x_con_all = -np.log1p(-np.clip(p_con_raw.fillna(p_con_fill).to_numpy(np.float64), eps, 1.0 - eps))

    p_am_raw = pd.to_numeric(df["am_pathogenicity"], errors="coerce")
    p_am_fill = float(p_am_raw.mean()) if p_am_raw.notna().any() else 0.2
    am_prob_all = p_am_raw.to_numpy(np.float64)
    x_am_all = -np.log1p(-np.clip(p_am_raw.fillna(p_am_fill).to_numpy(np.float64), eps, 1.0 - eps))
    # For 3D Pocket x Severity channel, non-missense/unscored sites have 0 severity weight
    x_am_spatial_all = np.where(
        np.isfinite(am_prob_all),
        -np.log1p(-np.clip(np.where(np.isfinite(am_prob_all), am_prob_all, eps), eps, 1.0 - eps)),
        0.0,
    )
    x_lof_all = df["consequence"].astype(str).isin(plof_set).to_numpy(np.float64)

    if pocket_cache is None:
        needed = set(df["pdb_filename"].dropna().astype(str).unique()) - {""}
        pocket_cache = load_pocket_cache(atlas_h5, needed_pdbs=needed)

    all_genes: List[Dict[str, object]] = []
    all_pockets: List[Dict[str, object]] = []
    calibs: List[Dict[str, object]] = []
    mp_ctx = mp.get_context("spawn")

    for grp, g_idx in df.groupby("group", sort=False, observed=True).groups.items():
        tg = time.time()
        ii_grp = np.asarray(g_idx, dtype=np.int64)
        sub = df.iloc[ii_grp].reset_index(drop=True)
        is_meta, b_meta_adj, w_meta_all, off_fb, lam_meta, phi_c, tau0, n_strata = calibrate_cohort(sub, cfg)

        X_all = np.column_stack([x_con_all[ii_grp], x_am_all[ii_grp], x_lof_all[ii_grp]])
        x_am_sp_sub = x_am_spatial_all[ii_grp]
        am_prob_sub = am_prob_all[ii_grp]
        lof_sub = x_lof_all[ii_grp]

        y_all = sub["ac_case"].to_numpy(np.float64)
        c_all = sub["ac_ctrl"].to_numpy(np.float64)
        pdb_all = sub["pdb_filename"].fillna("").astype(str).to_numpy()
        aap_all = sub["aa_pos"].fillna(-1).to_numpy(np.int32)
        aac_all = sub["aa_change"].fillna("").astype(str).to_numpy()
        xyz_all = np.column_stack([
            sub["x3d"].to_numpy(np.float32),
            sub["y3d"].to_numpy(np.float32),
            sub["z3d"].to_numpy(np.float32),
        ])
        pld_all = sub["plddt"].to_numpy(np.float32)
        bur_all = sub["burial"].to_numpy(np.float32)
        ppr_all = sub["pocket_prox"].to_numpy(np.float32)

        gene_ids = sub["gene_id"].astype(str).to_numpy()
        gene_names = sub["gene_name"].astype(str).to_numpy()

        packets = []
        idx_by_gene = pd.Series(np.arange(len(sub))).groupby(gene_ids, sort=False)
        for gid, idx_s in idx_by_gene:
            idx = idx_s.to_numpy(np.int64)
            if len(idx) < min_variants:
                continue
            gname = gene_names[idx[0]]
            p_g = pdb_all[idx]
            u_frags = set(p_g) - {""}
            g_pmap = {fn: pocket_cache[fn] for fn in u_frags if fn in pocket_cache}
            packets.append((
                gid, gname, str(grp),
                y_all[idx], c_all[idx], is_meta[idx], b_meta_adj[idx], w_meta_all[idx], off_fb[idx],
                X_all[idx], x_am_sp_sub[idx], am_prob_sub[idx],
                int(np.sum(lof_sub[idx] > 0.5)), int(np.sum(is_meta[idx])),
                p_g, aap_all[idx], aac_all[idx], xyz_all[idx], pld_all[idx], bur_all[idx], ppr_all[idx],
                g_pmap
            ))

        cfg_d = {
            "prior_scales": cfg.prior_scales,
            "nuisance_intercept_sd": cfg.nuisance_intercept_sd,
            "gene_overdisp_trigger": cfg.gene_overdisp_trigger,
            "max_gene_rho": cfg.max_gene_rho,
            "min_gene_phi": cfg.min_gene_phi,
            "permute_3d": permute_3d,
            "perm_seed": perm_seed,
        }

        chunk_sz = max(1, (len(packets) + n_workers * 6 - 1) // (n_workers * 6))
        chunks = [
            (packets[i : i + chunk_sz], phi_c, tau0, {**cfg_d, "perm_seed": perm_seed + i})
            for i in range(0, len(packets), chunk_sz)
        ]

        grp_genes = []
        grp_pockets = []
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as pool:
            for g_res, p_res in pool.map(_fit_sbbmr_gene_chunk, chunks):
                grp_genes.extend(g_res)
                grp_pockets.extend(p_res)

        gdf = pd.DataFrame(grp_genes)
        giant = gdf[gdf["n_variants"] >= 1500]
        cal = {
            "group": str(grp),
            "n_variants": int(len(sub)),
            "n_genes_tested": int(len(gdf)),
            "n_genes_3d_tested": int((gdf["n_spatial_candidates"] >= 1).sum()),
            "n_an_strata": int(n_strata),
            "lam_meta": round(float(lam_meta), 4),
            "phi_cohort": round(float(phi_c), 3),
            "tau0_null_sd": round(float(tau0), 5),
            "med_BF_nonspatial": round(float(gdf["log10_BF_nonspatial"].median()), 4),
            "med_BF_spatial_pocket": round(float(gdf.loc[gdf["n_spatial_candidates"] >= 1, "log10_BF_spatial_pocket"].median()), 4),
            "med_BF_pocket_sev": round(float(gdf.loc[gdf["n_spatial_candidates"] >= 1, "log10_BF_pocket_sev"].median()), 4),
            "med_BF_spatial_cond": round(float(gdf.loc[gdf["n_spatial_candidates"] >= 1, "log10_BF_spatial_cond"].median()), 4),
            "med_BF_unified_3D": round(float(gdf["log10_BF_unified_3D"].median()), 4),
            "n_nonspatial_ge2": int((gdf["log10_BF_nonspatial"] >= 2.0).sum()),
            "n_unified_3D_ge2": int((gdf["log10_BF_unified_3D"] >= 2.0).sum()),
            "n_spatial_pocket_ge2": int((gdf["log10_BF_spatial_pocket"] >= 2.0).sum()),
            "n_pocket_sev_ge2": int((gdf["log10_BF_pocket_sev"] >= 2.0).sum()),
            "n_spatial_cond_ge2": int((gdf["log10_BF_spatial_cond"] >= 2.0).sum()),
            "n_missed_rescued_ge2": int(((gdf["log10_BF_nonspatial"] < 2.0) & ((gdf["log10_BF_unified_3D"] >= 2.0) | (gdf["log10_BF_spatial_pocket"] >= 2.0) | (gdf["log10_BF_spatial_cond"] >= 2.0))).sum()),
            "n_giant_genes": int(len(giant)),
            "n_giant_unified_ge2": int((giant["log10_BF_unified_3D"] >= 2.0).sum()),
            "n_giant_spatial_ge2": int((giant["log10_BF_spatial_pocket"] >= 2.0).sum()),
            "elapsed_sec": round(time.time() - tg, 1),
        }
        calibs.append(cal)
        all_genes.extend(grp_genes)
        all_pockets.extend(grp_pockets)
        print(
            f"[sBBMR {grp}] genes={cal['n_genes_tested']:,} (3D={cal['n_genes_3d_tested']:,}), "
            f"phi={cal['phi_cohort']}, tau0={cal['tau0_null_sd']}, "
            f"med(nonsp)={cal['med_BF_nonspatial']}, med(sp)={cal['med_BF_spatial_pocket']}, med(cond)={cal['med_BF_spatial_cond']}, "
            f"nonsp>=2:{cal['n_nonspatial_ge2']}, unif3D>=2:{cal['n_unified_3D_ge2']}, "
            f"sp_pock>=2:{cal['n_spatial_pocket_ge2']} (sev:{cal['n_pocket_sev_ge2']}), cond>=2:{cal['n_spatial_cond_ge2']}, "
            f"rescued:{cal['n_missed_rescued_ge2']}, giant_sp>=2:{cal['n_giant_spatial_ge2']}/{cal['n_giant_genes']} "
            f"({cal['elapsed_sec']}s)",
            flush=True,
        )

    print(f"[sBBMR TOTAL] Done in {time.time()-t0:.1f}s", flush=True)
    return pd.DataFrame(all_genes), pd.DataFrame(all_pockets), calibs


# =============================================================================
# 2. EXACT CLOSED-FORM SPATIAL BAYESIAN GAUSSIAN META-REGRESSION (sBGMR)
# =============================================================================

def _fit_sbgmr_gene_chunk(args) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    gene_packets, tau0, cfg_d = args
    prior_scales = tuple(cfg_d["prior_scales"])
    mad_trigger = float(cfg_d["gene_mad_trigger"])
    permute_3d = bool(cfg_d.get("permute_3d", False))
    perm_seed = int(cfg_d.get("perm_seed", 42))

    mid_idx = min(1, len(prior_scales) - 1)
    mid_scale = prior_scales[mid_idx]
    tau_nuis = math.hypot(tau0, mid_scale)
    ln10 = math.log(10.0)
    ln2 = math.log(2.0)
    ln3 = math.log(3.0)
    ln4 = math.log(4.0)
    ln_s = math.log(len(prior_scales))
    ln7 = math.log(len(MOD_SPECS))

    gene_out: List[Dict[str, object]] = []
    pocket_out: List[Dict[str, object]] = []
    rng = np.random.default_rng(perm_seed)

    for pkt in gene_packets:
        (
            gid, gname, grp, b, w, X_raw, x_am_raw, am_prob_raw, n_plof, n_mis, sum_mac,
            pdb_fns, aa_pos, aa_chg, xyz, plddt, burial, pocket_prox,
            gene_pockets_map
        ) = pkt

        n = len(b)
        w_eff = w
        mad_g = 1.0
        if n >= 10:
            zg = b * np.sqrt(w)
            mad_g = float(np.median(np.abs(zg - np.median(zg))) * 1.4826)
            if mad_g > mad_trigger:
                w_eff = w / (mad_g ** 2)

        W0 = float(np.sum(w_eff))
        if W0 <= 1e-10:
            continue

        ones = np.ones((n, 1), dtype=np.float64)
        lm00, th00, _ = fit_gaussian_exact(b, w_eff, ones, np.array([tau0]))

        lm10_list = []
        th_int_mid = th00
        for idx_s, s in enumerate(prior_scales):
            lm_s, th_s, _ = fit_gaussian_exact(
                b, w_eff, ones, np.array([math.hypot(tau0, s)])
            )
            lm10_list.append(lm_s)
            if idx_s == mid_idx:
                th_int_mid = th_s
        lm10 = float(logsumexp(lm10_list) - ln_s)
        l10_bf_int = (lm10 - lm00) / ln10

        Xc = X_raw - (w_eff @ X_raw) / W0
        lmb0 = lm10_list[mid_idx]
        mod_bf: Dict[str, float] = {}
        mod_lms: List[float] = []
        act_m7: List[int] = []
        lm_func0 = lmb0
        th_func0 = th_int_mid.copy()

        for m_name, cols_idx in MOD_SPECS:
            act = [j for j in cols_idx if np.ptp(Xc[:, j]) > 1e-8]
            if not act:
                mod_bf[m_name] = 0.0
                mod_lms.append(lmb0)
                continue
            Xf = np.hstack([ones, Xc[:, act]])
            lms_m = []
            for idx_s, s in enumerate(prior_scales):
                lm_b, th_b, _ = fit_gaussian_exact(
                    b, w_eff, Xf, np.array([tau_nuis] + [s] * len(act))
                )
                lms_m.append(lm_b)
                if idx_s == mid_idx and m_name == "M7_AM_LoF_Constraint":
                    act_m7 = act
                    lm_func0 = lm_b
                    th_func0 = th_b.copy()
            lm_m = float(logsumexp(lms_m) - ln_s)
            mod_lms.append(lm_m)
            mod_bf[m_name] = (lm_m - lmb0) / ln10

        lm_bma = float(logsumexp(mod_lms) - ln7)
        l10_bf_bma = (lm_bma - lmb0) / ln10
        lm_slope_only = lm00 + (lm_bma - lmb0)
        lm_nonspatial = float(logsumexp([lm10, lm_slope_only, lm_bma]) - ln3)
        l10_bf_nonspatial = (lm_nonspatial - lm00) / ln10

        # 3D Spatial Layer
        if permute_3d:
            f_m = np.isfinite(xyz[:, 0]) & (plddt >= 50.0) & (pdb_fns != "")
            f_i = np.where(f_m)[0]
            if len(f_i) >= 4:
                perm = rng.permutation(f_i)
                xyz = xyz.copy(); xyz[f_i] = xyz[perm]
                plddt = plddt.copy(); plddt[f_i] = plddt[perm]
                burial = burial.copy(); burial[f_i] = burial[perm]
                pocket_prox = pocket_prox.copy(); pocket_prox[f_i] = pocket_prox[perm]
                pdb_fns = pdb_fns.copy(); pdb_fns[f_i] = pdb_fns[perm]
                aa_pos = aa_pos.copy(); aa_pos[f_i] = aa_pos[perm]

        bases, meta_list, gp_pack = build_gene_spatial_bases(
            pdb_fns, aa_pos, xyz, plddt, burial, pocket_prox, gene_pockets_map
        )
        n_folded_3d = int(np.sum(np.isfinite(xyz[:, 0]) & (plddt >= 50.0) & (pdb_fns != "")))
        n_cand = len(bases)
        n_geom = sum(1 for md in meta_list if md["kind"] == "geom_pocket")

        l10_bf_sp_bma = 0.0
        l10_bf_sev_bma = 0.0
        l10_bf_raw_bma = 0.0
        l10_bf_geom_bma = 0.0
        l10_bf_sp_cond = 0.0
        l10_bf_sev_cond = 0.0
        l10_bf_raw_cond = 0.0
        l10_bf_gp = 0.0
        l10_bf_gp_cond = 0.0
        l10_bf_glob_pock = 0.0
        beta_glob_pock = 0.0
        l10_bf_glob_pock_sev = 0.0
        beta_glob_pock_sev = 0.0
        l10_bf_glob_pock_sev_cond = 0.0
        l10_bf_glob_bur = 0.0
        beta_glob_bur = 0.0
        l10_bf_unified = l10_bf_nonspatial

        top_channel = ""
        top_bf_uncond = 0.0
        top_bf_cond = 0.0
        top_pip = 0.0
        top_gamma = 0.0
        top_gamma_se = 0.0
        top_bf_lovo = float("nan")
        top_mean_am = float("nan")
        top_meta: Dict[str, object] = {}
        top_n_enr_vars = 0
        top_max_seq_sep = 0
        top_var_str = ""
        n_pos_pockets = 0
        n_neg_pockets = 0
        has_opposing_pockets = False
        tau2_re = 0.0

        if n_cand >= 1:
            X_func_base0 = np.hstack([ones, Xc[:, act_m7]]) if act_m7 else ones
            prior_func_base = np.array([tau_nuis] + [mid_scale] * len(act_m7), dtype=np.float64)

            # Random-effects variant-level heterogeneity (DerSimonian-Laird on non-spatial M7 residuals)
            if cfg_d.get("use_spatial_re", True):
                r_m7 = b - X_func_base0 @ th_func0
                Q_m7 = float(np.sum(w_eff * (r_m7 ** 2)))
                df_m7 = max(n - X_func_base0.shape[1], 1)
                C_m7 = W0 - float(np.sum(w_eff ** 2)) / W0
                tau2_re = max(0.0, (Q_m7 - df_m7) / max(C_m7, 1e-12))
                w_sp = 1.0 / (1.0 / w_eff + tau2_re)
            else:
                w_sp = w_eff
            W_sp = float(np.sum(w_sp))

            # Refit intercept & M7 baselines under random-effects precision w_sp with mild residual Winsorization (|z_RE| <= 3.5)
            z_cap = float(cfg_d.get("spatial_z_cap", 3.5)) if cfg_d.get("use_spatial_re", True) else 0.0
            if act_m7:
                Xc_sp = X_raw - (w_sp @ X_raw) / W_sp
                X_func_base = np.hstack([ones, Xc_sp[:, act_m7]])
                lm_func0_sp, th_func0_sp, _ = fit_gaussian_exact(b, w_sp, X_func_base, prior_func_base)
            else:
                X_func_base = ones
                lm_func0_sp, th_func0_sp, _ = fit_gaussian_exact(b, w_sp, ones, np.array([tau_nuis]))

            if z_cap > 0.0:
                mu_f0 = X_func_base @ th_func0_sp
                r_f0 = b - mu_f0
                lim = z_cap / np.sqrt(w_sp)
                b_sp = mu_f0 + np.clip(r_f0, -lim, lim)
                lm_func0_sp, th_func0_sp, _ = fit_gaussian_exact(b_sp, w_sp, X_func_base, prior_func_base)
            else:
                b_sp = b

            lmb0_sp, th_int_sp, _ = fit_gaussian_exact(b_sp, w_sp, ones, np.array([tau_nuis]))
            g_u0 = w_sp * (b_sp - th_int_sp[0])
            g_f0 = w_sp * (b_sp - X_func_base @ th_func0_sp) if act_m7 else g_u0

            # Global structural pocket-druggability, pocket x AM severity, and core burial (100% exact closed-form!)
            pprox_clean = np.where(np.isfinite(pocket_prox), pocket_prox, 0.0).astype(np.float64)
            bur_clean = np.where(np.isfinite(burial), burial, 0.0).astype(np.float64)
            glob_mat = np.column_stack([pprox_clean, pprox_clean * x_am_raw, bur_clean])
            glob_c = glob_mat - (w_sp @ glob_mat)[None, :] / W_sp
            dlm_g, b_g, _ = _quad_laplace_screen(
                glob_c, g_u0, w_sp, ones, np.array([1.0 / (tau_nuis ** 2)]), prior_scales
            )
            l10_bf_glob_pock, beta_glob_pock = float(dlm_g[0] / ln10), float(b_g[0])
            l10_bf_glob_pock_sev, beta_glob_pock_sev = float(dlm_g[1] / ln10), float(b_g[1])
            l10_bf_glob_bur, beta_glob_bur = float(dlm_g[2] / ln10), float(b_g[2])
            if act_m7 and np.ptp(glob_c[:, 1]) > 1e-6:
                dlm_gc, _, _ = _quad_laplace_screen(
                    glob_c[:, 1:2], g_f0, w_sp, X_func_base, 1.0 / (prior_func_base ** 2), prior_scales
                )
                l10_bf_glob_pock_sev_cond = float(dlm_gc[0] / ln10)
            else:
                l10_bf_glob_pock_sev_cond = l10_bf_glob_pock_sev

            # Dual-channel exact closed-form Schur-complement evaluation under random-effects w_sp
            Psi_raw = np.column_stack(bases)
            Psi_raw_c = Psi_raw - (w_sp @ Psi_raw)[None, :] / W_sp
            Psi_sev = Psi_raw * x_am_raw[:, None]
            Psi_sev_c = Psi_sev - (w_sp @ Psi_sev)[None, :] / W_sp
            geom_indices = [i for i, md in enumerate(meta_list) if md["kind"] == "geom_pocket"]

            dlm_sev_u, gam_sev_u, se_sev_u = _quad_laplace_screen(
                Psi_sev_c, g_u0, w_sp, ones, np.array([1.0 / (tau_nuis ** 2)]), prior_scales
            )
            dlm_raw_u, gam_raw_u, se_raw_u = _quad_laplace_screen(
                Psi_raw_c, g_u0, w_sp, ones, np.array([1.0 / (tau_nuis ** 2)]), prior_scales
            )
            lm_sev_u = lmb0_sp + dlm_sev_u
            lm_raw_u = lmb0_sp + dlm_raw_u

            if act_m7:
                dlm_sev_c, gam_sev_c, _ = _quad_laplace_screen(
                    Psi_sev_c, g_f0, w_sp, X_func_base, 1.0 / (prior_func_base ** 2), prior_scales
                )
                dlm_raw_c, gam_raw_c, _ = _quad_laplace_screen(
                    Psi_raw_c, g_f0, w_sp, X_func_base, 1.0 / (prior_func_base ** 2), prior_scales
                )
                lm_sev_c = lm_func0_sp + dlm_sev_c
                lm_raw_c = lm_func0_sp + dlm_raw_c
            else:
                lm_sev_c, gam_sev_c = lm_sev_u.copy(), gam_sev_u.copy()
                lm_raw_c, gam_raw_c = lm_raw_u.copy(), gam_raw_u.copy()

            lnK = math.log(n_cand)
            lm_sev_bma = float(logsumexp(lm_sev_u) - lnK)
            lm_raw_bma = float(logsumexp(lm_raw_u) - lnK)
            lm_sp_bma = float(logsumexp([lm_sev_bma, lm_raw_bma]) - ln2)

            lm_sev_cbma = float(logsumexp(lm_sev_c) - lnK)
            lm_raw_cbma = float(logsumexp(lm_raw_c) - lnK)
            lm_func_sp_bma = float(logsumexp([lm_sev_cbma, lm_raw_cbma]) - ln2)

            l10_bf_sev_bma = (lm_sev_bma - lmb0_sp) / ln10
            l10_bf_raw_bma = (lm_raw_bma - lmb0_sp) / ln10
            l10_bf_sp_bma = (lm_sp_bma - lmb0_sp) / ln10

            l10_bf_sev_cond = (lm_sev_cbma - lm_func0_sp) / ln10
            l10_bf_raw_cond = (lm_raw_cbma - lm_func0_sp) / ln10
            l10_bf_sp_cond = (lm_func_sp_bma - lm_func0_sp) / ln10

            if geom_indices:
                lnKg = math.log(len(geom_indices))
                lm_g_sev = float(logsumexp(lm_sev_u[geom_indices]) - lnKg)
                lm_g_raw = float(logsumexp(lm_raw_u[geom_indices]) - lnKg)
                l10_bf_geom_bma = (float(logsumexp([lm_g_sev, lm_g_raw]) - ln2) - lmb0_sp) / ln10

            # Opposing-polarity pockets (e.g. GoF height-increasing vs LoF height-decreasing 3D pockets!)
            bf_raw_arr = (lm_raw_u - lmb0_sp) / ln10
            bf_sev_arr = (lm_sev_u - lmb0_sp) / ln10
            n_pos_pockets = int(np.sum(((bf_sev_arr >= 1.8) & (gam_sev_u > 0.0)) | ((bf_raw_arr >= 1.8) & (gam_raw_u > 0.0))))
            n_neg_pockets = int(np.sum(((bf_sev_arr >= 1.8) & (gam_sev_u < 0.0)) | ((bf_raw_arr >= 1.8) & (gam_raw_u < 0.0))))
            has_opposing_pockets = (n_pos_pockets >= 1) and (n_neg_pockets >= 1)

            # Exact closed-form 3D Gaussian Process field under random-effects precision w_sp
            lm_gp_val = lmb0_sp
            if gp_pack is not None:
                U_gp, sd_gp = gp_pack
                U_c = U_gp - (w_sp @ U_gp) / W_sp
                X_gp = np.hstack([ones, U_c])
                lms_gp = [
                    fit_gaussian_exact(b_sp, w_sp, X_gp, np.concatenate(([tau_nuis], s * sd_gp)))[0]
                    for s in prior_scales
                ]
                lm_gp_val = float(logsumexp(lms_gp) - ln_s)
                l10_bf_gp = (lm_gp_val - lmb0_sp) / ln10

                if act_m7:
                    X_fgp = np.hstack([X_func_base, U_c])
                    lms_fgp = [
                        fit_gaussian_exact(b_sp, w_sp, X_fgp, np.concatenate((prior_func_base, s * sd_gp)))[0]
                        for s in prior_scales
                    ]
                    l10_bf_gp_cond = (float(logsumexp(lms_fgp) - ln_s) - lm_func0_sp) / ln10
                else:
                    l10_bf_gp_cond = l10_bf_gp

            dlm_sp = lm_sp_bma - lmb0_sp
            dlm_cond = lm_func_sp_bma - lm_func0_sp
            dlm_gp = lm_gp_val - lmb0_sp
            lm_sp_only = lm00 + dlm_sp
            lm_sp_with_int = lmb0 + dlm_sp
            lm_func_sp_joint = lm_bma + dlm_cond
            lm_gp_rel = lmb0 + dlm_gp
            lm_gpock_only = lm00 + l10_bf_glob_pock_sev * ln10
            lm_gpock_cond = lm_bma + l10_bf_glob_pock_sev_cond * ln10
            lm_spatial_joint = float(
                logsumexp([lm_sp_only, lm_sp_with_int, lm_func_sp_joint, lm_gp_rel, lm_gpock_only, lm_gpock_cond]) - math.log(6.0)
            )
            lm_unified = float(logsumexp([lm_nonspatial, lm_spatial_joint]) - ln2)
            l10_bf_unified = (lm_unified - lm00) / ln10

            use_sev = max(l10_bf_sev_bma, l10_bf_sev_cond) >= max(l10_bf_raw_bma, l10_bf_raw_cond)
            top_channel = "Pocket x AlphaMissense" if use_sev else "Pure 3D Pocket"
            lm_u_use = lm_sev_u if use_sev else lm_raw_u
            lm_c_use = lm_sev_c if use_sev else lm_raw_c
            gam_u_use = gam_sev_u if use_sev else gam_raw_u
            gam_c_use = gam_sev_c if use_sev else gam_raw_c
            se_u_use = se_sev_u if use_sev else se_raw_u
            Psi_use = Psi_sev if use_sev else Psi_raw

            pips_u = np.exp(lm_u_use - float(logsumexp(lm_u_use)))
            pips_c = np.exp(lm_c_use - float(logsumexp(lm_c_use)))
            use_cond_rank = (l10_bf_sev_cond if use_sev else l10_bf_raw_cond) >= (l10_bf_sev_bma if use_sev else l10_bf_raw_bma)
            best_k = int(np.argmax(lm_c_use if use_cond_rank else lm_u_use))

            top_bf_uncond = (lm_u_use[best_k] - lmb0_sp) / ln10
            top_bf_cond = (lm_c_use[best_k] - lm_func0_sp) / ln10
            top_pip = float(pips_c[best_k] if use_cond_rank else pips_u[best_k])
            top_gamma = float(gam_u_use[best_k])
            top_gamma_se = float(se_u_use[best_k])
            top_meta = meta_list[best_k]

            best_psi_raw = bases[best_k]
            best_psi_eff = Psi_use[:, best_k]
            in_p = best_psi_raw >= 0.50
            dir_sign = 1.0 if top_gamma >= 0.0 else -1.0
            enr_score = dir_sign * (b * w_sp) * best_psi_eff
            enr_mask = in_p & (enr_score > 0.0) & (np.abs(b * np.sqrt(w_sp)) >= 1.5)
            top_n_enr_vars = int(np.sum(enr_mask))
            if top_n_enr_vars >= 1:
                am_e = am_prob_raw[enr_mask]
                if np.any(np.isfinite(am_e)):
                    top_mean_am = float(np.nanmean(am_e))
            if top_n_enr_vars >= 2:
                enr_aa = aa_pos[enr_mask]
                top_max_seq_sep = int(np.max(enr_aa) - np.min(enr_aa))

            if max(l10_bf_sp_bma, l10_bf_sp_cond, l10_bf_sev_bma, top_bf_uncond) >= 1.5 or (l10_bf_nonspatial < 2.0 and l10_bf_unified >= 1.8):
                in_idx = np.where(in_p)[0]
                ord_v = in_idx[np.argsort(-enr_score[in_idx])[:6]]
                top_var_str = ", ".join(
                    f"{aa_chg[i]}({b[i]:+.2f}SD,Z={b[i]*math.sqrt(w_eff[i]):+.1f},AM={am_prob_raw[i]:.2f})"
                    if np.isfinite(am_prob_raw[i]) else f"{aa_chg[i]}({b[i]:+.2f}SD,Z={b[i]*math.sqrt(w_eff[i]):+.1f})"
                    for i in ord_v if aa_chg[i]
                )
                if len(in_idx) >= 3:
                    drop_i = int(ord_v[0])
                    keep = np.ones(n, dtype=bool)
                    keep[drop_i] = False
                    bk, wk = b_sp[keep], w_sp[keep]
                    onesk = ones[keep]
                    psik = best_psi_eff[keep]
                    psikc = psik - float(wk @ psik) / max(float(np.sum(wk)), 1e-10)
                    lmb0_k, _, _ = fit_gaussian_exact(bk, wk, onesk, np.array([tau_nuis]))
                    X_spk = np.column_stack([onesk[:, 0], psikc])
                    lms_lovo = [
                        fit_gaussian_exact(bk, wk, X_spk, np.array([tau_nuis, s]))[0]
                        for s in prior_scales
                    ]
                    top_bf_lovo = (float(logsumexp(lms_lovo) - ln_s) - lmb0_k) / ln10

                for k_i in np.argsort(-lm_u_use)[:5]:
                    if (lm_u_use[k_i] - lmb0_sp) / ln10 >= 1.0 or (lm_c_use[k_i] - lm_func0_sp) / ln10 >= 1.0 or k_i == best_k:
                        md = meta_list[k_i]
                        pocket_out.append({
                            "gene_id": gid,
                            "gene_name": gname,
                            "group": grp,
                            "pdb_filename": md["pdb_filename"],
                            "kind": md["kind"],
                            "channel": top_channel,
                            "pocket_rank": md["pocket_rank"],
                            "center_aa": md["center_aa"],
                            "lining_span": md["lining_span"],
                            "cx": md["cx"], "cy": md["cy"], "cz": md["cz"],
                            "vol_A3": md["vol_A3"],
                            "mean_psp": md["mean_psp"],
                            "apolar_frac": md["apolar_frac"],
                            "mean_plddt": md["mean_plddt"],
                            "druggability": md["druggability"],
                            "mean_burial": md["mean_burial"],
                            "n_lining_res": md["n_lining_res"],
                            "n_variants_in_pocket": md["n_variants_in_pocket"],
                            "gamma_pocket_sd": round(float(gam_u_use[k_i]), 4),
                            "gamma_cond_sd": round(float(gam_c_use[k_i]), 4),
                            "gamma_se": round(float(se_u_use[k_i]), 4),
                            "log10_BF_pocket": round(float((lm_u_use[k_i] - lmb0_sp) / ln10), 4),
                            "log10_BF_pocket_cond": round(float((lm_c_use[k_i] - lm_func0_sp) / ln10), 4),
                            "log10_BF_pocket_sev": round(float((lm_sev_u[k_i] - lmb0_sp) / ln10), 4),
                            "log10_BF_pocket_raw": round(float((lm_raw_u[k_i] - lmb0_sp) / ln10), 4),
                            "pip_uncond": round(float(pips_u[k_i]), 4),
                            "pip_cond": round(float(pips_c[k_i]), 4),
                            "is_top_pocket": bool(k_i == best_k),
                        })

        has_sp_sig = (
            (l10_bf_sp_bma >= 1.5)
            or (l10_bf_sp_cond >= 1.5)
            or (l10_bf_sev_bma >= 1.5)
            or (l10_bf_glob_pock_sev >= 1.8)
            or (l10_bf_glob_pock_sev_cond >= 1.5)
            or (l10_bf_gp >= 1.5)
        )
        binder_tier = _classify_binder_tier(top_meta, has_sp_sig)
        atomic5 = {
            "Intercept": l10_bf_int,
            "pLoF (M1)": mod_bf["M1_LoF_only"],
            "AlphaMissense (M2)": mod_bf["M2_AM_only"],
            "Constraint (M3)": mod_bf["M3_Constraint_only"],
            "3D Spatial Pocket": max(l10_bf_sp_bma, l10_bf_gp, l10_bf_glob_pock_sev),
        }
        primary5 = max(atomic5, key=atomic5.get)

        gene_out.append({
            "gene_id": gid,
            "gene_name": gname,
            "group": grp,
            "n_variants": int(n),
            "n_pLoF": int(n_plof),
            "n_missense": int(n_mis),
            "n_folded_3d": int(n_folded_3d),
            "n_spatial_candidates": int(n_cand),
            "n_geom_pockets": int(n_geom),
            "sum_mac": int(sum_mac),
            "mad_gene": round(float(mad_g), 4),
            "tau_re_gene": round(float(math.sqrt(tau2_re)), 5),
            "log10_BF_nonspatial": round(float(l10_bf_nonspatial), 5),
            "log10_BF_intercept": round(float(l10_bf_int), 5),
            "log10_BF_beta_BMA": round(float(l10_bf_bma), 5),
            "log10_BF_beta_M1_LoF": round(float(mod_bf["M1_LoF_only"]), 5),
            "log10_BF_beta_M2_AM": round(float(mod_bf["M2_AM_only"]), 5),
            "log10_BF_beta_M3_Con": round(float(mod_bf["M3_Constraint_only"]), 5),
            "log10_BF_spatial_pocket": round(float(l10_bf_sp_bma), 5),
            "log10_BF_pocket_sev": round(float(l10_bf_sev_bma), 5),
            "log10_BF_pocket_raw": round(float(l10_bf_raw_bma), 5),
            "log10_BF_geom_pocket": round(float(l10_bf_geom_bma), 5),
            "log10_BF_spatial_cond": round(float(l10_bf_sp_cond), 5),
            "log10_BF_pocket_sev_cond": round(float(l10_bf_sev_cond), 5),
            "log10_BF_pocket_raw_cond": round(float(l10_bf_raw_cond), 5),
            "log10_BF_spatial_GP": round(float(l10_bf_gp), 5),
            "log10_BF_spatial_GP_cond": round(float(l10_bf_gp_cond), 5),
            "log10_BF_global_pocket": round(float(l10_bf_glob_pock), 5),
            "beta_global_pocket": round(float(beta_glob_pock), 4),
            "log10_BF_global_pocket_sev": round(float(l10_bf_glob_pock_sev), 5),
            "log10_BF_global_pocket_sev_cond": round(float(l10_bf_glob_pock_sev_cond), 5),
            "beta_global_pocket_sev": round(float(beta_glob_pock_sev), 4),
            "log10_BF_global_burial": round(float(l10_bf_glob_bur), 5),
            "beta_global_burial": round(float(beta_glob_bur), 4),
            "log10_BF_unified_3D": round(float(l10_bf_unified), 5),
            "delta_log10_BF_3D": round(float(l10_bf_unified - l10_bf_nonspatial), 5),
            "primary_driver_5axis": primary5,
            "has_opposing_pockets": bool(has_opposing_pockets),
            "n_pos_pockets": int(n_pos_pockets),
            "n_neg_pockets": int(n_neg_pockets),
            "top_pocket_channel": top_channel,
            "top_pocket_kind": top_meta.get("kind", ""),
            "top_pocket_pdb": top_meta.get("pdb_filename", ""),
            "top_pocket_rank": int(top_meta.get("pocket_rank", 0)) if top_meta else 0,
            "top_pocket_center_aa": int(top_meta.get("center_aa", -1)) if top_meta else -1,
            "top_pocket_span": top_meta.get("lining_span", ""),
            "top_pocket_vol_A3": float(top_meta.get("vol_A3", 0.0)) if top_meta else 0.0,
            "top_pocket_druggability": float(top_meta.get("druggability", 0.0)) if top_meta else 0.0,
            "top_pocket_plddt": float(top_meta.get("mean_plddt", 0.0)) if top_meta else 0.0,
            "top_pocket_burial": float(top_meta.get("mean_burial", float("nan"))) if top_meta else float("nan"),
            "top_pocket_pip": round(float(top_pip), 4),
            "top_pocket_gamma": round(float(top_gamma), 4),
            "top_pocket_gamma_se": round(float(top_gamma_se), 4),
            "top_pocket_direction": "Height-Increasing (+)" if top_gamma >= 0.0 else "Height-Decreasing (-)",
            "top_pocket_BF": round(float(top_bf_uncond), 4),
            "top_pocket_BF_cond": round(float(top_bf_cond), 4),
            "top_pocket_BF_lovo": round(float(top_bf_lovo), 4) if np.isfinite(top_bf_lovo) else float("nan"),
            "top_pocket_mean_am": round(float(top_mean_am), 3) if np.isfinite(top_mean_am) else float("nan"),
            "top_pocket_n_enriched_vars": int(top_n_enr_vars),
            "top_pocket_max_seq_sep": int(top_max_seq_sep),
            "top_pocket_variants": top_var_str,
            "binder_opportunity_tier": binder_tier,
        })

    return gene_out, pocket_out


def run_spatial_bgmr(
    df_in: pd.DataFrame,
    atlas_h5: str = ATLAS_H5_DEFAULT,
    pocket_cache: Optional[Dict[str, tuple]] = None,
    n_workers: int = 8,
    min_variants: int = 25,
    permute_3d: bool = False,
    perm_seed: int = 42,
    use_spatial_re: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    t0 = time.time()
    cfg = BGMRConfig(min_variants=min_variants, n_workers=n_workers)
    plof_set = set(cfg.plof_consequences) | {"pLoF"}
    eps = cfg.clip_prob_eps

    df = df_in.reset_index(drop=True)
    if pocket_cache is None:
        needed = set(df["pdb_filename"].dropna().astype(str).unique()) - {""}
        pocket_cache = load_pocket_cache(atlas_h5, needed_pdbs=needed)

    b_adj, w_all, cal_info = calibrate_gaussian_cohort(df, cfg)
    tau0 = float(cal_info["tau0_null_sd"])

    # EXACT bgmr log-hazard covariate transforms
    p_con_raw = pd.to_numeric(df["prob_0"], errors="coerce")
    p_con_fill = float(p_con_raw.mean()) if p_con_raw.notna().any() else 0.1
    x_con_all = -np.log1p(-np.clip(p_con_raw.fillna(p_con_fill).to_numpy(np.float64), eps, 1.0 - eps))

    p_am_raw = pd.to_numeric(df["am_pathogenicity"], errors="coerce")
    p_am_fill = float(p_am_raw.mean()) if p_am_raw.notna().any() else 0.2
    am_prob_all = p_am_raw.to_numpy(np.float64)
    x_am_all = -np.log1p(-np.clip(p_am_raw.fillna(p_am_fill).to_numpy(np.float64), eps, 1.0 - eps))
    x_am_spatial_all = np.where(
        np.isfinite(am_prob_all),
        -np.log1p(-np.clip(np.where(np.isfinite(am_prob_all), am_prob_all, eps), eps, 1.0 - eps)),
        0.0,
    )
    cons = df["consequence"].astype(str).to_numpy()
    is_plof = np.isin(cons, list(plof_set)).astype(np.float64)
    is_mis = (cons == "missense_variant").astype(np.float64)
    X_all = np.column_stack([x_con_all, x_am_all, is_plof])

    mac_col = df["mac"] if "mac" in df.columns else pd.Series(1.0, index=df.index)
    mac_all = pd.to_numeric(mac_col, errors="coerce").fillna(1.0).to_numpy(np.float64)
    pdb_all = df["pdb_filename"].fillna("").astype(str).to_numpy()
    aap_all = df["aa_pos"].fillna(-1).to_numpy(np.int32)
    aac_all = df["aa_change"].fillna("").astype(str).to_numpy()
    xyz_all = np.column_stack([
        df["x3d"].to_numpy(np.float32),
        df["y3d"].to_numpy(np.float32),
        df["z3d"].to_numpy(np.float32),
    ])
    pld_all = df["plddt"].to_numpy(np.float32)
    bur_all = df["burial"].to_numpy(np.float32)
    ppr_all = df["pocket_prox"].to_numpy(np.float32)

    gene_ids = df["gene_id"].astype(str).to_numpy()
    gene_names = df["gene_name"].astype(str).to_numpy()

    packets = []
    idx_by_gene = pd.Series(np.arange(len(df))).groupby(gene_ids, sort=False)
    for gid, idx_s in idx_by_gene:
        idx = idx_s.to_numpy(np.int64)
        if len(idx) < min_variants:
            continue
        gname = gene_names[idx[0]]
        p_g = pdb_all[idx]
        u_frags = set(p_g) - {""}
        g_pmap = {fn: pocket_cache[fn] for fn in u_frags if fn in pocket_cache}
        packets.append((
            gid, gname, "Standing_Height",
            b_adj[idx], w_all[idx], X_all[idx], x_am_spatial_all[idx], am_prob_all[idx],
            int(np.sum(is_plof[idx] > 0.5)), int(np.sum(is_mis[idx] > 0.5)), int(np.sum(mac_all[idx])),
            p_g, aap_all[idx], aac_all[idx], xyz_all[idx], pld_all[idx], bur_all[idx], ppr_all[idx],
            g_pmap
        ))

    cfg_d = {
        "prior_scales": cfg.prior_scales,
        "gene_mad_trigger": cfg.gene_mad_trigger,
        "permute_3d": permute_3d,
        "perm_seed": perm_seed,
        "use_spatial_re": bool(use_spatial_re),
    }
    chunk_sz = max(1, (len(packets) + n_workers * 6 - 1) // (n_workers * 6))
    chunks = [
        (packets[i : i + chunk_sz], tau0, {**cfg_d, "perm_seed": perm_seed + i})
        for i in range(0, len(packets), chunk_sz)
    ]

    all_genes: List[Dict[str, object]] = []
    all_pockets: List[Dict[str, object]] = []
    mp_ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp_ctx) as pool:
        for g_res, p_res in pool.map(_fit_sbgmr_gene_chunk, chunks):
            all_genes.extend(g_res)
            all_pockets.extend(p_res)

    gdf = pd.DataFrame(all_genes)
    giant = gdf[gdf["n_variants"] >= 1500]
    cal = {
        **cal_info,
        "group": "Standing_Height",
        "n_variants": int(len(df)),
        "n_genes_tested": int(len(gdf)),
        "n_genes_3d_tested": int((gdf["n_spatial_candidates"] >= 1).sum()),
        "med_BF_nonspatial": round(float(gdf["log10_BF_nonspatial"].median()), 4),
        "med_BF_spatial_pocket": round(float(gdf.loc[gdf["n_spatial_candidates"] >= 1, "log10_BF_spatial_pocket"].median()), 4),
        "med_BF_pocket_sev": round(float(gdf.loc[gdf["n_spatial_candidates"] >= 1, "log10_BF_pocket_sev"].median()), 4),
        "med_BF_spatial_cond": round(float(gdf.loc[gdf["n_spatial_candidates"] >= 1, "log10_BF_spatial_cond"].median()), 4),
        "med_BF_unified_3D": round(float(gdf["log10_BF_unified_3D"].median()), 4),
        "n_nonspatial_ge2": int((gdf["log10_BF_nonspatial"] >= 2.0).sum()),
        "n_unified_3D_ge2": int((gdf["log10_BF_unified_3D"] >= 2.0).sum()),
        "n_spatial_pocket_ge2": int((gdf["log10_BF_spatial_pocket"] >= 2.0).sum()),
        "n_pocket_sev_ge2": int((gdf["log10_BF_pocket_sev"] >= 2.0).sum()),
        "n_spatial_cond_ge2": int((gdf["log10_BF_spatial_cond"] >= 2.0).sum()),
        "n_missed_rescued_ge2": int(((gdf["log10_BF_nonspatial"] < 2.0) & ((gdf["log10_BF_unified_3D"] >= 2.0) | (gdf["log10_BF_spatial_pocket"] >= 2.0) | (gdf["log10_BF_spatial_cond"] >= 2.0))).sum()),
        "n_opposing_pockets": int(gdf["has_opposing_pockets"].sum()),
        "n_giant_genes": int(len(giant)),
        "n_giant_unified_ge2": int((giant["log10_BF_unified_3D"] >= 2.0).sum()),
        "n_giant_spatial_ge2": int((giant["log10_BF_spatial_pocket"] >= 2.0).sum()),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(
        f"[sBGMR Height] genes={cal['n_genes_tested']:,} (3D={cal['n_genes_3d_tested']:,}), "
        f"tau0={cal['tau0_null_sd']:.5f}, med(nonsp)={cal['med_BF_nonspatial']}, med(sp)={cal['med_BF_spatial_pocket']}, med(cond)={cal['med_BF_spatial_cond']}, "
        f"nonsp>=2:{cal['n_nonspatial_ge2']}, unif3D>=2:{cal['n_unified_3D_ge2']}, "
        f"sp_pock>=2:{cal['n_spatial_pocket_ge2']} (sev:{cal['n_pocket_sev_ge2']}), cond>=2:{cal['n_spatial_cond_ge2']}, "
        f"rescued:{cal['n_missed_rescued_ge2']}, opposing:{cal['n_opposing_pockets']} "
        f"({cal['elapsed_sec']}s)",
        flush=True,
    )
    return gdf, pd.DataFrame(all_pockets), cal
