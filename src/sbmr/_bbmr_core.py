"""
Exact Pseudocount-Free Bayesian Beta-Binomial Meta-Regression Engine.

Core mathematical properties:
  1. Conditional on observed minor allele count m_i = y_i + c_i >= 1, case counts
     follow y_i | m_i ~ BetaBinomial(m_i, mu_i, phi_g) with mu_i = logit^-1(eta_{0,s(i)} + theta_i).
  2. Exact singleton Bernoulli equivalence: whenever m_i = 1, BetaBinomial(1, mu_i, phi_g)
     reduces identically to Bernoulli(mu_i) for all phi_g > 0, with zero pseudocount bias.
  3. Multi-cohort differential coverage calibration via Empirical-Bayes ridge Newton
     updates (kappa = 25) over discrete (round(10 ln AN_case), round(10 ln AN_ctrl)) strata.
  4. Cohort-wide multi-carrier concentration phi_c estimated via bounded marginal
     Beta-Binomial MLE, paired with bulk score centering, Empirical-Bayes null intercept
     SD tau_0, and per-gene adaptive overdispersion safeguard phi_g whenever multi-carrier
     Pearson chi^2 exceeds 1.5x cohort expectation.
  5. Exact Laplace log-marginal likelihoods via analytical digamma/trigamma Newton-Raphson
     across all non-empty moderator subsets M_1..M_7 x prior scales {0.25, 0.50, 1.00},
     reporting strictly base-10 log Bayes factors (log10_BF_*).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import digamma, expit, gammaln, logsumexp, polygamma

from .qc import DEFAULT_PLOF_CONSEQUENCES

DEFAULT_PRIOR_SCALES: Tuple[float, ...] = (0.25, 0.50, 1.00)

MOD_SPECS: List[Tuple[str, Tuple[int, ...]]] = [
    ("M1_LoF_only", (2,)),
    ("M2_AM_only", (1,)),
    ("M3_Constraint_only", (0,)),
    ("M4_LoF_Constraint", (0, 2)),
    ("M5_AM_LoF", (1, 2)),
    ("M6_AM_Constraint", (0, 1)),
    ("M7_AM_LoF_Constraint", (0, 1, 2)),
]


@dataclass
class BBMRConfig:
    """Configuration for Bayesian Beta-Binomial Meta-Regression."""

    min_variants: int = 25
    prior_scales: Tuple[float, ...] = DEFAULT_PRIOR_SCALES
    nuisance_intercept_sd: float = 0.50
    stratum_ridge_kappa: float = 25.0
    phi_bounds: Tuple[float, float] = (0.5, 9.0)  # bounds on log(phi_c) -> [1.65, 8103]
    tau0_floor: float = 0.025
    tau0_cap: float = 0.50
    gene_overdisp_trigger: float = 1.5
    max_gene_rho: float = 0.25
    min_gene_phi: float = 2.0
    clip_prob_eps: float = 0.01
    center_moderators: bool = True
    n_workers: int = 1
    plof_consequences: Tuple[str, ...] = tuple(sorted(DEFAULT_PLOF_CONSEQUENCES))
    use_hybrid_gaussian_meta: bool = True
    custom_covariates: Tuple[str, ...] = field(default_factory=tuple)


@dataclass
class CalibrationSummary:
    """Cohort-level calibration diagnostics."""

    group: str
    n_variants_total: int
    n_hybrid_gaussian_variants: int
    n_an_strata: int
    lam_meta: float
    phi_cohort: float
    rho_cohort: float
    tau0_null_sd: float
    n_genes_tested: int = 0
    median_log10_bf_joint: float = float("nan")
    p95_log10_bf_joint: float = float("nan")
    p99_log10_bf_joint: float = float("nan")
    n_giant_genes_tested: int = 0
    n_giant_genes_ge_2: int = 0

    def to_dict(self) -> Dict[str, object]:
        return {
            "group": self.group,
            "n_variants_total": int(self.n_variants_total),
            "n_hybrid_gaussian_variants": int(self.n_hybrid_gaussian_variants),
            "n_an_strata": int(self.n_an_strata),
            "lam_meta": round(float(self.lam_meta), 4),
            "phi_cohort": round(float(self.phi_cohort), 3),
            "rho_cohort": round(float(self.rho_cohort), 5),
            "tau0_null_sd": round(float(self.tau0_null_sd), 5),
            "n_genes_tested": int(self.n_genes_tested),
            "median_log10_bf_joint": round(float(self.median_log10_bf_joint), 4)
            if np.isfinite(self.median_log10_bf_joint)
            else None,
            "p95_log10_bf_joint": round(float(self.p95_log10_bf_joint), 4)
            if np.isfinite(self.p95_log10_bf_joint)
            else None,
            "p99_log10_bf_joint": round(float(self.p99_log10_bf_joint), 4)
            if np.isfinite(self.p99_log10_bf_joint)
            else None,
            "n_giant_genes_tested": int(self.n_giant_genes_tested),
            "n_giant_genes_ge_2": int(self.n_giant_genes_ge_2),
        }


def hybrid_bb_kernel(
    y: np.ndarray,
    c: np.ndarray,
    is_m: np.ndarray,
    b_m: np.ndarray,
    w_m: np.ndarray,
    m1_fb: np.ndarray,
    ge2_fb: np.ndarray,
    off: np.ndarray,
    theta_vec: np.ndarray,
    phi: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate variant-level log-likelihood (up to theta-free constant),
    first derivative d ell / d theta, and negative second derivative -d^2 ell / d theta^2.

    For singletons (m_i = 1), evaluates the exact Bernoulli log-likelihood identically.
    For multi-carrier sites (m_i >= 2), evaluates the exact Beta-Binomial log-likelihood
    using exact digamma and trigamma derivatives.
    """
    ll = np.empty_like(theta_vec, dtype=np.float64)
    g_th = np.empty_like(theta_vec, dtype=np.float64)
    w_neg = np.empty_like(theta_vec, dtype=np.float64)

    if np.any(is_m):
        diff = b_m[is_m] - theta_vec[is_m]
        wm = w_m[is_m]
        ll[is_m] = -0.5 * wm * (diff ** 2)
        g_th[is_m] = wm * diff
        w_neg[is_m] = wm

    if np.any(m1_fb):
        e1 = off[m1_fb] + theta_vec[m1_fb]
        y1 = y[m1_fb]
        mu1 = np.clip(expit(e1), 1e-12, 1.0 - 1e-12)
        ll[m1_fb] = y1 * e1 - np.logaddexp(0.0, e1)
        g_th[m1_fb] = y1 - mu1
        w_neg[m1_fb] = mu1 * (1.0 - mu1)

    if np.any(ge2_fb):
        eg = off[ge2_fb] + theta_vec[ge2_fb]
        yg = y[ge2_fb]
        cg = c[ge2_fb]
        mug = np.clip(expit(eg), 1e-12, 1.0 - 1e-12)
        a = phi * mug
        b = phi * (1.0 - mug)
        ll[ge2_fb] = gammaln(yg + a) - gammaln(a) + gammaln(cg + b) - gammaln(b)
        g_mu = phi * (digamma(yg + a) - digamma(a) - digamma(cg + b) + digamma(b))
        h_mumu = (phi ** 2) * (
            polygamma(1, yg + a) - polygamma(1, a) + polygamma(1, cg + b) - polygamma(1, b)
        )
        mup = mug * (1.0 - mug)
        mupp = mup * (1.0 - 2.0 * mug)
        g_th[ge2_fb] = g_mu * mup
        w_neg[ge2_fb] = np.maximum(-(h_mumu * (mup ** 2) + g_mu * mupp), 1e-12)

    return ll, g_th, w_neg


def fit_gene_laplace(
    y: np.ndarray,
    c: np.ndarray,
    is_m: np.ndarray,
    b_m: np.ndarray,
    w_m: np.ndarray,
    m1_fb: np.ndarray,
    ge2_fb: np.ndarray,
    off: np.ndarray,
    X: np.ndarray,
    prior_sd: np.ndarray,
    phi: float,
    th_init: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Damped Newton-Raphson MAP solver and exact Laplace log-marginal likelihood
    for parameter vector theta ~ N(0, diag(prior_sd^2)).
    """
    d = X.shape[1]
    prior_prec = 1.0 / (prior_sd ** 2)
    theta = np.zeros(d, dtype=np.float64) if th_init is None else th_init.copy()
    P0 = np.diag(prior_prec)

    for _ in range(15):
        th_v = X @ theta
        ll, g_th, w_neg = hybrid_bb_kernel(y, c, is_m, b_m, w_m, m1_fb, ge2_fb, off, th_v, phi)
        grad = X.T @ g_th - prior_prec * theta
        J = (X * w_neg[:, None]).T @ X + P0
        step = np.linalg.solve(J, grad)
        if np.max(np.abs(step)) < 1e-5:
            theta += step
            break
        cur_obj = float(np.sum(ll) - 0.5 * np.sum(prior_prec * (theta ** 2)))
        als = 1.0
        while als > 1e-3:
            th_n = theta + als * step
            if np.max(np.abs(th_n)) < 15.0:
                ll_n, _, _ = hybrid_bb_kernel(
                    y, c, is_m, b_m, w_m, m1_fb, ge2_fb, off, X @ th_n, phi
                )
                if float(np.sum(ll_n) - 0.5 * np.sum(prior_prec * (th_n ** 2))) >= cur_obj - 1e-9:
                    theta = th_n
                    break
            als *= 0.5

    ll, _, w_neg = hybrid_bb_kernel(y, c, is_m, b_m, w_m, m1_fb, ge2_fb, off, X @ theta, phi)
    H_lik = (X * w_neg[:, None]).T @ X
    M_mat = np.eye(d) + (H_lik * prior_sd[:, None]) * prior_sd[None, :]
    _, logdet = np.linalg.slogdet(M_mat)
    post_cov = np.linalg.inv(H_lik + P0)
    log_ml = float(np.sum(ll) - 0.5 * np.sum(prior_prec * (theta ** 2)) - 0.5 * logdet)
    return log_ml, theta, np.sqrt(np.maximum(np.diag(post_cov), 0.0))


def calibrate_cohort(
    sub_df: pd.DataFrame,
    config: BBMRConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float, int]:
    """
    Calibrate discrete (AN_case, AN_ctrl) exposure strata, cohort multi-carrier
    concentration phi_c, bulk score centering, and Empirical-Bayes null intercept SD tau_0.
    """
    y_all = sub_df["ac_case"].to_numpy(np.float64)
    c_all = sub_df["ac_ctrl"].to_numpy(np.float64)
    m_all = y_all + c_all
    n1 = np.clip(sub_df["an_case"].to_numpy(np.float64), 1.0, None)
    n0 = np.clip(sub_df["an_ctrl"].to_numpy(np.float64), 1.0, None)
    lr = np.log(n1 / n0)

    has_hybrid = (
        config.use_hybrid_gaussian_meta
        and ("beta" in sub_df.columns)
        and ("var_beta" in sub_df.columns)
    )
    if has_hybrid:
        b_hyb = pd.to_numeric(sub_df["beta"], errors="coerce").to_numpy(np.float64)
        v_hyb = pd.to_numeric(sub_df["var_beta"], errors="coerce").to_numpy(np.float64)
        if "used_firth_fallback" in sub_df.columns:
            used_fb = sub_df["used_firth_fallback"].astype(bool).to_numpy()
        else:
            # Default: use exact Beta-Binomial whenever either cell is sparse (<5)
            used_fb = (y_all < 5.0) | (c_all < 5.0)
        is_meta = (~used_fb) & np.isfinite(b_hyb) & np.isfinite(v_hyb) & (v_hyb > 0)
        v_hyb = np.clip(np.where(np.isfinite(v_hyb), v_hyb, 1.0), 1e-6, None)
    else:
        b_hyb = np.zeros(len(y_all), dtype=np.float64)
        v_hyb = np.ones(len(y_all), dtype=np.float64)
        is_meta = np.zeros(len(y_all), dtype=bool)

    if int(is_meta.sum()) >= 50:
        z_m = b_hyb[is_meta] / np.sqrt(v_hyb[is_meta])
        med_zm = float(np.median(z_m))
        lam_meta = max(1.0, float((np.median(np.abs(z_m - med_zm)) * 1.4826) ** 2))
        w_raw = 1.0 / (lam_meta * v_hyb[is_meta])
        keep_bulk = np.abs(z_m - med_zm) <= 5.0
        mu_meta = (
            float(np.average(b_hyb[is_meta][keep_bulk], weights=w_raw[keep_bulk]))
            if int(keep_bulk.sum()) >= 20
            else float(np.average(b_hyb[is_meta], weights=w_raw))
        )
        b_meta_adj = np.where(is_meta, b_hyb - mu_meta, 0.0)
    else:
        lam_meta = 1.0
        b_meta_adj = np.where(is_meta, b_hyb, 0.0)
    w_meta_all = np.where(is_meta, 1.0 / (lam_meta * v_hyb), 0.0)

    # Global offset d0 via Newton-Raphson
    fb = ~is_meta
    fb_fit = fb if int(fb.sum()) >= 50 else np.ones(len(y_all), dtype=bool)
    d0 = 0.0
    for _ in range(6):
        p = np.clip(expit(lr[fb_fit] + d0), 1e-9, 1.0 - 1e-9)
        denom = max(float((m_all[fb_fit] * p * (1.0 - p)).sum()), 1e-9)
        d0 += float((y_all[fb_fit] - m_all[fb_fit] * p).sum()) / denom

    # Discrete (AN_case, AN_ctrl) coverage-stratum offsets with Empirical-Bayes ridge (kappa = 25)
    s1 = np.round(np.log(n1) * 10.0).astype(np.int64)
    s0 = np.round(np.log(n0) * 10.0).astype(np.int64)
    strat_id = s1 * 10000 + s0
    d_strat = pd.Series(0.0, index=np.unique(strat_id[fb_fit]))
    kappa = float(config.stratum_ridge_kappa)
    for _ in range(4):
        off_cur = lr[fb_fit] + d0 + pd.Series(strat_id[fb_fit]).map(d_strat).to_numpy(np.float64)
        p = np.clip(expit(off_cur), 1e-9, 1.0 - 1e-9)
        st = (
            pd.DataFrame(
                {
                    "strat": strat_id[fb_fit],
                    "res": y_all[fb_fit] - m_all[fb_fit] * p,
                    "v": m_all[fb_fit] * p * (1.0 - p),
                }
            )
            .groupby("strat", observed=True)
            .agg(R=("res", "sum"), V=("v", "sum"))
        )
        step_d = (st["R"] - kappa * d_strat.reindex(st.index).fillna(0.0)) / (st["V"] + kappa)
        d_strat = d_strat + step_d.reindex(d_strat.index).fillna(0.0)

    off_fb = lr + d0 + pd.Series(strat_id).map(d_strat).fillna(0.0).to_numpy(np.float64)

    # Bounded marginal Beta-Binomial MLE for cohort multi-carrier concentration phi_c
    fb_ge2 = fb & (m_all >= 2.0)
    if int(fb_ge2.sum()) >= 50:
        n_ge2 = int(fb_ge2.sum())
        idx_s = np.linspace(0, n_ge2 - 1, min(150000, n_ge2), dtype=int)
        y2s = y_all[fb_ge2][idx_s]
        c2s = c_all[fb_ge2][idx_s]
        m2s = m_all[fb_ge2][idx_s]
        o2s = off_fb[fb_ge2][idx_s]
        mu2s = np.clip(expit(o2s), 1e-12, 1.0 - 1e-12)

        def neg_bb(lp: float) -> float:
            pv = math.exp(lp)
            a = pv * mu2s
            b = pv * (1.0 - mu2s)
            return -float(
                np.sum(
                    gammaln(y2s + a)
                    - gammaln(a)
                    + gammaln(c2s + b)
                    - gammaln(b)
                    - gammaln(m2s + pv)
                    + gammaln(pv)
                )
            )

        res_phi = minimize_scalar(neg_bb, bounds=config.phi_bounds, method="bounded")
        phi_c = float(math.exp(res_phi.x))
    else:
        phi_c = 80.0

    m1_fb_all = fb & (m_all == 1.0)
    ge2_fb_all = fb & (m_all >= 2.0)

    # One-step bulk score centering across central 99% of genes
    if int(fb.sum()) >= 200:
        _, g_fb, i_fb = hybrid_bb_kernel(
            y_all[fb],
            c_all[fb],
            np.zeros(int(fb.sum()), dtype=bool),
            np.zeros(int(fb.sum())),
            np.zeros(int(fb.sum())),
            m_all[fb] == 1.0,
            m_all[fb] >= 2.0,
            off_fb[fb],
            np.zeros(int(fb.sum())),
            phi_c,
        )
        gfb_df = (
            pd.DataFrame({"gene_id": sub_df["gene_id"].to_numpy()[fb], "g": g_fb, "I": i_fb})
            .groupby("gene_id", observed=True)
            .agg(S=("g", "sum"), I=("I", "sum"))
        )
        gfb_df = gfb_df[gfb_df["I"] > 0.25]
        if len(gfb_df) >= 30:
            z_fb = gfb_df["S"].to_numpy() / np.sqrt(gfb_df["I"].to_numpy())
            ql, qh = np.quantile(z_fb, [0.005, 0.995])
            bk = (z_fb >= ql) & (z_fb <= qh)
            if np.any(bk):
                off_fb += float(
                    gfb_df["S"].to_numpy()[bk].sum() / max(gfb_df["I"].to_numpy()[bk].sum(), 1e-9)
                )

    # Empirical-Bayes null intercept SD tau_0 across central 99% of genes
    _, g0, i0 = hybrid_bb_kernel(
        y_all,
        c_all,
        is_meta,
        b_meta_adj,
        w_meta_all,
        m1_fb_all,
        ge2_fb_all,
        off_fb,
        np.zeros_like(y_all),
        phi_c,
    )
    gg = (
        pd.DataFrame({"gene_id": sub_df["gene_id"].to_numpy(), "g": g0, "I": i0})
        .groupby("gene_id", observed=True)
        .agg(n=("I", "size"), S=("g", "sum"), I=("I", "sum"))
    )
    gg = gg[(gg["n"] >= config.min_variants) & (gg["I"] > 0.5)]
    if len(gg) >= 30:
        z0 = gg["S"].to_numpy() / np.sqrt(gg["I"].to_numpy())
        q_lo, q_hi = np.quantile(z0, [0.005, 0.995])
        sub_eb = gg[(z0 >= q_lo) & (z0 <= q_hi)]
        S_eb = sub_eb["S"].to_numpy(np.float64)
        I_eb = sub_eb["I"].to_numpy(np.float64)
        ahat2_eb = (S_eb / I_eb) ** 2
        invI_eb = 1.0 / I_eb

        def nll_tau(lt: float) -> float:
            v_tot = invI_eb + math.exp(2.0 * lt)
            return 0.5 * float(np.sum(np.log(v_tot) + ahat2_eb / v_tot))

        res_tau = minimize_scalar(
            nll_tau,
            bounds=(math.log(config.tau0_floor), math.log(config.tau0_cap)),
            method="bounded",
        )
        tau0 = max(float(math.exp(res_tau.x)), config.tau0_floor)
    else:
        tau0 = max(0.04, config.tau0_floor)

    return is_meta, b_meta_adj, w_meta_all, off_fb, lam_meta, phi_c, tau0, len(d_strat)


def _assign_four_axis_attribution(rec: Dict[str, object]) -> None:
    """Assign primary driver, co-drivers, and germline risk polarity."""
    atomic = {
        "Intercept": float(rec["log10_BF_intercept"]),
        "pLoF (M1)": float(rec["log10_BF_beta_M1_LoF_only"]),
        "AlphaMissense (M2)": float(rec["log10_BF_beta_M2_AM_only"]),
        "Constraint (M3)": float(rec["log10_BF_beta_M3_Constraint_only"]),
    }
    primary = max(atomic, key=atomic.get)
    rec["primary_driver"] = primary

    co = [k for k, v in atomic.items() if k != primary and v >= 1.0]
    rec["co_drivers"] = "; ".join(co) if co else "None"

    param_map = {
        "Intercept": float(rec["alpha_map"]),
        "pLoF (M1)": float(rec["beta_m1_lof_map"]),
        "AlphaMissense (M2)": float(rec["beta_m2_am_map"]),
        "Constraint (M3)": float(rec["beta_m3_con_map"]),
    }
    drv_eff = param_map[primary]
    rec["driver_effect_log_or"] = round(drv_eff, 5)
    rec["risk_direction"] = "Risk (+)" if drv_eff >= 0.0 else "Protective (-)"


def _fit_gene_chunk(args) -> List[Dict[str, object]]:
    gene_packets, phi_c, tau0, config_dict = args
    prior_scales = tuple(config_dict["prior_scales"])
    nuis_sd = float(config_dict["nuisance_intercept_sd"])
    center_mods = bool(config_dict["center_moderators"])
    overdisp_trig = float(config_dict["gene_overdisp_trigger"])
    max_rho = float(config_dict["max_gene_rho"])
    min_phi = float(config_dict["min_gene_phi"])

    tau_nuis = math.hypot(tau0, nuis_sd)
    ln10 = math.log(10.0)
    ln3 = math.log(3.0)
    ln_s = math.log(len(prior_scales))
    ln7 = math.log(len(MOD_SPECS))
    # Pick middle scale index for nuisance-intercept null and MAP reporting
    mid_idx = min(1, len(prior_scales) - 1)
    mid_scale = prior_scales[mid_idx]
    out: List[Dict[str, object]] = []

    for gid, gname, grp, y, c, is_m, b_m, w_m, off, X_raw, n_plof, n_meta in gene_packets:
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

        # Per-gene adaptive multi-carrier overdispersion safeguard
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
        th_int_mid, se_int_mid = th00, se00
        th_prev = th00
        for idx_s, s in enumerate(prior_scales):
            lm_s, th_prev, se_prev = fit_gene_laplace(
                y,
                c,
                is_m,
                b_m,
                w_m_eff,
                m1_fb,
                ge2_fb,
                off,
                ones,
                np.array([math.hypot(tau0, s)]),
                phi_g,
                th_prev,
            )
            lm10_list.append(lm_s)
            if idx_s == mid_idx:
                th_int_mid, se_int_mid = th_prev, se_prev
        lm10 = float(logsumexp(lm10_list) - ln_s)
        l10_bf_int = (lm10 - lm00) / ln10

        Xc = X_raw - (w0 @ X_raw) / W0 if center_mods else X_raw

        lmb0 = lm10_list[mid_idx]
        mod_bf: Dict[str, float] = {}
        mod_lms: List[float] = []
        m7_map = np.zeros(4, dtype=np.float64)
        single_axis_map = {"M1_LoF_only": 0.0, "M2_AM_only": 0.0, "M3_Constraint_only": 0.0}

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
                    y,
                    c,
                    is_m,
                    b_m,
                    w_m_eff,
                    m1_fb,
                    ge2_fb,
                    off,
                    Xf,
                    np.array([tau_nuis] + [s] * len(act)),
                    phi_g,
                    th_b,
                )
                lms_m.append(lm_b)
                if s == mid_scale:
                    if m_name in single_axis_map and len(act) == 1:
                        single_axis_map[m_name] = float(th_b[1])
                    if m_name == "M7_AM_LoF_Constraint":
                        m7_map[0] = th_b[0]
                        for k_pos, orig_j in enumerate(act):
                            m7_map[1 + orig_j] = th_b[1 + k_pos]
            lm_m = float(logsumexp(lms_m) - ln_s)
            mod_lms.append(lm_m)
            mod_bf[m_name] = (lm_m - lmb0) / ln10

        lm_bma = float(logsumexp(mod_lms) - ln7)
        l10_bf_bma = (lm_bma - lmb0) / ln10
        lm_slope_only = lm00 + (lm_bma - lmb0)
        lm_joint = float(logsumexp([lm10, lm_slope_only, lm_bma]) - ln3)
        l10_bf_joint = (lm_joint - lm00) / ln10

        rec: Dict[str, object] = {
            "gene_id": gid,
            "gene_name": gname,
            "group": grp,
            "n_variants": int(n),
            "n_pLoF": int(n_plof),
            "sum_ac_case": int(np.sum(y)),
            "sum_ac_ctrl": int(np.sum(c)),
            "n_singletons": int(np.sum(m == 1.0)),
            "n_hybrid_gaussian": int(n_meta),
            "phi_gene": round(float(phi_g), 3),
            "overdisp_triggered": bool(phi_g < phi_c - 1e-6),
            "alpha_map": round(float(th_int_mid[0]), 5),
            "alpha_se": round(float(se_int_mid[0]), 5),
            "beta_m1_lof_map": round(float(single_axis_map["M1_LoF_only"]), 5),
            "beta_m2_am_map": round(float(single_axis_map["M2_AM_only"]), 5),
            "beta_m3_con_map": round(float(single_axis_map["M3_Constraint_only"]), 5),
            "beta_con_m7_map": round(float(m7_map[1]), 5),
            "beta_am_m7_map": round(float(m7_map[2]), 5),
            "beta_plof_m7_map": round(float(m7_map[3]), 5),
            "log10_BF_joint": round(float(l10_bf_joint), 5),
            "log10_BF_intercept": round(float(l10_bf_int), 5),
            "log10_BF_beta_BMA": round(float(l10_bf_bma), 5),
            "log10_BF_beta_M7": round(float(mod_bf["M7_AM_LoF_Constraint"]), 5),
        }
        for m_name, _ in MOD_SPECS:
            rec[f"log10_BF_beta_{m_name}"] = round(float(mod_bf[m_name]), 5)
        _assign_four_axis_attribution(rec)
        out.append(rec)
    return out


def fit_betabinom_metaregression(
    df_in: pd.DataFrame,
    config: Optional[BBMRConfig] = None,
) -> Tuple[pd.DataFrame, List[CalibrationSummary]]:
    """
    Run cohort-calibrated exact pseudocount-free Bayesian Beta-Binomial Meta-Regression
    across all genes with at least `config.min_variants` variants.
    """
    cfg = config or BBMRConfig()
    plof_set = set(cfg.plof_consequences)

    df = df_in[(df_in["ac_case"] + df_in["ac_ctrl"]) >= 1].copy().reset_index(drop=True)
    if df.empty:
        return pd.DataFrame(), []

    if "group" not in df.columns:
        df["group"] = "ALL"
    if "gene_name" not in df.columns and "gene_id" in df.columns:
        df["gene_name"] = df["gene_id"].astype(str)
    if "gene_id" not in df.columns and "gene_name" in df.columns:
        df["gene_id"] = df["gene_name"].astype(str)
    if "consequence" not in df.columns:
        df["consequence"] = "missense_variant"

    eps = cfg.clip_prob_eps

    # Construct functional covariates:
    #   x_con = -ln(1 - clip(prob_0))
    #   x_am  = -ln(1 - clip(am_pathogenicity))
    #   x_lof = 1{consequence in pLoF}
    if "prob_0" in df.columns and df["prob_0"].notna().any():
        p_con_raw = pd.to_numeric(df["prob_0"], errors="coerce")
        p_con = np.clip(p_con_raw.fillna(p_con_raw.mean()).to_numpy(np.float64), eps, 1.0 - eps)
        df["x_con"] = -np.log1p(-p_con)
    else:
        df["x_con"] = 0.0

    if "am_pathogenicity" in df.columns and df["am_pathogenicity"].notna().any():
        p_am_raw = pd.to_numeric(df["am_pathogenicity"], errors="coerce")
        p_am = np.clip(p_am_raw.fillna(p_am_raw.mean()).to_numpy(np.float64), eps, 1.0 - eps)
        df["x_am"] = -np.log1p(-p_am)
    else:
        df["x_am"] = 0.0

    df["x_lof"] = df["consequence"].isin(plof_set).to_numpy(np.float64)

    config_dict = {
        "prior_scales": cfg.prior_scales,
        "nuisance_intercept_sd": cfg.nuisance_intercept_sd,
        "center_moderators": cfg.center_moderators,
        "gene_overdisp_trigger": cfg.gene_overdisp_trigger,
        "max_gene_rho": cfg.max_gene_rho,
        "min_gene_phi": cfg.min_gene_phi,
    }

    all_rows: List[Dict[str, object]] = []
    cal_summaries: List[CalibrationSummary] = []

    for grp, g_idx in df.groupby("group", observed=True, sort=False).groups.items():
        sub = df.iloc[np.asarray(g_idx, dtype=np.int64)].reset_index(drop=True)
        is_m, b_m, w_m, off_fb, lam_meta, phi_c, tau0, n_strata = calibrate_cohort(sub, cfg)

        y_arr = sub["ac_case"].to_numpy(np.float64)
        c_arr = sub["ac_ctrl"].to_numpy(np.float64)
        X_arr = sub[["x_con", "x_am", "x_lof"]].to_numpy(np.float64)
        lof_int = (sub["x_lof"].to_numpy() > 0.5).astype(np.int32)

        packets = []
        for (gid, gname), ii_raw in sub.groupby(
            ["gene_id", "gene_name"], observed=True, sort=False
        ).groups.items():
            ii = np.asarray(ii_raw, dtype=np.int64)
            if len(ii) < cfg.min_variants:
                continue
            packets.append(
                (
                    str(gid),
                    str(gname),
                    str(grp),
                    y_arr[ii],
                    c_arr[ii],
                    is_m[ii],
                    b_m[ii],
                    w_m[ii],
                    off_fb[ii],
                    X_arr[ii],
                    int(lof_int[ii].sum()),
                    int(is_m[ii].sum()),
                )
            )

        grp_rows: List[Dict[str, object]] = []
        if packets:
            n_workers = max(1, int(cfg.n_workers))
            if n_workers == 1 or len(packets) < 40:
                grp_rows = _fit_gene_chunk((packets, phi_c, tau0, config_dict))
            else:
                chunk_size = max(1, (len(packets) + n_workers * 4 - 1) // (n_workers * 4))
                chunks = [
                    (packets[i : i + chunk_size], phi_c, tau0, config_dict)
                    for i in range(0, len(packets), chunk_size)
                ]
                with ProcessPoolExecutor(max_workers=n_workers) as pool:
                    for part in pool.map(_fit_gene_chunk, chunks):
                        grp_rows.extend(part)

        all_rows.extend(grp_rows)

        if grp_rows:
            gdf = pd.DataFrame(grp_rows)
            bf_vals = gdf["log10_BF_joint"].to_numpy(np.float64)
            giant = gdf[gdf["n_variants"] >= 1500]
            cal_summaries.append(
                CalibrationSummary(
                    group=str(grp),
                    n_variants_total=len(sub),
                    n_hybrid_gaussian_variants=int(is_m.sum()),
                    n_an_strata=int(n_strata),
                    lam_meta=lam_meta,
                    phi_cohort=phi_c,
                    rho_cohort=1.0 / (phi_c + 1.0),
                    tau0_null_sd=tau0,
                    n_genes_tested=len(gdf),
                    median_log10_bf_joint=float(np.median(bf_vals)),
                    p95_log10_bf_joint=float(np.quantile(bf_vals, 0.95)),
                    p99_log10_bf_joint=float(np.quantile(bf_vals, 0.99)),
                    n_giant_genes_tested=len(giant),
                    n_giant_genes_ge_2=int((giant["log10_BF_joint"] >= 2.0).sum()),
                )
            )
        else:
            cal_summaries.append(
                CalibrationSummary(
                    group=str(grp),
                    n_variants_total=len(sub),
                    n_hybrid_gaussian_variants=int(is_m.sum()),
                    n_an_strata=int(n_strata),
                    lam_meta=lam_meta,
                    phi_cohort=phi_c,
                    rho_cohort=1.0 / (phi_c + 1.0),
                    tau0_null_sd=tau0,
                )
            )

    if not all_rows:
        return pd.DataFrame(), cal_summaries

    res_df = (
        pd.DataFrame(all_rows)
        .sort_values("log10_BF_joint", ascending=False)
        .reset_index(drop=True)
    )
    return res_df, cal_summaries


def audit_gene_variants(
    df: pd.DataFrame,
    gene_name: str,
    plof_consequences: Sequence[str] = tuple(sorted(DEFAULT_PLOF_CONSEQUENCES)),
) -> pd.DataFrame:
    """
    Produce a variant-stratum forensic table for a single gene across
    AlphaMissense severity bins and pLoF consequence subclasses.
    """
    plof_set = set(plof_consequences)
    gd = df[df["gene_name"].astype(str) == str(gene_name)].copy()
    if gd.empty:
        return pd.DataFrame()

    gd["is_plof"] = gd["consequence"].isin(plof_set)
    am = (
        pd.to_numeric(gd["am_pathogenicity"], errors="coerce")
        if "am_pathogenicity" in gd.columns
        else pd.Series(np.nan, index=gd.index)
    )

    strata = []
    specs = [
        ("AM < 0.34 (Benign Missense)", (~gd["is_plof"]) & (am < 0.34)),
        ("AM 0.34-0.56 (Ambiguous)", (~gd["is_plof"]) & (am >= 0.34) & (am < 0.56)),
        ("AM 0.56-0.85 (Pathogenic)", (~gd["is_plof"]) & (am >= 0.56) & (am < 0.85)),
        ("AM >= 0.85 (High-Pathogenicity)", (~gd["is_plof"]) & (am >= 0.85)),
        ("pLoF (Exonic stop/fs)", gd["consequence"].isin({"stop_gained", "frameshift_variant"})),
        (
            "pLoF (Canonical splice)",
            gd["consequence"].isin({"splice_acceptor_variant", "splice_donor_variant"}),
        ),
        ("pLoF (All Combined)", gd["is_plof"]),
    ]

    for label, mask in specs:
        sub = gd.loc[mask]
        if sub.empty:
            continue
        ac1 = float(sub["ac_case"].sum())
        ac0 = float(sub["ac_ctrl"].sum())
        an1 = float(sub["an_case"].mean())
        an0 = float(sub["an_ctrl"].mean())
        exp_ratio = an1 / max(an0, 1.0)
        # Haldane-Anscombe descriptive OR for summary display ONLY (never used in likelihood!)
        or_est = ((ac1 + 0.5) / max(an1, 1.0)) / ((ac0 + 0.5) / max(an0, 1.0))
        strata.append(
            {
                "gene_name": gene_name,
                "stratum": label,
                "n_variants": int(len(sub)),
                "ac_case": int(ac1),
                "ac_ctrl": int(ac0),
                "n_singletons": int(((sub["ac_case"] + sub["ac_ctrl"]) == 1).sum()),
                "case_rate_per_10k": round(1e4 * ac1 / max(an1, 1.0), 3),
                "ctrl_rate_per_10k": round(1e4 * ac0 / max(an0, 1.0), 3),
                "case_ctrl_ac_ratio": round(ac1 / max(ac0, 1.0), 3),
                "expected_an_ratio": round(exp_ratio, 3),
                "descriptive_or": round(or_est, 3),
            }
        )

    return pd.DataFrame(strata)
