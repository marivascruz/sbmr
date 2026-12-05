"""
Exact Closed-Form Conjugate Bayesian Gaussian Meta-Regression Engine.

Mathematical properties:
  1. For quantitative single-variant summary statistics (beta_hat_i, SE_i),
     under Gaussian prior theta ~ N(0, D_sigma^2), the exact log-marginal likelihood
     (up to gene-specific constant C_g canceling identically in every Bayes factor) is:
         log p(b_g | M, sigma) - C_g = 0.5 * r^T J^{-1} r - 0.5 * logdet(I_d + D_sigma H_lik D_sigma)
     where H_lik = X^T W_g X, r = X^T W_g b_g, J = H_lik + D_sigma^{-2}.
     Zero Laplace approximation error; zero iterative optimization.
  2. Cohort-wide variance inflation lam_meta = max(1, [1.4826 * MAD(Z)]^2),
     bulk centering mu_meta, and 2.5%-trimmed Empirical-Bayes null intercept SD tau0.
  3. Per-gene robust dispersion safeguard: whenever m_g >= 10 and within-gene
     MAD(Z_g) > 1.25, variant precisions are conservatively deflated by 1 / MAD(Z_g)^2.
  4. Precision-weighted within-gene covariate centering yields exact block-diagonal
     orthogonality between baseline intercept alpha_g and functional slopes beta_g.
  5. Exact Bayesian Model Averaging over all 7 non-empty slope subsets (M1..M7) x
     prior scale grid {0.25, 0.50, 1.00}, reporting strictly base-10 log Bayes factors
     (log10_BF_joint and orthogonal 4-axis atomic scores).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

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
class BGMRConfig:
    """Configuration for Exact Closed-Form Bayesian Gaussian Meta-Regression."""

    min_variants: int = 25
    prior_scales: Tuple[float, ...] = DEFAULT_PRIOR_SCALES
    tau0_floor: float = 0.010
    tau0_cap: float = 0.50
    tau0_trim_q: float = 0.025
    gene_mad_trigger: float = 1.25
    clip_prob_eps: float = 0.01
    center_moderators: bool = True
    n_workers: int = 1
    plof_consequences: Tuple[str, ...] = tuple(sorted(DEFAULT_PLOF_CONSEQUENCES))


@dataclass
class CalibrationSummary:
    """Cohort-level calibration diagnostics."""

    group: str
    n_variants_total: int
    med_z_raw: float
    mad_z_raw: float
    lam_meta: float
    mu_meta: float
    gene_level_lambda_gc: float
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
            "med_z_raw": round(float(self.med_z_raw), 5),
            "mad_z_raw": round(float(self.mad_z_raw), 5),
            "lam_meta": round(float(self.lam_meta), 5),
            "mu_meta": round(float(self.mu_meta), 6),
            "gene_level_lambda_gc": round(float(self.gene_level_lambda_gc), 4),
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


def fit_gaussian_exact(
    b: np.ndarray,
    w: np.ndarray,
    X: np.ndarray,
    prior_sd: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Exact closed-form conjugate Bayesian Gaussian linear meta-regression marginal likelihood
    (up to gene-specific likelihood constant C_g canceling identically in all Bayes factors).
    """
    d = X.shape[1]
    Xw = X * w[:, None]
    H_lik = Xw.T @ X
    r = Xw.T @ b
    prior_prec = 1.0 / (prior_sd ** 2)
    J = H_lik + np.diag(prior_prec)
    theta = np.linalg.solve(J, r)
    M_mat = np.eye(d) + (H_lik * prior_sd[:, None]) * prior_sd[None, :]
    _, logdet = np.linalg.slogdet(M_mat)
    lml = 0.5 * float(r @ theta) - 0.5 * float(logdet)
    post_se = np.sqrt(np.maximum(np.diag(np.linalg.inv(J)), 0.0))
    return lml, theta, post_se


def calibrate_gaussian_cohort(
    sub_df: pd.DataFrame,
    config: BGMRConfig,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Estimate cohort-wide variance inflation lam_meta, bulk centering mu_meta,
    and Empirical-Bayes background null intercept heterogeneity tau0.
    """
    b_raw = sub_df["effect"].to_numpy(np.float64)
    v_raw = np.clip(sub_df["se"].to_numpy(np.float64) ** 2, 1e-10, None)
    z_raw = b_raw / np.sqrt(v_raw)

    med_z = float(np.median(z_raw))
    mad_z = float(np.median(np.abs(z_raw - med_z)) * 1.4826)
    lam_meta = max(1.0, mad_z ** 2)
    w_all = 1.0 / (lam_meta * v_raw)

    keep_bulk = np.abs(z_raw - med_z) <= 5.0
    mu_meta = (
        float(np.average(b_raw[keep_bulk], weights=w_all[keep_bulk]))
        if int(keep_bulk.sum()) >= 20
        else float(np.average(b_raw, weights=w_all))
    )
    b_adj = b_raw - mu_meta

    g_df = (
        pd.DataFrame({"gene_id": sub_df["gene_id"].to_numpy(), "S": w_all * b_adj, "I": w_all})
        .groupby("gene_id", observed=True)
        .agg(n=("I", "size"), S=("S", "sum"), I=("I", "sum"))
    )
    g_df = g_df[(g_df["n"] >= config.min_variants) & (g_df["I"] > 0.5)]

    if len(g_df) >= 30:
        z0 = g_df["S"].to_numpy(np.float64) / np.sqrt(g_df["I"].to_numpy(np.float64))
        lam_gene_gc = float(np.median(z0 ** 2) / 0.4549364)
        ql, qh = np.quantile(z0, [config.tau0_trim_q, 1.0 - config.tau0_trim_q])
        sub = g_df[(z0 >= ql) & (z0 <= qh)]
        S_eb = sub["S"].to_numpy(np.float64)
        I_eb = sub["I"].to_numpy(np.float64)
        ahat2 = (S_eb / I_eb) ** 2
        invI = 1.0 / I_eb

        def nll_tau(lt: float) -> float:
            vt = invI + math.exp(2.0 * lt)
            return 0.5 * float(np.sum(np.log(vt) + ahat2 / vt))

        res_tau = minimize_scalar(
            nll_tau,
            bounds=(math.log(0.002), math.log(config.tau0_cap)),
            method="bounded",
        )
        tau0 = max(float(math.exp(res_tau.x)), config.tau0_floor)
    else:
        lam_gene_gc = 1.0
        tau0 = max(0.015, config.tau0_floor)

    cal_info = {
        "med_z_raw": med_z,
        "mad_z_raw": mad_z,
        "lam_meta": lam_meta,
        "mu_meta": mu_meta,
        "gene_level_lambda_gc": lam_gene_gc,
        "tau0_null_sd": tau0,
    }
    return b_adj, w_all, cal_info


def _assign_four_axis_attribution(rec: Dict[str, object]) -> None:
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
    eff = param_map[primary]
    rec["driver_effect_sd"] = round(eff, 5)
    rec["trait_direction"] = "Increasing (+)" if eff >= 0.0 else "Decreasing (-)"


def _fit_gene_chunk(args) -> List[Dict[str, object]]:
    packets, tau0, prior_scales, mad_trigger, center_mods = args
    mid_idx = len(prior_scales) // 2
    mid_scale = prior_scales[mid_idx]
    tau_nuis = math.hypot(tau0, mid_scale)
    ln10 = math.log(10.0)
    lnS = math.log(float(len(prior_scales)))
    ln7 = math.log(float(len(MOD_SPECS)))
    ln3 = math.log(3.0)
    out: List[Dict[str, object]] = []

    for gid, gname, grp, b, w, X_raw, n_plof, n_mis, sum_mac in packets:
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
        lm00, th00, se00 = fit_gaussian_exact(b, w_eff, ones, np.array([tau0]))

        lm10_list = []
        th_int_mid, se_int_mid = th00, se00
        for idx_s, s in enumerate(prior_scales):
            lm_s, th_s, se_s = fit_gaussian_exact(
                b, w_eff, ones, np.array([math.hypot(tau0, s)])
            )
            lm10_list.append(lm_s)
            if idx_s == mid_idx:
                th_int_mid, se_int_mid = th_s, se_s
        lm10 = float(logsumexp(lm10_list) - lnS)
        l10_bf_int = (lm10 - lm00) / ln10

        Xc = X_raw - (w_eff @ X_raw) / W0 if center_mods else X_raw

        lmb0 = lm10_list[mid_idx]
        mod_bf: Dict[str, float] = {}
        mod_lms: List[float] = []
        m7_map = np.zeros(4, dtype=np.float64)
        single_map = {"M1_LoF_only": 0.0, "M2_AM_only": 0.0, "M3_Constraint_only": 0.0}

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
                if idx_s == mid_idx:
                    if m_name in single_map and len(act) == 1:
                        single_map[m_name] = float(th_b[1])
                    if m_name == "M7_AM_LoF_Constraint":
                        m7_map[0] = th_b[0]
                        for k_pos, orig_j in enumerate(act):
                            m7_map[1 + orig_j] = th_b[1 + k_pos]
            lm_m = float(logsumexp(lms_m) - lnS)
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
            "n_missense": int(n_mis),
            "sum_mac": int(sum_mac),
            "mad_gene": round(float(mad_g), 4),
            "overdisp_triggered": bool(mad_g > mad_trigger),
            "precision_W0": round(float(W0), 3),
            "alpha_map": round(float(th_int_mid[0]), 5),
            "alpha_se": round(float(se_int_mid[0]), 5),
            "beta_m1_lof_map": round(float(single_map["M1_LoF_only"]), 5),
            "beta_m2_am_map": round(float(single_map["M2_AM_only"]), 5),
            "beta_m3_con_map": round(float(single_map["M3_Constraint_only"]), 5),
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


def fit_gaussian_metaregression(
    df_in: pd.DataFrame,
    config: Optional[BGMRConfig] = None,
) -> Tuple[pd.DataFrame, List[CalibrationSummary]]:
    """Run cohort-calibrated exact closed-form Bayesian Gaussian meta-regression."""
    cfg = config or BGMRConfig()
    plof_set = set(cfg.plof_consequences)

    df = df_in.copy().reset_index(drop=True)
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
    is_mis_all = (df["consequence"] == "missense_variant").to_numpy(np.int32)
    mac_all = (
        pd.to_numeric(df["mac"], errors="coerce").fillna(0).to_numpy(np.int64)
        if "mac" in df.columns
        else np.zeros(len(df), dtype=np.int64)
    )

    all_rows: List[Dict[str, object]] = []
    cal_summaries: List[CalibrationSummary] = []

    for grp, g_idx in df.groupby("group", observed=True, sort=False).groups.items():
        ii_grp = np.asarray(g_idx, dtype=np.int64)
        sub = df.iloc[ii_grp].reset_index(drop=True)
        b_adj, w_all, cal_info = calibrate_gaussian_cohort(sub, cfg)

        X_arr = sub[["x_con", "x_am", "x_lof"]].to_numpy(np.float64)
        lof_int = (sub["x_lof"].to_numpy() > 0.5).astype(np.int32)
        mis_sub = is_mis_all[ii_grp]
        mac_sub = mac_all[ii_grp]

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
                    b_adj[ii],
                    w_all[ii],
                    X_arr[ii],
                    int(lof_int[ii].sum()),
                    int(mis_sub[ii].sum()),
                    int(mac_sub[ii].sum()),
                )
            )

        grp_rows: List[Dict[str, object]] = []
        if packets:
            n_workers = max(1, int(cfg.n_workers))
            if n_workers == 1 or len(packets) < 80:
                grp_rows = _fit_gene_chunk(
                    (packets, cal_info["tau0_null_sd"], cfg.prior_scales, cfg.gene_mad_trigger, cfg.center_moderators)
                )
            else:
                chunk_size = max(1, (len(packets) + n_workers * 4 - 1) // (n_workers * 4))
                chunks = [
                    (
                        packets[i : i + chunk_size],
                        cal_info["tau0_null_sd"],
                        cfg.prior_scales,
                        cfg.gene_mad_trigger,
                        cfg.center_moderators,
                    )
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
                    med_z_raw=cal_info["med_z_raw"],
                    mad_z_raw=cal_info["mad_z_raw"],
                    lam_meta=cal_info["lam_meta"],
                    mu_meta=cal_info["mu_meta"],
                    gene_level_lambda_gc=cal_info["gene_level_lambda_gc"],
                    tau0_null_sd=cal_info["tau0_null_sd"],
                    n_genes_tested=len(gdf),
                    median_log10_bf_joint=float(np.median(bf_vals)),
                    p95_log10_bf_joint=float(np.quantile(bf_vals, 0.95)),
                    p99_log10_bf_joint=float(np.quantile(bf_vals, 0.99)),
                    n_giant_genes_tested=len(giant),
                    n_giant_genes_ge_2=int((giant["log10_BF_joint"] >= 2.0).sum()),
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
    lam_meta: float = 1.0,
    mu_meta: float = 0.0,
    plof_consequences: Sequence[str] = tuple(sorted(DEFAULT_PLOF_CONSEQUENCES)),
) -> pd.DataFrame:
    """Precision-weighted dose-response table across AlphaMissense bins and pLoF strata."""
    plof_set = set(plof_consequences)
    gd = df[df["gene_name"].astype(str) == str(gene_name)].copy()
    if gd.empty:
        return pd.DataFrame()

    gd["is_plof"] = gd["consequence"].isin(plof_set)
    gd["w"] = 1.0 / (lam_meta * np.clip(pd.to_numeric(gd["se"], errors="coerce").to_numpy(np.float64) ** 2, 1e-10, None))
    gd["b_adj"] = pd.to_numeric(gd["effect"], errors="coerce").to_numpy(np.float64) - mu_meta
    am = (
        pd.to_numeric(gd["am_pathogenicity"], errors="coerce")
        if "am_pathogenicity" in gd.columns
        else pd.Series(np.nan, index=gd.index)
    )
    mac = (
        pd.to_numeric(gd["mac"], errors="coerce")
        if "mac" in gd.columns
        else pd.Series(np.nan, index=gd.index)
    )

    specs = [
        ("AM < 0.34 (Benign Missense)", (~gd["is_plof"]) & (am < 0.34)),
        ("AM 0.34-0.56 (Ambiguous)", (~gd["is_plof"]) & (am >= 0.34) & (am < 0.56)),
        ("AM 0.56-0.85 (Pathogenic)", (~gd["is_plof"]) & (am >= 0.56) & (am < 0.85)),
        ("AM >= 0.85 (High-Pathogenicity)", (~gd["is_plof"]) & (am >= 0.85)),
        ("pLoF (Singleton MAC = 1)", gd["is_plof"] & (mac == 1)),
        ("pLoF (Exonic stop/fs)", gd["consequence"].isin({"stop_gained", "frameshift_variant"})),
        ("pLoF (Canonical splice)", gd["consequence"].isin({"splice_acceptor_variant", "splice_donor_variant"})),
        ("pLoF (All Pooled)", gd["is_plof"]),
    ]

    rows = []
    for label, mask in specs:
        sub = gd.loc[mask]
        if sub.empty or sub["w"].sum() <= 0:
            continue
        w_sum = float(sub["w"].sum())
        mean_eff = float(np.average(sub["b_adj"], weights=sub["w"]))
        se_eff = float(1.0 / math.sqrt(w_sum))
        rows.append(
            {
                "gene_name": gene_name,
                "stratum": label,
                "n_variants": int(len(sub)),
                "sum_mac": int(sub["mac"].fillna(0).sum()) if "mac" in sub.columns else 0,
                "mean_effect_sd": round(mean_eff, 4),
                "se_sd": round(se_eff, 4),
                "z_score": round(mean_eff / max(se_eff, 1e-12), 2),
            }
        )
    return pd.DataFrame(rows)


def rank_effect_sizes(
    df: pd.DataFrame,
    results_df: pd.DataFrame,
    bf_threshold: float = 2.0,
    lam_meta: float = 1.0,
    mu_meta: float = 0.0,
    benchmark_gene: Optional[str] = None,
    unit_scale: float = 1.0,
    plof_consequences: Sequence[str] = tuple(sorted(DEFAULT_PLOF_CONSEQUENCES)),
) -> Dict[str, pd.DataFrame]:
    """
    Rank discovered genes across singleton pLoF, pooled pLoF, and high-AlphaMissense
    (AM >= 0.85) regimes, plus top individual rare coding variants (MAC >= 5, P < 5e-8),
    optionally normalized against a benchmark gene (e.g., ACAN for height or PCSK9 for LDL).
    """
    plof_set = set(plof_consequences)
    hits = results_df[results_df["log10_BF_joint"] >= bf_threshold].copy()
    target_genes = set(hits["gene_name"].astype(str))
    if benchmark_gene:
        target_genes.add(str(benchmark_gene))

    work = df.copy()
    work["is_plof"] = work["consequence"].isin(plof_set)
    work["w"] = 1.0 / (lam_meta * np.clip(pd.to_numeric(work["se"], errors="coerce").to_numpy(np.float64) ** 2, 1e-10, None))
    work["b_adj"] = pd.to_numeric(work["effect"], errors="coerce").to_numpy(np.float64) - mu_meta
    am_vals = (
        pd.to_numeric(work["am_pathogenicity"], errors="coerce")
        if "am_pathogenicity" in work.columns
        else pd.Series(np.nan, index=work.index)
    )
    work["am_num"] = am_vals
    mac_vals = (
        pd.to_numeric(work["mac"], errors="coerce")
        if "mac" in work.columns
        else pd.Series(np.nan, index=work.index)
    )
    work["mac_num"] = mac_vals

    dv = work[work["gene_name"].astype(str).isin(target_genes)]
    bf_lookup = results_df.set_index("gene_name")["log10_BF_joint"].to_dict()

    gene_rows = []
    for gname, gd in dv.groupby("gene_name", observed=True):
        pl = gd[gd["is_plof"]]
        pls = pl[pl["mac_num"] == 1]
        amh = gd[(~gd["is_plof"]) & (gd["am_num"] >= 0.85)]

        def ivw(sub: pd.DataFrame) -> Tuple[float, float]:
            if sub.empty or sub["w"].sum() <= 0:
                return float("nan"), float("nan")
            return float(np.average(sub["b_adj"], weights=sub["w"])), float(1.0 / math.sqrt(sub["w"].sum()))

        pl_b, pl_se = ivw(pl)
        pls_b, pls_se = ivw(pls)
        am_b, am_se = ivw(amh)
        gene_rows.append(
            {
                "gene_name": str(gname),
                "log10_BF_joint": round(float(bf_lookup.get(gname, np.nan)), 4),
                "n_plof": int(len(pl)),
                "plof_pooled_sd": round(pl_b, 4) if np.isfinite(pl_b) else np.nan,
                "plof_pooled_se": round(pl_se, 4) if np.isfinite(pl_se) else np.nan,
                "plof_pooled_units": round(pl_b * unit_scale, 3) if np.isfinite(pl_b) else np.nan,
                "n_plof_sing": int(len(pls)),
                "plof_sing_sd": round(pls_b, 4) if np.isfinite(pls_b) else np.nan,
                "plof_sing_se": round(pls_se, 4) if np.isfinite(pls_se) else np.nan,
                "plof_sing_units": round(pls_b * unit_scale, 3) if np.isfinite(pls_b) else np.nan,
                "n_am85": int(len(amh)),
                "am85_sd": round(am_b, 4) if np.isfinite(am_b) else np.nan,
                "am85_se": round(am_se, 4) if np.isfinite(am_se) else np.nan,
                "am85_units": round(am_b * unit_scale, 3) if np.isfinite(am_b) else np.nan,
            }
        )

    gene_rank = pd.DataFrame(gene_rows)
    if benchmark_gene and not gene_rank.empty and benchmark_gene in set(gene_rank["gene_name"]):
        ref = gene_rank[gene_rank["gene_name"] == benchmark_gene].iloc[0]
        ref_sing = abs(ref["plof_sing_sd"]) if pd.notna(ref["plof_sing_sd"]) and ref["plof_sing_sd"] != 0 else np.nan
        ref_pool = abs(ref["plof_pooled_sd"]) if pd.notna(ref["plof_pooled_sd"]) and ref["plof_pooled_sd"] != 0 else np.nan
        ref_am = abs(ref["am85_sd"]) if pd.notna(ref["am85_sd"]) and ref["am85_sd"] != 0 else np.nan
        gene_rank["ratio_sing_vs_bench"] = np.round(gene_rank["plof_sing_sd"].abs() / ref_sing, 3)
        gene_rank["ratio_pool_vs_bench"] = np.round(gene_rank["plof_pooled_sd"].abs() / ref_pool, 3)
        gene_rank["ratio_am85_vs_bench"] = np.round(gene_rank["am85_sd"].abs() / ref_am, 3)

    if not gene_rank.empty:
        gene_rank = gene_rank.assign(_sort=gene_rank["plof_pooled_sd"].abs().fillna(0.0)).sort_values(
            "_sort", ascending=False
        ).drop(columns="_sort").reset_index(drop=True)

    # Top individual rare coding variants (MAC >= 5, P < 5e-8)
    if "pval" in work.columns:
        pv = pd.to_numeric(work["pval"], errors="coerce")
        sig_v = work[(work["mac_num"] >= 5) & (pv < 5e-8)].copy()
        sig_v = sig_v[~sig_v["gene_name"].astype(str).str.startswith("ENSG")].copy()
        sig_v["effect_units"] = np.round(sig_v["effect"].to_numpy(np.float64) * unit_scale, 3)
        keep_cols = [
            c
            for c in ("variant_id", "gene_name", "protein_variant", "consequence", "mac", "effect", "se", "effect_units", "pval", "am_pathogenicity")
            if c in sig_v.columns
        ]
        var_rank = (
            sig_v.assign(_ae=sig_v["effect"].abs())
            .sort_values("_ae", ascending=False)[keep_cols]
            .reset_index(drop=True)
        )
    else:
        var_rank = pd.DataFrame()

    return {"gene_rankings": gene_rank, "variant_rankings": var_rank}
