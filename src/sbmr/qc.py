"""
Variant loading, column resolution, germline protein-altering coding curation,
and MAC-ordered greedy within-gene LD pruning utilities for bbmr.
"""
from __future__ import annotations

import collections
import gzip
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

DEFAULT_PLOF_CONSEQUENCES: Set[str] = {
    "stop_gained",
    "splice_acceptor_variant",
    "splice_donor_variant",
    "frameshift_variant",
}

CANONICAL_CODING_CONSEQUENCES: Set[str] = {
    "missense_variant",
    "frameshift_variant",
    "stop_gained",
    "splice_donor_variant",
    "splice_acceptor_variant",
    "inframe_deletion",
    "inframe_insertion",
    "start_lost",
    "stop_lost",
    "protein_altering_variant",
}

DEFAULT_EXCLUDED_CONSEQUENCES: Set[str] = {
    "synonymous_variant",
    "splice_region_variant",
    "splice_polypyrimidine_tract_variant",
    "splice_donor_region_variant",
    "splice_donor_5th_base_variant",
    "intron_variant",
    "5_prime_UTR_variant",
    "3_prime_UTR_variant",
    "non_coding_transcript_exon_variant",
    "upstream_gene_variant",
    "downstream_gene_variant",
    "intergenic_variant",
    "stop_retained_variant",
    "start_retained_variant",
}

# B-cell AID somatic hypermutation / high-identity paralog artifacts audited separately
DEFAULT_SHM_EXCLUSION_GENES: Set[str] = {"IGLL5"}

COLUMN_ALIASES: Dict[str, Sequence[str]] = {
    "variant_id": (
        "variant_id", "variantID", "variant", "locus_alleles", "ID", "SNP", "MarkerName", "varid"
    ),
    "gene_id": ("gene_id", "ENSEMBL", "ensembl_gene_id", "GeneID", "gene_ensembl"),
    "gene_name": ("gene_name", "SYMBOL", "gene", "GENE", "Gene", "hgnc_symbol", "gene_symbol"),
    "group": ("group", "cohort", "ancestry", "phenotype", "stratum", "analysis_group"),
    "consequence": (
        "consequence", "Consequence", "csq", "CSQ", "most_severe_consequence",
        "functional_class", "annotation", "var_type"
    ),
    "ac_case": (
        "ac_case", "AC_case", "case_ac", "Cases_AC", "ac_cases", "AC_cases",
        "case_allele_count", "y"
    ),
    "ac_ctrl": (
        "ac_ctrl", "AC_ctrl", "ctrl_ac", "Controls_AC", "ac_controls", "AC_controls",
        "control_allele_count", "c"
    ),
    "an_case": (
        "an_case", "AN_case", "case_an", "Cases_AN", "an_cases", "AN_cases",
        "case_allele_number"
    ),
    "an_ctrl": (
        "an_ctrl", "AN_ctrl", "ctrl_an", "Controls_AN", "an_controls", "AN_controls",
        "control_allele_number"
    ),
    "am_pathogenicity": (
        "am_pathogenicity", "alphamissense", "AlphaMissense", "am_score", "AM_score", "AM"
    ),
    "prob_0": (
        "prob_0", "constraint", "hmm_constraint", "regional_constraint", "p_constraint", "oe_prob"
    ),
    "beta": ("beta_hybrid", "beta", "BETA", "log_or", "Effect", "effect"),
    "se": ("se", "SE", "se_hybrid", "stderr", "StdErr"),
    "var_beta": ("var_hybrid", "var_beta", "variance"),
    "used_firth_fallback": ("used_firth_fallback", "use_bb_exact", "is_sparse"),
    "chr": ("chr", "CHR", "chrom", "CHROM", "chromosome"),
    "pos": ("pos", "POS", "position", "bp", "BP"),
}


def load_variant_table(path: str | Path, nrows: Optional[int] = None) -> pd.DataFrame:
    """Load variant summary statistics from Parquet, TSV, CSV, .gz, or .bgz."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Variant summary-statistic file not found: {p}")
    lower = p.name.lower()
    if lower.endswith(".parquet") or lower.endswith(".pq"):
        df = pd.read_parquet(p)
        return df.head(nrows) if nrows is not None else df

    compression = "gzip" if (lower.endswith(".gz") or lower.endswith(".bgz")) else "infer"
    # Detect delimiter from header line
    if compression == "gzip":
        with gzip.open(p, "rt", encoding="utf-8", errors="replace") as fh:
            first_line = fh.readline()
    else:
        with open(p, "rt", encoding="utf-8", errors="replace") as fh:
            first_line = fh.readline()
    sep = "\t" if "\t" in first_line else ","
    return pd.read_csv(p, sep=sep, compression=compression, nrows=nrows, low_memory=False)


def resolve_columns(
    df: pd.DataFrame,
    col_map: Optional[Mapping[str, str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """
    Standardize column names to canonical bbmr names using explicit col_map
    overrides plus case-insensitive alias matching.
    """
    col_map = dict(col_map or {})
    existing = list(df.columns)
    lower_lookup = {c.lower(): c for c in existing}
    resolved: Dict[str, str] = {}
    rename_dict: Dict[str, str] = {}

    for canonical, aliases in COLUMN_ALIASES.items():
        if canonical in col_map:
            src = col_map[canonical]
            if src not in df.columns:
                raise KeyError(
                    f"Mapped column '{src}' for '{canonical}' not found. "
                    f"Available columns: {existing}"
                )
            resolved[canonical] = src
            if src != canonical:
                rename_dict[src] = canonical
            continue

        for alias in aliases:
            if alias in df.columns:
                resolved[canonical] = alias
                if alias != canonical:
                    rename_dict[alias] = canonical
                break
            if alias.lower() in lower_lookup:
                src = lower_lookup[alias.lower()]
                resolved[canonical] = src
                if src != canonical:
                    rename_dict[src] = canonical
                break

    out = df.rename(columns=rename_dict).copy()

    # Validate required count columns
    required = ["ac_case", "ac_ctrl", "an_case", "an_ctrl"]
    missing_req = [c for c in required if c not in out.columns]
    if missing_req:
        raise ValueError(
            f"Missing required allele count/number columns: {missing_req}. "
            f"Pass explicit --col-map or rename columns. Found: {list(df.columns)}"
        )

    # Ensure both gene_id and gene_name exist
    if "gene_name" not in out.columns and "gene_id" not in out.columns:
        raise ValueError(
            "Input must include a gene identifier column (e.g., gene_name, SYMBOL, or gene_id)."
        )
    if "gene_name" not in out.columns:
        out["gene_name"] = out["gene_id"].astype(str)
    if "gene_id" not in out.columns:
        out["gene_id"] = out["gene_name"].astype(str)

    if "group" not in out.columns:
        out["group"] = "ALL"

    if "variant_id" not in out.columns:
        if "chr" in out.columns and "pos" in out.columns:
            out["variant_id"] = (
                out["chr"].astype(str) + ":" + out["pos"].astype(str) + ":" + out.index.astype(str)
            )
        else:
            out["variant_id"] = out["gene_name"].astype(str) + ":" + out.index.astype(str)

    if "consequence" not in out.columns:
        out["consequence"] = "missense_variant"

    # Compute var_beta from se if provided
    if "var_beta" not in out.columns and "se" in out.columns:
        out["var_beta"] = np.square(pd.to_numeric(out["se"], errors="coerce"))

    return out, resolved


def _normalize_consequence(series: pd.Series) -> pd.Series:
    """Extract primary Sequence Ontology consequence term (handling VEP '&' compound terms)."""
    s = series.fillna("unknown").astype(str).str.strip()
    # If compound VEP term like 'splice_donor_variant&frameshift_variant', take highest-severity coding term
    def pick(val: str) -> str:
        if "&" not in val:
            return val
        parts = [p.strip() for p in val.split("&")]
        for p in parts:
            if p in DEFAULT_PLOF_CONSEQUENCES:
                return p
        for p in parts:
            if p in CANONICAL_CODING_CONSEQUENCES:
                return p
        return parts[0]

    return s.map(pick)


def curate_coding_variants(
    df: pd.DataFrame,
    max_af: float = 1e-3,
    min_mac: int = 1,
    strict_coding_only: bool = True,
    exclude_genes: Optional[Iterable[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, int]]:
    """
    Filter to germline rare protein-altering coding variants.

    Returns:
      - curated_df: variants retained for exome-wide discovery
      - excluded_audit_df: variants in excluded SHM/paralog genes (e.g., IGLL5) for separate audit
      - qc_counts: dictionary summarizing every QC step
    """
    n_raw = len(df)
    work = df.copy()
    for col in ("ac_case", "ac_ctrl", "an_case", "an_ctrl"):
        work[col] = pd.to_numeric(work[col], errors="coerce")

    valid_counts = (
        work["ac_case"].notna()
        & work["ac_ctrl"].notna()
        & work["an_case"].notna()
        & work["an_ctrl"].notna()
        & (work["ac_case"] >= 0)
        & (work["ac_ctrl"] >= 0)
        & (work["an_case"] > 0)
        & (work["an_ctrl"] > 0)
    )
    work = work.loc[valid_counts].copy()
    n_valid = len(work)

    work["mac_total"] = work["ac_case"] + work["ac_ctrl"]
    work["an_total"] = work["an_case"] + work["an_ctrl"]
    work["af_pooled"] = work["mac_total"] / np.clip(work["an_total"], 1.0, None)

    work = work.loc[(work["mac_total"] >= min_mac) & (work["af_pooled"] <= max_af)].copy()
    n_af = len(work)

    work["consequence"] = _normalize_consequence(work["consequence"])
    if strict_coding_only:
        is_coding = work["consequence"].isin(CANONICAL_CODING_CONSEQUENCES) & (
            ~work["consequence"].isin(DEFAULT_EXCLUDED_CONSEQUENCES)
        )
        n_noncoding_removed = int((~is_coding).sum())
        work = work.loc[is_coding].copy()
    else:
        n_noncoding_removed = 0

    excl_set = set(DEFAULT_SHM_EXCLUSION_GENES if exclude_genes is None else exclude_genes)
    is_excl_gene = work["gene_name"].astype(str).isin(excl_set)
    excluded_audit_df = work.loc[is_excl_gene].copy().reset_index(drop=True)
    curated_df = work.loc[~is_excl_gene].copy().reset_index(drop=True)

    qc_counts = {
        "n_raw_rows": int(n_raw),
        "n_valid_counts": int(n_valid),
        "n_after_af_mac_filter": int(n_af),
        "n_noncoding_or_splice_region_removed": int(n_noncoding_removed),
        "n_shm_excluded_variants": int(len(excluded_audit_df)),
        "n_curated_variants": int(len(curated_df)),
        "n_curated_genes": int(curated_df["gene_name"].nunique()) if len(curated_df) else 0,
    }
    return curated_df, excluded_audit_df, qc_counts


def load_ld_adjacency(
    ld_pairs_path: str | Path,
    r_threshold: float = 0.05,
    target_vids: Optional[Set[str]] = None,
) -> Dict[str, Set[str]]:
    """
    Load an external within-gene LD edge list (TSV/CSV/Parquet with columns
    var1, var2, r [or r2]) and build an undirected adjacency dictionary for |r| > r_threshold.
    """
    p = Path(ld_pairs_path)
    if not p.exists():
        raise FileNotFoundError(f"LD pairs file not found: {p}")
    ldf = load_variant_table(p)
    cols = {c.lower(): c for c in ldf.columns}
    c1 = cols.get("var1") or cols.get("variant1") or cols.get("id1") or ldf.columns[0]
    c2 = cols.get("var2") or cols.get("variant2") or cols.get("id2") or ldf.columns[1]
    cr = cols.get("r") or cols.get("corr")
    cr2 = cols.get("r2") or cols.get("rsq")

    if cr is not None:
        mask = np.abs(pd.to_numeric(ldf[cr], errors="coerce").to_numpy()) > r_threshold
    elif cr2 is not None:
        mask = pd.to_numeric(ldf[cr2], errors="coerce").to_numpy() > (r_threshold ** 2)
    else:
        mask = np.ones(len(ldf), dtype=bool)

    sub = ldf.loc[mask, [c1, c2]]
    adj: Dict[str, Set[str]] = collections.defaultdict(set)
    for u, v in zip(sub[c1].astype(str), sub[c2].astype(str)):
        if u == v:
            continue
        if target_vids is not None and (u not in target_vids or v not in target_vids):
            continue
        adj[u].add(v)
        adj[v].add(u)
    return adj


def greedy_ld_prune(
    df: pd.DataFrame,
    adj: Mapping[str, Set[str]],
) -> Tuple[pd.DataFrame, int]:
    """
    MAC-ordered greedy within-gene LD pruning.
    Within each (gene_id, group), keeps highest-MAC variants first and prunes
    downstream neighbors linked in `adj`.
    """
    n = len(df)
    if n == 0 or not adj:
        return df.copy().reset_index(drop=True), 0

    keep_mask = np.ones(n, dtype=bool)
    vids = df["variant_id"].astype(str).to_numpy()
    macs = (
        df["ac_case"].to_numpy(np.int64) + df["ac_ctrl"].to_numpy(np.int64)
    )
    in_adj = np.fromiter((v in adj for v in vids), dtype=bool, count=n)
    if np.any(in_adj):
        sub_idx = np.flatnonzero(in_adj)
        gids = df["gene_id"].astype(str).to_numpy()[sub_idx]
        grps = df["group"].astype(str).to_numpy()[sub_idx]
        by_gg: Dict[Tuple[str, str], list] = collections.defaultdict(list)
        for pos_i, orig_i in enumerate(sub_idx):
            by_gg[(gids[pos_i], grps[pos_i])].append(int(orig_i))
        for idxs in by_gg.values():
            if len(idxs) <= 1:
                continue
            idxs.sort(key=lambda k: (-macs[k], vids[k]))
            pruned_vids: Set[str] = set()
            for k in idxs:
                v = vids[k]
                if v in pruned_vids:
                    keep_mask[k] = False
                else:
                    pruned_vids.update(adj[v])

    removed = int((~keep_mask).sum())
    return df.loc[keep_mask].copy().reset_index(drop=True), removed
