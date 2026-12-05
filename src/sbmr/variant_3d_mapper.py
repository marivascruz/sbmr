"""
Fast GRCh38 Coding Variant -> AlphaFold v6 3D Structure & Pocket Feature Mapper.

Maps (chr, pos, ref, alt) variants via `all_missense_variants_gr38.h5` (72M missense sites)
to (uniprot_id, pdb_filename, aa_pos, aa_pos_file, aa_ref, aa_alt), and attaches exact 3D
coordinates, pLDDT, burial, pocket ID, pocket lining/proximity druggability, and PSP depth
from `afv6_human_3d_pocket_atlas.h5`.
"""
from __future__ import annotations

import os
import time
from typing import Dict, Tuple

import h5py
import hdf5plugin  # noqa: F401 - required to read compressed datasets in all_missense_variants_gr38.h5
import numpy as np
import pandas as pd

SIR_H5 = os.environ.get("SBMR_SIR_H5", "sir-reference-data/all_missense_variants_gr38.h5")
ATLAS_H5 = os.environ.get("SBMR_ATLAS_H5", "data/afv6_human_3d_pocket_atlas.h5")

BASE_LUT = np.full(256, -1, dtype=np.int8)
BASE_LUT[ord("A")] = 0
BASE_LUT[ord("C")] = 1
BASE_LUT[ord("G")] = 2
BASE_LUT[ord("T")] = 3


def _encode_snp_keys_bytes(pos: np.ndarray, ref_b: np.ndarray, alt_b: np.ndarray) -> np.ndarray:
    """Pack (pos, single-base ref, single-base alt) into int64 keys."""
    r_code = BASE_LUT[ref_b.view(np.uint8)]
    a_code = BASE_LUT[alt_b.view(np.uint8)]
    valid = (r_code >= 0) & (a_code >= 0)
    keys = (pos.astype(np.int64) << 4) | (r_code.astype(np.int64) << 2) | a_code.astype(np.int64)
    return np.where(valid, keys, -1)


def _encode_snp_keys_str(pos: np.ndarray, ref_s: pd.Series, alt_s: pd.Series) -> np.ndarray:
    r_arr = ref_s.astype(str).to_numpy()
    a_arr = alt_s.astype(str).to_numpy()
    n = len(pos)
    keys = np.full(n, -1, dtype=np.int64)
    # Fast vectorized single-nucleotide check
    r_len = np.fromiter((len(x) for x in r_arr), dtype=np.int32, count=n)
    a_len = np.fromiter((len(x) for x in a_arr), dtype=np.int32, count=n)
    snv = (r_len == 1) & (a_len == 1)
    if not np.any(snv):
        return keys
    idx = np.where(snv)[0]
    r_c = BASE_LUT[np.fromiter((ord(r_arr[i][0]) for i in idx), dtype=np.uint8, count=len(idx))]
    a_c = BASE_LUT[np.fromiter((ord(a_arr[i][0]) for i in idx), dtype=np.uint8, count=len(idx))]
    ok = (r_c >= 0) & (a_c >= 0)
    idx_ok = idx[ok]
    keys[idx_ok] = (
        (pos[idx_ok].astype(np.int64) << 4)
        | (r_c[ok].astype(np.int64) << 2)
        | a_c[ok].astype(np.int64)
    )
    return keys


def map_variants_to_af_h5(df: pd.DataFrame, sir_h5: str = SIR_H5) -> pd.DataFrame:
    """
    Map unique (chr, pos, ref, alt) rows in `df` to (uniprot_id, pdb_filename, aa_pos, aa_pos_file, aa_change).
    Returns a DataFrame indexed identically to `df` (or adds columns directly on unique variant keys).
    """
    t0 = time.time()
    # Deduplicate on (chr, pos, ref, alt) so multi-group cohorts (IBD/Epi25) map once!
    uniq = df[["chr", "pos", "ref", "alt"]].drop_duplicates().copy()
    if hasattr(uniq["chr"], "cat"):
        uniq["chr"] = uniq["chr"].astype(str)
    if hasattr(uniq["ref"], "cat"):
        uniq["ref"] = uniq["ref"].astype(str)
    if hasattr(uniq["alt"], "cat"):
        uniq["alt"] = uniq["alt"].astype(str)
    # Normalize chr prefix
    chr_str = uniq["chr"].astype(str)
    if not chr_str.iloc[0].startswith("chr"):
        uniq["chr_norm"] = "chr" + chr_str
    else:
        uniq["chr_norm"] = chr_str

    n_u = len(uniq)
    out_uniprot = np.full(n_u, "", dtype=object)
    out_pdb = np.full(n_u, "", dtype=object)
    out_aapos = np.full(n_u, -1, dtype=np.int32)
    out_aapos_file = np.full(n_u, -1, dtype=np.int32)
    out_aachg = np.full(n_u, "", dtype=object)

    with h5py.File(sir_h5, "r") as hf:
        for ch, grp_idx in uniq.groupby("chr_norm", sort=False).groups.items():
            if f"{ch}_pos" not in hf:
                continue
            pos_q = uniq.loc[grp_idx, "pos"].to_numpy(np.int64)
            keys_q = _encode_snp_keys_str(pos_q, uniq.loc[grp_idx, "ref"], uniq.loc[grp_idx, "alt"])
            valid_q = keys_q >= 0
            if not np.any(valid_q):
                continue

            # Load reference chromosome arrays
            ref_pos = hf[f"{ch}_pos"][:]         # (M, 3): [genomic_pos, aa_pos, aa_pos_file]
            ref_ra = hf[f"{ch}_ref_alt"][:]      # (M, 4) |S1: [ref, alt, aa_ref, aa_alt]
            keys_r = _encode_snp_keys_bytes(ref_pos[:, 0], ref_ra[:, 0], ref_ra[:, 1])

            # Fast binary search via sorted reference keys
            order = np.argsort(keys_r, kind="mergesort")
            keys_r_sorted = keys_r[order]

            q_sub = keys_q[valid_q]
            ins = np.searchsorted(keys_r_sorted, q_sub)
            in_bounds = ins < len(keys_r_sorted)
            matched = np.zeros(len(q_sub), dtype=bool)
            matched[in_bounds] = keys_r_sorted[ins[in_bounds]] == q_sub[in_bounds]
            if not np.any(matched):
                continue

            orig_pos_idx = uniq.index.get_indexer(grp_idx)[valid_q][matched]
            r_idx = order[ins[matched]]

            uni_bytes = hf[f"{ch}_uniprot_id"][:][:, 0][r_idx]
            pdb_bytes = hf[f"{ch}_filename"][:][:, 0][r_idx]
            aa_ref_b = ref_ra[r_idx, 2]
            aa_alt_b = ref_ra[r_idx, 3]
            aa_p = ref_pos[r_idx, 1].astype(np.int32)
            aa_pf = ref_pos[r_idx, 2].astype(np.int32)

            out_uniprot[orig_pos_idx] = [x.decode("ascii") for x in uni_bytes]
            out_pdb[orig_pos_idx] = [x.decode("ascii") for x in pdb_bytes]
            out_aapos[orig_pos_idx] = aa_p
            out_aapos_file[orig_pos_idx] = aa_pf
            out_aachg[orig_pos_idx] = [
                f"{r.decode('ascii')}{p}{a.decode('ascii')}"
                for r, p, a in zip(aa_ref_b, aa_p, aa_alt_b)
            ]

    uniq["uniprot_id"] = out_uniprot
    uniq["pdb_filename"] = out_pdb
    uniq["aa_pos"] = out_aapos
    uniq["aa_pos_file"] = out_aapos_file
    uniq["aa_change"] = out_aachg
    uniq = uniq.drop(columns=["chr_norm"])

    n_mapped = int((out_aapos > 0).sum())
    print(
        f"[3D Map] Mapped {n_mapped:,}/{n_u:,} unique coding variants ({100.0*n_mapped/max(1,n_u):.1f}%) "
        f"to AlphaFold v6 residues in {time.time()-t0:.1f}s",
        flush=True,
    )
    return uniq


def attach_atlas_residue_features(
    mapped_uniq: pd.DataFrame,
    atlas_h5: str = ATLAS_H5,
) -> pd.DataFrame:
    """
    Attach exact 3D C-beta coordinates, pLDDT, burial, pocket_id, pocket_lining,
    pocket_prox, and max_psp from the genome-wide AlphaFold v6 pocket atlas.
    """
    t0 = time.time()
    n = len(mapped_uniq)
    cx = np.full(n, np.nan, dtype=np.float32)
    cy = np.full(n, np.nan, dtype=np.float32)
    cz = np.full(n, np.nan, dtype=np.float32)
    plddt = np.full(n, np.nan, dtype=np.float32)
    burial = np.full(n, np.nan, dtype=np.float32)
    pocket_id = np.full(n, -1, dtype=np.int8)
    pocket_lining = np.zeros(n, dtype=np.float32)
    pocket_prox = np.zeros(n, dtype=np.float32)
    max_psp = np.zeros(n, dtype=np.float32)

    valid = mapped_uniq["pdb_filename"].astype(str).str.len() > 0
    sub_idx = np.where(valid.to_numpy())[0]
    if len(sub_idx) == 0:
        return mapped_uniq

    sub = mapped_uniq.iloc[sub_idx]
    with h5py.File(atlas_h5, "r") as hf:
        avail = set(hf.keys())
        for pdb_fn, grp in sub.groupby("pdb_filename", sort=False):
            if pdb_fn not in avail:
                continue
            g = hf[pdb_fn]
            res_seq = g["res_seq"][:]
            cb = g["cb_xyz"][:]
            feats = g["res_feats_u8"][:]
            pid = g["res_pid"][:]

            # Map aa_pos_file -> index in res_seq (usually res_seq[k] == k+1)
            q_pf = grp["aa_pos_file"].to_numpy(np.int32)
            # Fast O(1) lookup via searchsorted (res_seq is strictly sorted)
            ins = np.searchsorted(res_seq, q_pf)
            ok = (ins < len(res_seq)) & (res_seq[np.minimum(ins, len(res_seq) - 1)] == q_pf)
            if not np.any(ok):
                continue

            row_pos = sub_idx[sub.index.get_indexer(grp.index)[ok]]
            r_i = ins[ok]
            cx[row_pos] = cb[r_i, 0]
            cy[row_pos] = cb[r_i, 1]
            cz[row_pos] = cb[r_i, 2]
            plddt[row_pos] = feats[r_i, 0].astype(np.float32) / 2.5
            burial[row_pos] = feats[r_i, 1].astype(np.float32) / 255.0
            pocket_id[row_pos] = pid[r_i]
            pocket_lining[row_pos] = feats[r_i, 3].astype(np.float32) / 255.0
            pocket_prox[row_pos] = feats[r_i, 4].astype(np.float32) / 255.0
            max_psp[row_pos] = feats[r_i, 5].astype(np.float32)

    out = mapped_uniq.copy()
    out["x3d"] = cx
    out["y3d"] = cy
    out["z3d"] = cz
    out["plddt"] = plddt
    out["burial"] = burial
    out["pocket_id"] = pocket_id
    out["pocket_lining"] = pocket_lining
    out["pocket_prox"] = pocket_prox
    out["max_psp"] = max_psp

    n_ok = int(np.isfinite(cx).sum())
    print(
        f"[3D Atlas] Attached 3D coordinates & pocket signatures for {n_ok:,}/{len(sub_idx):,} "
        f"mapped variants ({100.0*n_ok/max(1,len(sub_idx)):.1f}%) in {time.time()-t0:.1f}s",
        flush=True,
    )
    return out
