"""
Fast Physics-Based 3D Structural & Geometric Pocket Detection Engine for AlphaFold v6 PDBs.

Computes per-residue 3D microenvironment (C-alpha/C-beta coords, pLDDT, burial/coordination,
half-sphere exposure) and 13-axis LIGSITE-style heavy-atom concavity pockets with
medicinal-chemistry druggability scoring (volume, enclosure depth, apolar/polar balance,
and AlphaFold structural rigidity pLDDT).
"""
from __future__ import annotations

import gzip
import math
from typing import Dict, List, Tuple

import numba as nb
import numpy as np

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
APOLAR_AA = set("AVILMFWYP")
POLAR_ANCHOR_AA = set("DEKRHNQST")

# 13 bidirectional 3D ray directions (LIGSITE: 3 axes + 6 face diagonals + 4 body diagonals)
DIRS_13 = np.array([
    [1, 0, 0], [0, 1, 0], [0, 0, 1],
    [1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1],
    [1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1],
], dtype=np.int32)
DIR_STEP_ANG = np.linalg.norm(DIRS_13.astype(np.float64), axis=1)


def parse_af_pdb_bytes(pdb_gz_bytes: bytes) -> Dict[str, np.ndarray]:
    """Single-pass fast parser for AlphaFold .pdb.gz bytes."""
    raw = gzip.decompress(pdb_gz_bytes).decode("ascii", errors="ignore")
    atom_xyz: List[Tuple[float, float, float]] = []
    atom_res_idx: List[int] = []
    atom_is_apolar: List[int] = []

    res_seq: List[int] = []
    res_aa1: List[str] = []
    res_plddt: List[float] = []
    ca_xyz: List[Tuple[float, float, float]] = []
    cb_xyz: List[Tuple[float, float, float]] = []

    cur_res = -999999
    cur_idx = -1
    has_cb = False

    for line in raw.splitlines():
        if not line.startswith("ATOM  "):
            continue
        atom_name = line[12:16].strip()
        # Skip hydrogens if any
        elem = line[76:78].strip() if len(line) >= 78 else atom_name[0]
        if elem == "H":
            continue
        rseq = int(line[22:26])
        x = float(line[30:38])
        y = float(line[38:46])
        z = float(line[46:54])
        if rseq != cur_res:
            if cur_idx >= 0 and not has_cb:
                cb_xyz[cur_idx] = ca_xyz[cur_idx]
            cur_res = rseq
            cur_idx += 1
            has_cb = False
            resname = line[17:20].strip()
            bfac = float(line[60:66])
            res_seq.append(rseq)
            res_aa1.append(AA3_TO_1.get(resname, "X"))
            res_plddt.append(bfac)
            ca_xyz.append((x, y, z))
            cb_xyz.append((x, y, z))

        if atom_name == "CA":
            ca_xyz[cur_idx] = (x, y, z)
            if not has_cb:
                cb_xyz[cur_idx] = (x, y, z)
        elif atom_name == "CB":
            cb_xyz[cur_idx] = (x, y, z)
            has_cb = True

        atom_xyz.append((x, y, z))
        atom_res_idx.append(cur_idx)
        atom_is_apolar.append(1 if (elem == "C" or elem == "S") else 0)

    if cur_idx >= 0 and not has_cb:
        cb_xyz[cur_idx] = ca_xyz[cur_idx]

    L = len(res_seq)
    if L == 0:
        return {
            "res_seq": np.empty(0, dtype=np.int32),
            "aa1": "",
            "plddt": np.empty(0, dtype=np.float32),
            "ca_xyz": np.empty((0, 3), dtype=np.float32),
            "cb_xyz": np.empty((0, 3), dtype=np.float32),
            "atom_xyz": np.empty((0, 3), dtype=np.float32),
            "atom_res_idx": np.empty(0, dtype=np.int32),
            "atom_is_apolar": np.empty(0, dtype=np.int8),
        }

    return {
        "res_seq": np.asarray(res_seq, dtype=np.int32),
        "aa1": "".join(res_aa1),
        "plddt": np.asarray(res_plddt, dtype=np.float32),
        "ca_xyz": np.asarray(ca_xyz, dtype=np.float32),
        "cb_xyz": np.asarray(cb_xyz, dtype=np.float32),
        "atom_xyz": np.asarray(atom_xyz, dtype=np.float32),
        "atom_res_idx": np.asarray(atom_res_idx, dtype=np.int32),
        "atom_is_apolar": np.asarray(atom_is_apolar, dtype=np.int8),
    }


@nb.njit(cache=True)
def _compute_burial_and_hse(ca_xyz, cb_xyz, plddt, plddt_min=50.0):
    """Exact C-beta coordination (8A, 12A) and upper half-sphere exposure (HSE-up)."""
    L = ca_xyz.shape[0]
    cn8 = np.zeros(L, dtype=np.int16)
    cn12 = np.zeros(L, dtype=np.int16)
    hse_up = np.zeros(L, dtype=np.int16)
    burial = np.zeros(L, dtype=np.float32)

    # Precompute unit CA->CB vectors
    u = np.zeros((L, 3), dtype=np.float32)
    for i in range(L):
        vx = cb_xyz[i, 0] - ca_xyz[i, 0]
        vy = cb_xyz[i, 1] - ca_xyz[i, 1]
        vz = cb_xyz[i, 2] - ca_xyz[i, 2]
        nm = math.sqrt(vx * vx + vy * vy + vz * vz)
        if nm > 1e-4:
            u[i, 0] = vx / nm
            u[i, 1] = vy / nm
            u[i, 2] = vz / nm

    for i in range(L):
        if plddt[i] < plddt_min:
            continue
        xi, yi, zi = cb_xyz[i, 0], cb_xyz[i, 1], cb_xyz[i, 2]
        uxi, uyi, uzi = u[i, 0], u[i, 1], u[i, 2]
        has_u = (uxi * uxi + uyi * uyi + uzi * uzi) > 0.5
        c8 = 0
        c12 = 0
        hu = 0
        for j in range(L):
            if i == j or plddt[j] < plddt_min:
                continue
            dx = cb_xyz[j, 0] - xi
            dy = cb_xyz[j, 1] - yi
            dz = cb_xyz[j, 2] - zi
            d2 = dx * dx + dy * dy + dz * dz
            if d2 <= 144.0:
                c12 += 1
                if d2 <= 64.0:
                    c8 += 1
                if has_u:
                    if dx * uxi + dy * uyi + dz * uzi >= 0.0:
                        hu += 1
                else:
                    hu += 1  # Glycine fallback: half of c12 adjusted below
        cn8[i] = c8
        cn12[i] = c12
        hse_up[i] = hu if has_u else (c12 // 2)
        # Smooth normalized burial score in [0, 1]
        # Typical buried core has cn12 >= 26, hse_up >= 14; surface loop has cn12 <= 14
        z = 0.14 * (c12 - 20.0) + 0.12 * (hse_up[i] - 10.0)
        burial[i] = 1.0 / (1.0 + math.exp(-z))
    return cn8, cn12, hse_up, burial


@nb.njit(cache=True)
def _detect_grid_pockets(
    atom_xyz,
    atom_res_idx,
    atom_is_apolar,
    res_plddt,
    res_is_apolar,
    res_is_polar,
    dirs_13,
    dir_step_ang,
    grid_h=2.0,
    plddt_min=50.0,
    psp_thresh=7,
    max_ray_ang=15.0,
    min_vox=8,
):
    """
    13-axis LIGSITE-style 3D concave pocket detection on folded heavy atoms (pLDDT >= plddt_min).
    Returns:
      - pocket_centers (K, 3)
      - pocket_stats (K, 7): [n_vox, vol_A3, mean_psp, max_psp, apolar_atom_frac, mean_plddt, druggability]
      - pocket_res_mask (K, L) uint8: 1 if residue lines pocket k
      - res_pocket_id (L,) int16: best druggable pocket lined (-1 if none)
      - res_pocket_lining_drug (L,) float32
      - res_pocket_prox_drug (L,) float32
      - res_max_psp (L,) float32
    """
    L = res_plddt.shape[0]
    n_atoms = atom_xyz.shape[0]

    # Bounding box of folded atoms
    xmin, ymin, zmin = 1e9, 1e9, 1e9
    xmax, ymax, zmax = -1e9, -1e9, -1e9
    n_folded = 0
    for a in range(n_atoms):
        r = atom_res_idx[a]
        if res_plddt[r] < plddt_min:
            continue
        n_folded += 1
        x, y, z = atom_xyz[a, 0], atom_xyz[a, 1], atom_xyz[a, 2]
        if x < xmin: xmin = x
        if y < ymin: ymin = y
        if z < zmin: zmin = z
        if x > xmax: xmax = x
        if y > ymax: ymax = y
        if z > zmax: zmax = z

    empty_centers = np.zeros((0, 3), dtype=np.float32)
    empty_stats = np.zeros((0, 7), dtype=np.float32)
    empty_mask = np.zeros((0, L), dtype=np.uint8)
    res_pid = np.full(L, -1, dtype=np.int16)
    res_lining = np.zeros(L, dtype=np.float32)
    res_prox = np.zeros(L, dtype=np.float32)
    res_psp = np.zeros(L, dtype=np.float32)

    if n_folded < 100:
        return empty_centers, empty_stats, empty_mask, res_pid, res_lining, res_prox, res_psp

    # Adaptive grid step if protein bounding box is huge (e.g., giant extended protein > 200 A)
    pad = 4.0
    dx_span = (xmax - xmin) + 2.0 * pad
    dy_span = (ymax - ymin) + 2.0 * pad
    dz_span = (zmax - zmin) + 2.0 * pad
    h = grid_h
    est_vox = (dx_span / h) * (dy_span / h) * (dz_span / h)
    if est_vox > 3_500_000:
        # Scale h slightly up to keep grid <= 3.5M voxels (max 3.0 A)
        h = min(3.0, h * ((est_vox / 3_000_000.0) ** (1.0 / 3.0)))

    ox = xmin - pad
    oy = ymin - pad
    oz = zmin - pad
    nx = int(math.ceil((xmax - xmin + 2.0 * pad) / h)) + 1
    ny = int(math.ceil((ymax - ymin + 2.0 * pad) / h)) + 1
    nz = int(math.ceil((zmax - zmin + 2.0 * pad) / h)) + 1

    if nx * ny * nz > 6_000_000:
        return empty_centers, empty_stats, empty_mask, res_pid, res_lining, res_prox, res_psp

    # 1. Mark occupied protein voxels (distance <= 2.6 A from heavy atom) and surface-shell voxels (<= 4.8 A)
    # occ: 0 = bulk empty, 1 = surface-adjacent empty shell, 2 = protein interior
    occ = np.zeros((nx, ny, nz), dtype=np.uint8)
    r_occ = 2.6
    r_shell = 4.8
    ro_cells = int(math.ceil(r_occ / h))
    rs_cells = int(math.ceil(r_shell / h))
    r_occ2 = r_occ * r_occ
    r_shell2 = r_shell * r_shell

    for a in range(n_atoms):
        r = atom_res_idx[a]
        if res_plddt[r] < plddt_min:
            continue
        ax, ay, az = atom_xyz[a, 0], atom_xyz[a, 1], atom_xyz[a, 2]
        gx = int(round((ax - ox) / h))
        gy = int(round((ay - oy) / h))
        gz = int(round((az - oz) / h))

        i0 = max(0, gx - rs_cells)
        i1 = min(nx - 1, gx + rs_cells)
        j0 = max(0, gy - rs_cells)
        j1 = min(ny - 1, gy + rs_cells)
        k0 = max(0, gz - rs_cells)
        k1 = min(nz - 1, gz + rs_cells)
        for ix in range(i0, i1 + 1):
            ddx = (ox + ix * h) - ax
            ddx2 = ddx * ddx
            if ddx2 > r_shell2:
                continue
            for iy in range(j0, j1 + 1):
                ddy = (oy + iy * h) - ay
                dxy2 = ddx2 + ddy * ddy
                if dxy2 > r_shell2:
                    continue
                for iz in range(k0, k1 + 1):
                    ddz = (oz + iz * h) - az
                    d2 = dxy2 + ddz * ddz
                    if d2 <= r_occ2:
                        occ[ix, iy, iz] = 2
                    elif d2 <= r_shell2 and occ[ix, iy, iz] == 0:
                        occ[ix, iy, iz] = 1

    # 2. For every surface-shell void voxel (occ == 1), compute 13-axis PSP enclosure score
    psp_grid = np.zeros((nx, ny, nz), dtype=np.uint8)
    cand_x = np.empty(nx * ny * nz // 4 + 1024, dtype=np.int32)
    cand_y = np.empty(nx * ny * nz // 4 + 1024, dtype=np.int32)
    cand_z = np.empty(nx * ny * nz // 4 + 1024, dtype=np.int32)
    cand_psp = np.empty(nx * ny * nz // 4 + 1024, dtype=np.uint8)
    n_cand = 0
    max_cand = cand_x.shape[0]

    max_steps = np.empty(13, dtype=np.int32)
    for d in range(13):
        max_steps[d] = max(2, int(math.floor(max_ray_ang / (dir_step_ang[d] * h))))

    for ix in range(1, nx - 1):
        for iy in range(1, ny - 1):
            for iz in range(1, nz - 1):
                if occ[ix, iy, iz] != 1:
                    continue
                score = 0
                for d in range(13):
                    dx, dy, dz = dirs_13[d, 0], dirs_13[d, 1], dirs_13[d, 2]
                    ms = max_steps[d]
                    hit_pos = False
                    for s in range(1, ms + 1):
                        tx = ix + s * dx
                        ty = iy + s * dy
                        tz = iz + s * dz
                        if tx < 0 or tx >= nx or ty < 0 or ty >= ny or tz < 0 or tz >= nz:
                            break
                        if occ[tx, ty, tz] == 2:
                            hit_pos = True
                            break
                    if not hit_pos:
                        continue
                    hit_neg = False
                    for s in range(1, ms + 1):
                        tx = ix - s * dx
                        ty = iy - s * dy
                        tz = iz - s * dz
                        if tx < 0 or tx >= nx or ty < 0 or ty >= ny or tz < 0 or tz >= nz:
                            break
                        if occ[tx, ty, tz] == 2:
                            hit_neg = True
                            break
                    if hit_neg:
                        score += 1
                if score >= psp_thresh:
                    psp_grid[ix, iy, iz] = score
                    if n_cand < max_cand:
                        cand_x[n_cand] = ix
                        cand_y[n_cand] = iy
                        cand_z[n_cand] = iz
                        cand_psp[n_cand] = score
                        n_cand += 1

    if n_cand < min_vox:
        return empty_centers, empty_stats, empty_mask, res_pid, res_lining, res_prox, res_psp

    # 3. 26-connected component clustering of candidate pocket voxels via BFS
    comp_id = np.full((nx, ny, nz), -1, dtype=np.int32)
    qx = np.empty(n_cand, dtype=np.int32)
    qy = np.empty(n_cand, dtype=np.int32)
    qz = np.empty(n_cand, dtype=np.int32)

    # Store up to 64 raw clusters before ranking/keeping top 15
    MAX_CLUST = 64
    cl_nvox = np.zeros(MAX_CLUST, dtype=np.int32)
    cl_cx = np.zeros(MAX_CLUST, dtype=np.float64)
    cl_cy = np.zeros(MAX_CLUST, dtype=np.float64)
    cl_cz = np.zeros(MAX_CLUST, dtype=np.float64)
    cl_sum_psp = np.zeros(MAX_CLUST, dtype=np.float64)
    cl_max_psp = np.zeros(MAX_CLUST, dtype=np.float64)
    cl_open_vox = np.zeros(MAX_CLUST, dtype=np.int32)
    # Voxel lists flattened for lining residue lookup
    vox_cid = np.full(n_cand, -1, dtype=np.int32)
    n_clust = 0
    min_vox_adj = max(6, int(round(min_vox * ((2.0 / h) ** 3))))

    for c_idx in range(n_cand):
        sx, sy, sz = cand_x[c_idx], cand_y[c_idx], cand_z[c_idx]
        if comp_id[sx, sy, sz] != -1:
            continue
        cid = n_clust
        head = 0
        tail = 0
        qx[tail] = sx
        qy[tail] = sy
        qz[tail] = sz
        tail += 1
        comp_id[sx, sy, sz] = cid

        nv = 0
        sumx, sumy, sumz = 0.0, 0.0, 0.0
        spsp, mpsp = 0.0, 0.0
        n_open = 0

        while head < tail:
            cx, cy, cz = qx[head], qy[head], qz[head]
            head += 1
            nv += 1
            pv = float(psp_grid[cx, cy, cz])
            sumx += ox + cx * h
            sumy += oy + cy * h
            sumz += oz + cz * h
            spsp += pv
            if pv > mpsp:
                mpsp = pv
            if pv <= 11.0:
                n_open += 1
            for dx in (-1, 0, 1):
                tx = cx + dx
                if tx < 0 or tx >= nx:
                    continue
                for dy in (-1, 0, 1):
                    ty = cy + dy
                    if ty < 0 or ty >= ny:
                        continue
                    for dz in (-1, 0, 1):
                        if dx == 0 and dy == 0 and dz == 0:
                            continue
                        tz = cz + dz
                        if tz < 0 or tz >= nz:
                            continue
                        if psp_grid[tx, ty, tz] >= psp_thresh and comp_id[tx, ty, tz] == -1:
                            comp_id[tx, ty, tz] = cid
                            qx[tail] = tx
                            qy[tail] = ty
                            qz[tail] = tz
                            tail += 1

        if nv >= min_vox_adj and n_open >= 2 and n_clust < MAX_CLUST:
            cl_nvox[cid] = nv
            cl_cx[cid] = sumx / nv
            cl_cy[cid] = sumy / nv
            cl_cz[cid] = sumz / nv
            cl_sum_psp[cid] = spsp
            cl_max_psp[cid] = mpsp
            cl_open_vox[cid] = n_open
            n_clust += 1
        else:
            # Mark invalid so voxels aren't counted
            for k in range(tail):
                comp_id[qx[k], qy[k], qz[k]] = -2

    if n_clust == 0:
        return empty_centers, empty_stats, empty_mask, res_pid, res_lining, res_prox, res_psp

    # 4. Identify lining residues & atoms for every valid cluster using fast grid lookup around each atom
    lining_mask = np.zeros((n_clust, L), dtype=np.uint8)
    cl_apolar_atoms = np.zeros(n_clust, dtype=np.int32)
    cl_total_atoms = np.zeros(n_clust, dtype=np.int32)
    r_line = 4.6
    rl_cells = int(math.ceil(r_line / h))
    r_line2 = r_line * r_line

    for a in range(n_atoms):
        r = atom_res_idx[a]
        if res_plddt[r] < plddt_min:
            continue
        ax, ay, az = atom_xyz[a, 0], atom_xyz[a, 1], atom_xyz[a, 2]
        gx = int(round((ax - ox) / h))
        gy = int(round((ay - oy) / h))
        gz = int(round((az - oz) / h))
        i0 = max(0, gx - rl_cells)
        i1 = min(nx - 1, gx + rl_cells)
        j0 = max(0, gy - rl_cells)
        j1 = min(ny - 1, gy + rl_cells)
        k0 = max(0, gz - rl_cells)
        k1 = min(nz - 1, gz + rl_cells)

        # Track which clusters this atom touches (usually 0 or 1)
        touched_any = -1
        best_psp_a = 0.0
        for ix in range(i0, i1 + 1):
            ddx = (ox + ix * h) - ax
            ddx2 = ddx * ddx
            if ddx2 > r_line2:
                continue
            for iy in range(j0, j1 + 1):
                ddy = (oy + iy * h) - ay
                dxy2 = ddx2 + ddy * ddy
                if dxy2 > r_line2:
                    continue
                for iz in range(k0, k1 + 1):
                    cid = comp_id[ix, iy, iz]
                    if cid < 0:
                        continue
                    ddz = (oz + iz * h) - az
                    if dxy2 + ddz * ddz <= r_line2:
                        lining_mask[cid, r] = 1
                        pv = float(psp_grid[ix, iy, iz])
                        if pv > best_psp_a:
                            best_psp_a = pv
                        if touched_any != cid:
                            cl_total_atoms[cid] += 1
                            cl_apolar_atoms[cid] += atom_is_apolar[a]
                            touched_any = cid
        if best_psp_a > res_psp[r]:
            res_psp[r] = best_psp_a

    # 5. Compute physicochemical druggability score D_k in [0, 1] for each pocket cluster
    vox_vol = h * h * h
    raw_stats = np.zeros((n_clust, 7), dtype=np.float32)
    raw_centers = np.zeros((n_clust, 3), dtype=np.float32)

    for cid in range(n_clust):
        nv = cl_nvox[cid]
        vol = nv * vox_vol
        mean_psp = cl_sum_psp[cid] / nv
        max_psp = cl_max_psp[cid]
        ap_atom_frac = cl_apolar_atoms[cid] / max(1, cl_total_atoms[cid])

        n_res_l = 0
        sum_plddt = 0.0
        n_ap_res = 0
        n_pol_res = 0
        for r in range(L):
            if lining_mask[cid, r] == 1:
                n_res_l += 1
                sum_plddt += res_plddt[r]
                n_ap_res += res_is_apolar[r]
                n_pol_res += res_is_polar[r]
        mean_plddt = sum_plddt / max(1, n_res_l)

        # Calibrated druggability logistic model (volume + depth + apolar balance + pLDDT rigidity + polar anchors)
        # Optimal small-molecule pocket volume: ~180 to 1500 A^3 (log10(V) centered ~2.75)
        lv = math.log10(max(vol, 30.0))
        s_vol = math.exp(-0.5 * ((lv - 2.75) / 0.55) ** 2)
        if vol < 120.0:
            s_vol *= (vol / 120.0)
        # Enclosure depth: mean_psp in [7, 12]
        s_depth = min(1.0, max(0.0, (mean_psp - 6.5) / 4.5))
        # Apolar atom ratio (optimal ~0.62-0.78 for druggable pockets, with >= 2 polar H-bond anchors)
        s_apolar = math.exp(-0.5 * ((ap_atom_frac - 0.68) / 0.18) ** 2)
        s_anchor = min(1.0, n_pol_res / 4.0)
        # Structural rigidity (high AlphaFold confidence >= 70)
        s_rig = min(1.0, max(0.0, (mean_plddt - 55.0) / 40.0))
        # Composite logit calibrated for discriminative range [0.15, 0.95]:
        # shallow/small clefts ~0.25-0.48, moderate ~0.50-0.68, prime druggable sites ~0.72-0.94
        z_drug = -3.8 + 1.85 * s_vol + 1.75 * s_depth + 1.35 * s_apolar + 0.55 * s_anchor + 1.25 * s_rig
        drug = 1.0 / (1.0 + math.exp(-z_drug))

        raw_centers[cid, 0] = cl_cx[cid]
        raw_centers[cid, 1] = cl_cy[cid]
        raw_centers[cid, 2] = cl_cz[cid]
        raw_stats[cid, 0] = float(nv)
        raw_stats[cid, 1] = float(vol)
        raw_stats[cid, 2] = float(mean_psp)
        raw_stats[cid, 3] = float(max_psp)
        raw_stats[cid, 4] = float(ap_atom_frac)
        raw_stats[cid, 5] = float(mean_plddt)
        raw_stats[cid, 6] = float(drug)

    # 6. Rank clusters by druggability * sqrt(min(vol, 1200)/300) and keep top 15
    rank_score = np.empty(n_clust, dtype=np.float64)
    for cid in range(n_clust):
        vol_w = math.sqrt(min(raw_stats[cid, 1], 1500.0) / 250.0)
        rank_score[cid] = raw_stats[cid, 6] * (0.5 + 0.5 * vol_w)
    order = np.argsort(-rank_score)
    K = min(15, n_clust)

    out_centers = np.zeros((K, 3), dtype=np.float32)
    out_stats = np.zeros((K, 7), dtype=np.float32)
    out_mask = np.zeros((K, L), dtype=np.uint8)
    for k in range(K):
        cid = order[k]
        out_centers[k] = raw_centers[cid]
        out_stats[k] = raw_stats[cid]
        out_mask[k] = lining_mask[cid]

    # Map back onto residues: best direct lining pocket + smooth centroid proximity
    for r in range(L):
        best_d = 0.0
        best_k = -1
        for k in range(K):
            if out_mask[k, r] == 1:
                dk = out_stats[k, 6]
                if dk > best_d:
                    best_d = dk
                    best_k = k
        res_pid[r] = best_k
        res_lining[r] = best_d

    return out_centers, out_stats, out_mask, res_pid, res_lining, res_prox, res_psp


def analyze_protein_3d(pdb_gz_bytes: bytes) -> Dict[str, object]:
    """
    Full 3D structural & geometric pocket analysis of one AlphaFold v6 .pdb.gz structure.
    """
    parsed = parse_af_pdb_bytes(pdb_gz_bytes)
    L = len(parsed["res_seq"])
    if L == 0:
        return {"L": 0}

    ca = parsed["ca_xyz"]
    cb = parsed["cb_xyz"]
    plddt = parsed["plddt"]
    aa1 = parsed["aa1"]

    res_is_apolar = np.fromiter((1 if c in APOLAR_AA else 0 for c in aa1), dtype=np.int8, count=L)
    res_is_polar = np.fromiter((1 if c in POLAR_ANCHOR_AA else 0 for c in aa1), dtype=np.int8, count=L)

    cn8, cn12, hse_up, burial = _compute_burial_and_hse(ca, cb, plddt, 50.0)
    p_centers, p_stats, p_mask, res_pid, res_lining, _, res_psp = _detect_grid_pockets(
        parsed["atom_xyz"],
        parsed["atom_res_idx"],
        parsed["atom_is_apolar"],
        plddt,
        res_is_apolar,
        res_is_polar,
        DIRS_13,
        DIR_STEP_ANG,
    )

    # Smooth 3D proximity to top druggable pockets (using distance to pocket lining residues + centroid)
    K = p_centers.shape[0]
    res_prox = np.zeros(L, dtype=np.float32)
    if K > 0:
        # Distance from each residue C-beta to pocket lining C-betas or pocket centroid
        for k in range(K):
            dk = float(p_stats[k, 6])
            l_idx = np.where(p_mask[k] == 1)[0]
            if len(l_idx) > 0:
                # Min distance to any lining residue C-beta
                diff = cb[:, None, :] - cb[None, l_idx, :]
                d2_min = np.min(np.sum(diff * diff, axis=2), axis=1)
                prox_k = dk * np.exp(-d2_min / (2.0 * 5.0 * 5.0))
            else:
                diff = cb - p_centers[k][None, :]
                d2 = np.sum(diff * diff, axis=1)
                prox_k = dk * np.exp(-d2 / (2.0 * 7.0 * 7.0))
            res_prox = np.maximum(res_prox, prox_k.astype(np.float32))
        # Ensure direct lining residues get at least their lining druggability
        res_prox = np.maximum(res_prox, res_lining)

    return {
        "L": L,
        "res_seq": parsed["res_seq"],
        "aa1": aa1,
        "ca_xyz": ca,
        "cb_xyz": cb,
        "plddt": plddt,
        "cn8": cn8,
        "cn12": cn12,
        "hse_up": hse_up,
        "burial": burial,
        "pocket_centers": p_centers,      # (K, 3)
        "pocket_stats": p_stats,          # (K, 7): [n_vox, vol_A3, mean_psp, max_psp, apolar_frac, mean_plddt, druggability]
        "pocket_lining_mask": p_mask,     # (K, L) uint8
        "res_pocket_id": res_pid,         # (L,) int16
        "res_pocket_lining": res_lining,  # (L,) float32
        "res_pocket_prox": res_prox,      # (L,) float32
        "res_max_psp": res_psp,           # (L,) float32
    }
