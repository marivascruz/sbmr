"""Command-line interface for sbmr (3D Spatial Bayesian Meta-Regression)."""
from __future__ import annotations

import argparse
import gzip
import json
import sys

import pandas as pd

from sbmr import (
    __version__,
    analyze_protein_3d,
    load_pocket_cache,
    run_spatial_bbmr,
    run_spatial_bgmr,
)


def cmd_pockets(args: argparse.Namespace) -> int:
    with open(args.pdb, "rb") as f:
        raw = f.read()
    if not args.pdb.endswith(".gz"):
        raw = gzip.compress(raw)
    res = analyze_protein_3d(raw)
    p_stats = res.get("pocket_stats", [])
    p_centers = res.get("pocket_centers", [])
    p_mask = res.get("pocket_lining_mask", [])
    out = [
        {
            "rank": i + 1,
            "vol_A3": round(float(p_stats[i, 1]), 1),
            "druggability": round(float(p_stats[i, 6]), 4),
            "mean_psp": round(float(p_stats[i, 2]), 2),
            "mean_plddt": round(float(p_stats[i, 5]), 1),
            "n_lining": int(p_mask[i].sum()),
            "center_xyz": [round(float(x), 2) for x in p_centers[i]],
        }
        for i in range(len(p_stats))
    ]
    print(json.dumps({"pdb": args.pdb, "n_pockets": len(out), "pockets": out[: args.top]}, indent=2))
    return 0


def cmd_run_sbbmr(args: argparse.Namespace) -> int:
    df = pd.read_parquet(args.input) if args.input.endswith(".parquet") else pd.read_csv(args.input, sep="\t")
    pcache = load_pocket_cache(args.atlas) if args.atlas else {}
    genes, pockets, cal = run_spatial_bbmr(
        df, pocket_cache=pcache, n_workers=args.workers, min_variants=args.min_variants, permute_3d=args.permute_3d
    )
    genes.to_csv(f"{args.out_prefix}_genes.tsv.gz", sep="\t", index=False, compression="gzip")
    pockets.to_csv(f"{args.out_prefix}_pockets.tsv.gz", sep="\t", index=False, compression="gzip")
    print(json.dumps(cal, indent=2))
    return 0


def cmd_run_sbgmr(args: argparse.Namespace) -> int:
    df = pd.read_parquet(args.input) if args.input.endswith(".parquet") else pd.read_csv(args.input, sep="\t")
    pcache = load_pocket_cache(args.atlas) if args.atlas else {}
    genes, pockets, cal = run_spatial_bgmr(
        df, pocket_cache=pcache, n_workers=args.workers, min_variants=args.min_variants, permute_3d=args.permute_3d
    )
    genes.to_csv(f"{args.out_prefix}_genes.tsv.gz", sep="\t", index=False, compression="gzip")
    pockets.to_csv(f"{args.out_prefix}_pockets.tsv.gz", sep="\t", index=False, compression="gzip")
    print(json.dumps(cal, indent=2))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="sbmr",
        description="3D Spatial Bayesian Meta-Regression (sBBMR & exact closed-form sBGMR) on AlphaFold protein pockets.",
    )
    parser.add_argument("--version", action="version", version=f"sbmr {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("detect-pockets", help="Detect 13-axis geometric pockets & druggability from an AlphaFold PDB(.gz)")
    p1.add_argument("pdb", help="Path to AlphaFold .pdb or .pdb.gz structure")
    p1.add_argument("--top", type=int, default=10, help="Show top-K pockets (default: 10)")
    p1.set_defaults(func=cmd_pockets)

    for name, fn, help_txt in [
        ("run-sbbmr", cmd_run_sbbmr, "Run 3D Spatial Bayesian Beta-Binomial Meta-Regression (case-control)"),
        ("run-sbgmr", cmd_run_sbgmr, "Run Exact Closed-Form 3D Spatial Bayesian Gaussian Meta-Regression (quantitative)"),
    ]:
        p = sub.add_parser(name, help=help_txt)
        p.add_argument("--input", required=True, help="3D-mapped variant Parquet or TSV")
        p.add_argument("--atlas", default="", help="Optional AlphaFold v6 pocket atlas HDF5")
        p.add_argument("--out-prefix", required=True, help="Output file prefix")
        p.add_argument("--workers", type=int, default=4, help="Parallel worker processes")
        p.add_argument("--min-variants", type=int, default=25, help="Minimum coding variants per gene")
        p.add_argument("--permute-3d", action="store_true", help="Run 3D coordinate-permutation null audit")
        p.set_defaults(func=fn)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
