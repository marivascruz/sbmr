"""
sbmr — Three-Dimensional Spatial Bayesian Meta-Regression on AlphaFold Protein Pockets.

Provides:
  - 13-axis LIGSITE-style geometric cavity & druggability detection (`pocket_geometry`)
  - Fast GRCh38-to-AlphaFold v6 3D coordinate & pocket mapping (`variant_3d_mapper`)
  - Pseudocount-free Spatial Bayesian Beta-Binomial Meta-Regression (`run_spatial_bbmr`)
  - Exact closed-form Spatial Bayesian Gaussian Meta-Regression (`run_spatial_bgmr`)
"""

__version__ = "0.1.0"

from sbmr._bbmr_core import BBMRConfig
from sbmr._bgmr_core import BGMRConfig
from sbmr.pocket_geometry import analyze_protein_3d, parse_af_pdb_bytes
from sbmr.spatial_metareg import (
    load_pocket_cache,
    run_spatial_bbmr,
    run_spatial_bgmr,
)
from sbmr.variant_3d_mapper import (
    attach_atlas_residue_features,
    map_variants_to_af_h5,
)

__all__ = [
    "__version__",
    "BBMRConfig",
    "BGMRConfig",
    "analyze_protein_3d",
    "parse_af_pdb_bytes",
    "load_pocket_cache",
    "map_variants_to_af_h5",
    "attach_atlas_residue_features",
    "run_spatial_bbmr",
    "run_spatial_bgmr",
]
