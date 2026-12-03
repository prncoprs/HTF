from .dipe_linear import DiPELinear
from .dipe_linear import EXPERTS as DIPE_EXPERTS
from .dlinear import DLinear
from .fits import FITS, H_ORDERS as FITS_H_ORDERS, cut_freq as fits_cut_freq
from .sparsetsf import PERIOD as SPARSETSF_PERIOD, SparseTSF
from .timebase import PERIOD as TIMEBASE_PERIOD, TimeBase, TimeBaseOfficial

NAMES = ["DLinear", "FITS", "SparseTSF", "DiPE-Linear", "TimeBase"]


def build_baseline(name, L, H, dataset, C, h_order=None):
    """Baselines as used in the main tables (shared per-window normalization)."""
    if name == "DLinear":
        return DLinear(L, H)
    if name == "FITS":
        return FITS(L, H, fits_cut_freq(dataset, L, h_order))
    if name == "SparseTSF":
        return SparseTSF(L, H, SPARSETSF_PERIOD[dataset])
    if name == "DiPE-Linear":
        return DiPELinear(L, H, C, num_experts=DIPE_EXPERTS[dataset])
    if name == "TimeBase":
        return TimeBase(L, H, TIMEBASE_PERIOD[dataset])
    raise ValueError(f"unknown baseline {name}")


__all__ = ["DLinear", "FITS", "SparseTSF", "DiPELinear", "TimeBase", "TimeBaseOfficial",
           "build_baseline", "NAMES", "FITS_H_ORDERS"]
