"""Hit reconstruction and alignment for six pairs of silicon strip planes."""

from .calibration import fit_core_tail, leave_one_out_calibration
from .charge_fit import fit_charge
from .charge_torch import fit_charge_torch
from .conventional import centroid, fit_projected, projected_residuals
from .electronics import (
    calibrate_blank,
    calibrate_channels,
    calibrate_coupling,
    extract_windows,
    load_response,
    robust_common_mode,
)
from .gap import correct_gap, gaps
from .geometry import correct_transverse, fit_soft, nominal, trackfit
from .inference import fit_joint, loo_inference
from .pipeline import align, empty_target, reconstruct
from .readout import conventional_signals, digitize, find_clusters, load_readout
from .response import build_response

__all__ = [
    "align",
    "build_response",
    "calibrate_blank",
    "calibrate_channels",
    "calibrate_coupling",
    "centroid",
    "conventional_signals",
    "correct_gap",
    "correct_transverse",
    "digitize",
    "empty_target",
    "extract_windows",
    "find_clusters",
    "fit_charge",
    "fit_charge_torch",
    "fit_core_tail",
    "fit_joint",
    "fit_projected",
    "fit_soft",
    "gaps",
    "leave_one_out_calibration",
    "load_readout",
    "load_response",
    "loo_inference",
    "nominal",
    "projected_residuals",
    "reconstruct",
    "robust_common_mode",
    "trackfit",
]
