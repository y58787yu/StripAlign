"""Reconstruct a telescope without consulting crossing or geometry labels."""

import numpy as np

from .evaluation import residuals
from .gap import correct_gap
from .geometry import correct_transverse, fit_soft
from .inference import fit_joint, loo_inference
from .readout import (
    alignment_split,
    conventional_signals,
    find_clusters,
    observations,
)


def align(observed, response, *, power=13, seed=438900, batch_size=128, vertical_symmetry=True):
    """Fit the same observations once per alignment method.

    Apply the transverse constraint separately to each of the two fitted
    branches. The longitudinal update always starts from the joint fit
    before the transverse adjustment. No refined coordinates enter a fit.
    Set vertical_symmetry=False if the accepted through-going muons are
    expected to have a nonzero mean slope.
    """
    baseline = fit_soft(observed)
    joint = fit_joint(observed, response, baseline["geometry"])
    step = correct_gap(observed, joint, response, power=power, seed=seed, batch_size=batch_size)

    diagnostics = {
        "conventional": baseline["diagnostics"],
        "joint": joint["diagnostics"],
        "longitudinal": step["diagnostics"],
    }
    poses = {"conventional": baseline["geometry"]}
    for name, state in [("single_strip", joint), ("combined", step)]:
        g = state["geometry"]
        if vertical_symmetry:
            result = correct_transverse(observed, g)
            g = result["geometry"]
            diagnostics[name + "_transverse"] = result["diagnostics"]
        poses[name] = g
    return dict(geometries=poses, applied_b_mm=float(step["applied_b"]), diagnostics=diagnostics)


def reconstruct(geometries, observed, response):
    """Apply leave-one-plane-out refinement at each geometry and form both residuals."""
    results = {}
    for name in ("conventional", "single_strip", "combined"):
        g = geometries[name]
        if name == "conventional":
            u = observed["u"].copy()
        else:
            u = loo_inference(g, observed, response)["refined_u"]
        inc, loo = residuals(g, u, observed["mask"])
        results[name] = dict(u_mm=u, fitted_um=inc, loo_um=loo)
    return results


def empty_target(
    raw_adc, event_id, *, readout, response, training=1000, evaluation=1000, **fit_options
):
    """Apply the full-coverage MC selection, fit and evaluate an empty telescope.

    The supplied raw frames must have already passed the trigger requirement.
    For other selection policies use observations(), align() and reconstruct()
    directly, with the user's chosen clusters and event partitions.
    """
    q = conventional_signals(raw_adc, readout)
    clusters = find_clusters(q, readout["noise_adc"])
    split = alignment_split(clusters, event_id, training=training, evaluation=evaluation)
    wide = np.zeros(len(raw_adc), bool)
    wide[split["partial"]] = True
    train, law = observations(
        raw_adc,
        clusters,
        split["selected"],
        readout,
        wide=wide,
        rows=np.r_[split["through"], split["partial"]],
        response=response,
    )
    fit = align(train, law, **fit_options)
    rows = split["evaluation"]
    test, test_law = observations(
        raw_adc, clusters, split["selected"], readout, rows=rows, response=response
    )
    predictions = reconstruct(fit["geometries"], test, test_law)
    return dict(
        **fit,
        predictions=predictions,
        split=split,
        single=test["single"],
        mask=test["mask"],
        event_id=np.asarray(event_id)[rows],
    )
