"""Plot residuals, geometry errors and station gaps from arrays supplied by the caller."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from scipy.special import ndtr

from stripalign.evaluation import gaussian_core
from stripalign.geometry import ZS

COLORS = ("#2754b0", "#bb393c", "#087d78")


def _axes(rows, columns, size):
    fig = Figure(figsize=size, layout="constrained")
    axes = fig.subplots(rows, columns)
    for ax in np.asarray(axes).flat:
        ax.tick_params(direction="in", top=True, right=True, labelsize=8)
        ax.xaxis.label.set_size(9)
        ax.yaxis.label.set_size(9)
    return fig, axes


def _bootstrap(n, draws, seed):
    if n < 2 or draws < 2:
        raise ValueError("At least two configurations and two resamples are required")
    rng = np.random.default_rng(seed)
    rows = rng.integers(n, size=(draws, n)) + np.arange(draws)[:, None] * n
    return np.bincount(rows.ravel(), minlength=n * draws).reshape(draws, n) / n


def _station_rms(ax, x, errors, weights, label, index, *, paired_planes=False):
    # Pair the two plane axes for transverse errors. Gaps have one value per station.
    a = np.asarray(errors, float)
    if a.shape != (weights.shape[1], 12 if paired_planes else 6):
        raise ValueError("Check the number of configurations, stations or planes")
    squares = (a.reshape(len(a), 6, -1) ** 2).mean(axis=2)
    if not np.isfinite(squares).all():
        raise ValueError("Expected finite geometry errors")
    center = np.sqrt(squares.mean(axis=0))
    se = np.sqrt(weights @ squares).std(axis=0, ddof=1)
    ax.errorbar(
        x,
        center,
        yerr=se,
        fmt=("o-", "^--", "s-.")[index],
        color=COLORS[index],
        capsize=2,
        ms=3.4,
        lw=1,
        label=label,
    )


def _containment(values):
    a = np.abs(np.asarray(values, float))
    if a.ndim != 3 or a.shape[-1] != 12 or np.isinf(a).any():
        raise ValueError("Expected single-strip errors with shape (cases, events, 12)")
    center, se = [], []
    for x in a.transpose(2, 0, 1):
        cases, rows = np.nonzero(np.isfinite(x))
        if len(np.unique(cases)) < 2:
            raise ValueError("Need hits from at least two configurations on each plane")
        y = x[cases, rows]
        center.append(np.percentile(y, 68))
        leave_out = [np.percentile(y[cases != i], 68) for i in range(len(a))]
        se.append(np.std(leave_out) * np.sqrt(len(a) - 1))
    return np.array(center), np.array(se)


def _residual_panel(ax, values, limit, label, color):
    fit = gaussian_core(values, half_window_um=limit)
    edges = np.arange(-200, 201, 10)
    counts = np.histogram(np.asarray(values).ravel(), edges)[0]
    ax.stairs(counts, edges / 1000, lw=0.85, color=color, baseline=None, label=f"{label} histogram")
    x = np.linspace(-limit, limit, 481)
    mu, sigma = fit["mean_um"], fit["sigma_um"]
    area = fit["fit_count"] / (ndtr((limit - mu) / sigma) - ndtr((-limit - mu) / sigma))
    curve = area * (ndtr((x + 5 - mu) / sigma) - ndtr((x - 5 - mu) / sigma))
    ax.plot(x / 1000, curve, "--", lw=1.3, color=color, label=f"{label} Gaussian fit")


def plot_mc(results, *, draws=30000, seed=122117):
    """Two methods, each with included_um, loo_um, transverse_mm and single_error_um."""
    if len(results) != 2:
        raise ValueError("Supply exactly two reconstruction methods")
    fig, ((a, b), (c, d)) = _axes(2, 2, (9.2, 6.1))
    for ax, title in zip(
        (a, b, c, d),
        (
            "(a)  Fitted-hit residuals",
            "(b)  Leave-one-plane-out residuals",
            "(c)  Silicon plane positions",
            "(d)  Single-strip hit positions",
        ),
        strict=True,
    ):
        ax.set_title(title, loc="left", fontsize=10, pad=41 if ax in (a, b) else 17)
    a.set_xlabel("Hit position − fitted position (mm)")
    b.set_xlabel("Hit position − predicted position (mm)")
    for ax in (a, b):
        ax.set(ylabel="Counts / 0.01 mm", xlim=(-0.2, 0.2))
    c.set(
        xlabel="Nominal station z (mm)",
        ylabel="Transverse position\nerror RMS (mm)",
        xticks=ZS[::2],
    )
    d.set(xlabel="Plane number", ylabel="68% containment (µm)", xticks=np.arange(2, 13, 2))
    n = len(next(iter(results.values()))["transverse_mm"])
    weights = _bootstrap(n, draws, seed)
    for i, (name, sample) in enumerate(results.items()):
        if len(sample["single_error_um"]) != n:
            raise ValueError("Use the same configuration order in both samples")
        _residual_panel(a, sample["included_um"], 60, name, COLORS[i])
        _residual_panel(b, sample["loo_um"], 80, name, COLORS[i])
        _station_rms(c, ZS[::2], sample["transverse_mm"], weights, name, i, paired_planes=True)
        center, se = _containment(sample["single_error_um"])
        d.errorbar(
            np.arange(1, 13),
            center,
            yerr=se,
            fmt=("o", "^")[i],
            capsize=2,
            ms=3,
            lw=0.9,
            color=COLORS[i],
            label=name,
        )
    for ax in (a, b):
        ax.set_ylim(bottom=0)
        for i, method in enumerate(results):
            handles = [
                Line2D([], [], color=COLORS[i], lw=1, label="Histogram"),
                Line2D([], [], color=COLORS[i], lw=1.3, ls="--", label="Gaussian fit"),
            ]
            legend = ax.legend(
                handles=handles,
                title=method,
                loc="lower center",
                bbox_to_anchor=(0.23 + 0.54 * i, 1.0),
                title_fontsize=7.5,
                fontsize=7.5,
                borderaxespad=0,
                labelspacing=0.25,
                frameon=False,
            )
            if i == 0:
                ax.add_artist(legend)
    for ax in (c, d):
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.0),
            ncol=2,
            fontsize=7.5,
            handlelength=1.7,
            borderaxespad=0,
            columnspacing=1.2,
            frameon=False,
        )
    return fig


def plot_gaps(errors_mm, *, draws=30000, seed=122117):
    """Plot station gap errors for up to three methods in matching case order."""
    if not 1 <= len(errors_mm) <= 3:
        raise ValueError("Supply one to three alignment methods")
    fig, ax = _axes(1, 1, (4.25, 2.9))
    weights = _bootstrap(len(next(iter(errors_mm.values()))), draws, seed)
    ax.set(xlabel="Station", ylabel="Station gap error RMS (mm)", xticks=np.arange(1, 7))
    for i, (name, values) in enumerate(errors_mm.items()):
        _station_rms(ax, np.arange(1, 7), values, weights, name, i)
    ax.margins(x=0.06, y=0.14)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8, frameon=False)
    return fig


def synthetic_figures():
    """Exercise the plotting functions with generated arrays only."""
    rng = np.random.default_rng(36)
    inputs, gaps = {}, {}
    for i, label in enumerate(("Method A", "Method B")):
        inputs[label] = dict(
            included_um=rng.normal(0, 42 + 5 * i, 25000),
            loo_um=rng.normal(0, 54 + 7 * i, 25000),
            transverse_mm=rng.normal(0, 1.5 + i, (16, 12)),
            single_error_um=rng.normal(0, 29 + 9 * i, (16, 160, 12)),
        )
        gaps[label] = rng.normal(0, 1.3 + i, (16, 6))
    return dict(mc=plot_mc(inputs), gaps=plot_gaps(gaps))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Directory for the synthetic PDF figures")
    args = parser.parse_args()
    for key, figure in synthetic_figures().items():
        if args.output is None:
            print(key, len(figure.axes), "panels")
        else:
            args.output.mkdir(exist_ok=True, parents=True)
            figure.savefig(args.output / f"synthetic_{key}.pdf")
