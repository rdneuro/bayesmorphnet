"""
Visualization of Bayesian morphometric similarity networks.

Publication-quality plots for posterior adjacency matrices, credible
intervals, graph metric distributions, and anomaly profiles.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from bayesmorphnet.estimation import PosteriorMSN
from bayesmorphnet.propagation import PosteriorGraphMetrics

logger = logging.getLogger(__name__)


def plot_posterior_msn(
    posterior: PosteriorMSN,
    title: str = "Posterior MSN",
    output_path: Optional[Union[str, Path]] = None,
    figsize: Tuple[float, float] = (16, 5),
) -> Figure:
    """
    Three-panel plot: posterior mean, posterior std, significant edges.
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)

    # Panel 1: Posterior mean
    im0 = axes[0].imshow(posterior.mean, cmap="RdBu_r", vmin=-1, vmax=1)
    axes[0].set_title("Posterior Mean", fontsize=11)
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    # Panel 2: Posterior std (uncertainty per edge)
    im1 = axes[1].imshow(posterior.std, cmap="YlOrRd", vmin=0)
    axes[1].set_title("Posterior Std (uncertainty)", fontsize=11)
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    # Panel 3: Significant edges (95% CI excludes zero)
    sig = posterior.significant_edges(alpha=0.05, rope=0.0).astype(float)
    im2 = axes[2].imshow(sig * posterior.mean, cmap="RdBu_r", vmin=-1, vmax=1)
    n_sig = int(sig.sum()) // 2  # undirected
    axes[2].set_title(f"Significant edges ({n_sig})", fontsize=11)
    plt.colorbar(im2, ax=axes[2], fraction=0.046)

    for ax in axes:
        ax.set_xlabel("ROI")
        ax.set_ylabel("ROI")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()

    if output_path:
        fig.savefig(str(output_path), dpi=300, bbox_inches="tight")
    return fig


def plot_edge_posterior(
    posterior: PosteriorMSN,
    roi_i: int,
    roi_j: int,
    ax: Optional[plt.Axes] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """
    Posterior distribution of a single edge weight with HDI.
    """
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(6, 4))
    else:
        fig = ax.figure

    samples = posterior.samples[:, roi_i, roi_j]
    ax.hist(samples, bins=50, density=True, alpha=0.6, color="#2196F3", edgecolor="white")

    # HDI
    hdi_lo = np.percentile(samples, 2.5)
    hdi_hi = np.percentile(samples, 97.5)
    ax.axvline(hdi_lo, color="#F44336", linestyle="--", label=f"95% HDI [{hdi_lo:.3f}, {hdi_hi:.3f}]")
    ax.axvline(hdi_hi, color="#F44336", linestyle="--")
    ax.axvline(0, color="black", linewidth=0.8, linestyle=":", alpha=0.5)
    ax.axvline(samples.mean(), color="#4CAF50", linewidth=2, label=f"Mean = {samples.mean():.3f}")

    name_i = posterior.roi_names[roi_i] if roi_i < len(posterior.roi_names) else str(roi_i)
    name_j = posterior.roi_names[roi_j] if roi_j < len(posterior.roi_names) else str(roi_j)
    ax.set_title(f"Edge: {name_i} ↔ {name_j}", fontsize=11)
    ax.set_xlabel("Edge weight")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8)

    if output_path:
        fig.savefig(str(output_path), dpi=300, bbox_inches="tight")
    return fig


def plot_metric_posteriors(
    metrics: PosteriorGraphMetrics,
    title: str = "Posterior Graph Metrics",
    output_path: Optional[Union[str, Path]] = None,
    figsize: Tuple[float, float] = (14, 4),
) -> Figure:
    """
    Posterior distributions of global graph metrics (efficiency, modularity, path length).
    """
    global_metrics = {
        "Global Efficiency": metrics.global_efficiency,
        "Modularity": metrics.modularity,
        "Path Length": metrics.characteristic_path_length,
    }

    fig, axes = plt.subplots(1, len(global_metrics), figsize=figsize)
    colors = ["#2196F3", "#4CAF50", "#FF9800"]

    for ax, (name, vals), color in zip(axes, global_metrics.items(), colors):
        valid = vals[np.isfinite(vals)]
        if len(valid) == 0:
            ax.text(0.5, 0.5, "No valid samples", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(name)
            continue

        ax.hist(valid, bins=40, density=True, alpha=0.6, color=color, edgecolor="white")
        mu = valid.mean()
        ci_lo, ci_hi = np.percentile(valid, [2.5, 97.5])
        ax.axvline(mu, color="black", linewidth=2, label=f"μ = {mu:.3f}")
        ax.axvspan(ci_lo, ci_hi, alpha=0.15, color=color, label=f"95% CI [{ci_lo:.3f}, {ci_hi:.3f}]")
        ax.set_title(name, fontsize=11)
        ax.set_xlabel("Value")
        ax.legend(fontsize=7)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()

    if output_path:
        fig.savefig(str(output_path), dpi=300, bbox_inches="tight")
    return fig


def plot_node_strength_uncertainty(
    metrics: PosteriorGraphMetrics,
    top_n: int = 15,
    title: str = "Node Strength with Uncertainty",
    output_path: Optional[Union[str, Path]] = None,
    figsize: Tuple[float, float] = (10, 6),
) -> Figure:
    """
    Horizontal bar chart of node strength with 95% credible intervals.
    """
    fig, ax = plt.subplots(1, 1, figsize=figsize)

    strengths = metrics.strength  # (M, R)
    means = strengths.mean(axis=0)
    ci_lo = np.percentile(strengths, 2.5, axis=0)
    ci_hi = np.percentile(strengths, 97.5, axis=0)

    # Sort by mean strength
    order = np.argsort(means)[::-1][:top_n]
    names = [metrics.roi_names[i] if i < len(metrics.roi_names) else f"ROI_{i}" for i in order]

    y_pos = np.arange(len(order))
    ax.barh(y_pos, means[order], xerr=[means[order] - ci_lo[order], ci_hi[order] - means[order]],
            color="#2196F3", alpha=0.7, capsize=3, ecolor="#666")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Node Strength (mean ± 95% CI)")
    ax.set_title(title, fontsize=12)
    ax.grid(True, axis="x", alpha=0.2)

    if output_path:
        fig.savefig(str(output_path), dpi=300, bbox_inches="tight")
    return fig
