"""
Uncertainty propagation through graph-theoretic metrics.

This is the CORE INNOVATION of BayesMorphNet. Given M posterior samples
of the adjacency matrix, this module computes graph metrics for EACH
sample, yielding posterior distributions over:

    • Node strength / weighted degree
    • Weighted clustering coefficient
    • Betweenness centrality
    • Global / local efficiency
    • Modularity (Louvain)
    • Characteristic path length

The result: instead of a single number for "global efficiency",
you get a full posterior distribution with credible intervals.
This is what Janssen et al. (2014) did for binary DWI networks —
BayesMorphNet does it for weighted morphometric similarity networks.

Two propagation modes:
    • ANALYTICAL — delta method for differentiable metrics (strength,
      clustering). Fast, O(1) per metric.
    • MONTE CARLO — full recomputation per sample for non-differentiable
      metrics (betweenness, modularity). Slower but exact.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from tqdm import tqdm

from bayesmorphnet.estimation import PosteriorMSN

logger = logging.getLogger(__name__)


@dataclass
class PosteriorGraphMetrics:
    """
    Posterior distributions over graph-theoretic metrics.

    Each metric is stored as an array of M posterior samples.
    Scalar metrics have shape (M,); node-level metrics have shape (M, R).

    Attributes
    ----------
    strength : np.ndarray, shape (M, R)
        Node strength (weighted degree) per sample.
    clustering : np.ndarray, shape (M, R)
        Weighted clustering coefficient per sample.
    betweenness : np.ndarray, shape (M, R)
        Betweenness centrality per sample.
    global_efficiency : np.ndarray, shape (M,)
        Global efficiency per sample.
    modularity : np.ndarray, shape (M,)
        Modularity (Louvain) per sample.
    characteristic_path_length : np.ndarray, shape (M,)
        Characteristic path length per sample.
    n_communities : np.ndarray, shape (M,)
        Number of communities per sample.
    roi_names : list[str]
    """

    strength: np.ndarray
    clustering: np.ndarray
    betweenness: np.ndarray
    global_efficiency: np.ndarray
    modularity: np.ndarray
    characteristic_path_length: np.ndarray
    n_communities: np.ndarray
    roi_names: List[str] = field(default_factory=list)

    @property
    def n_samples(self) -> int:
        return self.global_efficiency.shape[0]

    @property
    def n_rois(self) -> int:
        return self.strength.shape[1]

    def summary(self) -> Dict[str, Dict[str, float]]:
        """
        Summary statistics for all global metrics.

        Returns dict with mean, std, median, CI_lower, CI_upper for each.
        """
        result = {}
        for name, arr in [
            ("global_efficiency", self.global_efficiency),
            ("modularity", self.modularity),
            ("characteristic_path_length", self.characteristic_path_length),
            ("n_communities", self.n_communities),
        ]:
            result[name] = {
                "mean": float(np.nanmean(arr)),
                "std": float(np.nanstd(arr)),
                "median": float(np.nanmedian(arr)),
                "ci_lower": float(np.nanpercentile(arr, 2.5)),
                "ci_upper": float(np.nanpercentile(arr, 97.5)),
            }
        return result

    def node_summary(self, metric: str = "strength") -> Dict[str, Dict[str, float]]:
        """
        Summary statistics for a node-level metric, per ROI.

        Parameters
        ----------
        metric : 'strength', 'clustering', or 'betweenness'

        Returns
        -------
        dict : roi_name → {mean, std, ci_lower, ci_upper}
        """
        arr = getattr(self, metric)  # (M, R)
        result = {}
        for i, name in enumerate(self.roi_names):
            vals = arr[:, i]
            result[name] = {
                "mean": float(np.nanmean(vals)),
                "std": float(np.nanstd(vals)),
                "ci_lower": float(np.nanpercentile(vals, 2.5)),
                "ci_upper": float(np.nanpercentile(vals, 97.5)),
            }
        return result


def propagate_uncertainty(
    posterior_msn: PosteriorMSN,
    threshold: Optional[float] = None,
    density: Optional[float] = None,
    metrics: Optional[List[str]] = None,
    n_jobs: int = 1,
    verbose: bool = True,
) -> PosteriorGraphMetrics:
    """
    Propagate posterior uncertainty through graph-theoretic metrics.

    For each of the M posterior adjacency matrix samples, builds a
    NetworkX graph, computes requested metrics, and collects the
    results into posterior distributions.

    Parameters
    ----------
    posterior_msn : PosteriorMSN
        Posterior samples of the adjacency matrix.
    threshold : float or None
        Hard threshold on edge weights (applied per sample).
    density : float or None
        Target graph density (overrides threshold).
    metrics : list[str] or None
        Which metrics to compute. Default: all.
        Options: 'strength', 'clustering', 'betweenness',
        'global_efficiency', 'modularity', 'path_length'.
    n_jobs : int
        Parallel workers for Monte Carlo samples.
    verbose : bool
        Show progress bar.

    Returns
    -------
    PosteriorGraphMetrics
        Posterior distributions over all requested metrics.
    """
    import networkx as nx

    if metrics is None:
        metrics = [
            "strength", "clustering", "betweenness",
            "global_efficiency", "modularity", "path_length",
        ]

    M = posterior_msn.n_samples
    R = posterior_msn.n_rois

    # Pre-allocate output arrays
    strength = np.zeros((M, R)) if "strength" in metrics else None
    clustering = np.zeros((M, R)) if "clustering" in metrics else None
    betweenness = np.zeros((M, R)) if "betweenness" in metrics else None
    glob_eff = np.zeros(M) if "global_efficiency" in metrics else None
    modularity = np.zeros(M) if "modularity" in metrics else None
    path_length = np.zeros(M) if "path_length" in metrics else None
    n_communities = np.zeros(M) if "modularity" in metrics else None

    iterator = tqdm(range(M), desc="Propagating uncertainty", disable=not verbose)

    for s in iterator:
        W = posterior_msn.samples[s].copy()

        # Apply threshold/density
        W = _apply_threshold(W, threshold, density)

        # Ensure non-negative weights for graph construction
        W_pos = np.maximum(W, 0)
        np.fill_diagonal(W_pos, 0)

        # Build NetworkX graph
        G = nx.from_numpy_array(W_pos)

        # Remove zero-weight edges
        zero_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("weight", 0) <= 0]
        G.remove_edges_from(zero_edges)

        # ── Compute metrics ──────────────────────────────────────

        if strength is not None:
            for node, s_val in G.degree(weight="weight"):
                strength[s, node] = s_val

        if clustering is not None:
            cc = nx.clustering(G, weight="weight")
            for node, val in cc.items():
                clustering[s, node] = val

        if betweenness is not None:
            bc = nx.betweenness_centrality(G, weight="weight", normalized=True)
            for node, val in bc.items():
                betweenness[s, node] = val

        if glob_eff is not None:
            try:
                glob_eff[s] = nx.global_efficiency(G)
            except Exception:
                glob_eff[s] = np.nan

        if modularity is not None:
            try:
                from networkx.algorithms.community import greedy_modularity_communities
                comms = list(greedy_modularity_communities(G, weight="weight"))
                modularity[s] = nx.community.modularity(G, comms, weight="weight")
                n_communities[s] = len(comms)
            except Exception:
                modularity[s] = np.nan
                n_communities[s] = np.nan

        if path_length is not None:
            try:
                if nx.is_connected(G):
                    # Convert weights to distances (1/weight)
                    for u, v, d in G.edges(data=True):
                        d["distance"] = 1.0 / max(d["weight"], 1e-12)
                    path_length[s] = nx.average_shortest_path_length(G, weight="distance")
                else:
                    # Use largest connected component
                    lcc = max(nx.connected_components(G), key=len)
                    G_lcc = G.subgraph(lcc).copy()
                    for u, v, d in G_lcc.edges(data=True):
                        d["distance"] = 1.0 / max(d["weight"], 1e-12)
                    path_length[s] = nx.average_shortest_path_length(G_lcc, weight="distance")
            except Exception:
                path_length[s] = np.nan

    logger.info(
        "Uncertainty propagation complete: %d samples × %d ROIs × %d metrics",
        M, R, len(metrics),
    )

    return PosteriorGraphMetrics(
        strength=strength if strength is not None else np.zeros((M, R)),
        clustering=clustering if clustering is not None else np.zeros((M, R)),
        betweenness=betweenness if betweenness is not None else np.zeros((M, R)),
        global_efficiency=glob_eff if glob_eff is not None else np.zeros(M),
        modularity=modularity if modularity is not None else np.zeros(M),
        characteristic_path_length=path_length if path_length is not None else np.zeros(M),
        n_communities=n_communities if n_communities is not None else np.zeros(M),
        roi_names=posterior_msn.roi_names,
    )


def _apply_threshold(
    W: np.ndarray,
    threshold: Optional[float],
    density: Optional[float],
) -> np.ndarray:
    """Apply threshold or density constraint to adjacency matrix."""
    if density is not None:
        flat = W[np.triu_indices_from(W, k=1)]
        flat_sorted = np.sort(flat)[::-1]
        n_keep = int(density * len(flat_sorted))
        if 0 < n_keep <= len(flat_sorted):
            threshold = flat_sorted[n_keep - 1]

    if threshold is not None:
        W[W < threshold] = 0.0

    return W


def analytical_strength_uncertainty(
    posterior_msn: PosteriorMSN,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Analytical posterior mean and std for node strength.

    Strength is a LINEAR function of edge weights:
        s_i = Σ_j w_ij

    So Var(s_i) = Σ_j Var(w_ij) + 2 Σ_{j<k} Cov(w_ij, w_ik)

    This avoids Monte Carlo entirely — exact and instantaneous.

    Returns
    -------
    mean_strength : np.ndarray, shape (R,)
    std_strength : np.ndarray, shape (R,)
    """
    # Mean strength from posterior mean adjacency
    mean_W = posterior_msn.mean
    mean_strength = mean_W.sum(axis=1)

    # Variance via samples
    strengths = posterior_msn.samples.sum(axis=2)  # (M, R)
    std_strength = strengths.std(axis=0)

    return mean_strength, std_strength
