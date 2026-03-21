"""
Frequentist MSN and MIND network construction (baselines).

Provides standard (non-Bayesian) MSN and MIND construction for
comparison with BayesMorphNet's Bayesian approach. These produce
point-estimate adjacency matrices without uncertainty.

MSN: Pearson/Spearman correlation of z-scored morphometric profiles
     (Seidlitz et al., Neuron 2018)

MIND: KL divergence between vertex-level feature distributions
      (Sebenius et al., Nature Neuroscience 2023)
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats as sp_stats
from scipy.spatial.distance import cdist

from bayesmorphnet.features import ROIFeatureMatrix

logger = logging.getLogger(__name__)


def frequentist_msn(
    roi_features: ROIFeatureMatrix,
    method: str = "pearson",
    fisher_z: bool = True,
) -> np.ndarray:
    """
    Standard Morphometric Similarity Network (Seidlitz et al. 2018).

    Computes pairwise Pearson (or Spearman) correlation between the
    z-scored morphometric feature vectors of all ROI pairs.

    Parameters
    ----------
    roi_features : ROIFeatureMatrix
        Per-ROI feature matrix (should be z-normalized).
    method : 'pearson' or 'spearman'
    fisher_z : bool
        Apply Fisher z-transform (arctanh) to correlation values.

    Returns
    -------
    msn : np.ndarray, shape (n_rois, n_rois)
        Symmetric similarity matrix. Diagonal is zero.
    """
    R = roi_features.n_rois
    M = roi_features.matrix  # (R, F)

    msn = np.zeros((R, R), dtype=np.float64)

    for i in range(R):
        for j in range(i + 1, R):
            if method == "pearson":
                r, _ = sp_stats.pearsonr(M[i], M[j])
            elif method == "spearman":
                r, _ = sp_stats.spearmanr(M[i], M[j])
            else:
                raise ValueError(f"Unknown method: {method}")

            if fisher_z:
                r = np.arctanh(np.clip(r, -0.9999, 0.9999))

            msn[i, j] = r
            msn[j, i] = r

    np.fill_diagonal(msn, 0.0)
    return msn


def mind_network(
    vertex_features: Dict[int, np.ndarray],
    k: int = 5,
) -> np.ndarray:
    """
    MIND network (Sebenius et al., Nature Neuroscience 2023).

    Uses KL divergence between vertex-level feature distributions
    within each ROI, estimated via k-nearest-neighbor density.

    Parameters
    ----------
    vertex_features : dict[int, np.ndarray]
        ROI index → (n_vertices_in_roi, n_features) array of
        vertex-level feature values.
    k : int
        Number of nearest neighbors for KNN density estimation.

    Returns
    -------
    mind : np.ndarray, shape (n_rois, n_rois)
        Symmetric similarity matrix. MIND(a,b) = 1/(1 + D_KL(a,b)).
    """
    roi_indices = sorted(vertex_features.keys())
    R = len(roi_indices)
    mind = np.zeros((R, R), dtype=np.float64)

    for i_idx, roi_i in enumerate(roi_indices):
        for j_idx in range(i_idx + 1, R):
            roi_j = roi_indices[j_idx]
            X_i = vertex_features[roi_i]
            X_j = vertex_features[roi_j]

            # KNN-based KL divergence estimation (Pérez-Cruz 2008)
            dkl = _knn_kl_divergence(X_i, X_j, k=k)
            dkl_rev = _knn_kl_divergence(X_j, X_i, k=k)

            # Symmetrized KL (Jeffrey's divergence)
            sym_kl = (dkl + dkl_rev) / 2.0

            # MIND similarity: bounded [0, 1]
            similarity = 1.0 / (1.0 + max(sym_kl, 0.0))

            mind[i_idx, j_idx] = similarity
            mind[j_idx, i_idx] = similarity

    np.fill_diagonal(mind, 0.0)
    return mind


def _knn_kl_divergence(
    X: np.ndarray,
    Y: np.ndarray,
    k: int = 5,
) -> float:
    """
    KNN-based KL divergence estimator (Pérez-Cruz, 2008).

    Estimates D_KL(P || Q) where P is the distribution of X and
    Q is the distribution of Y, using k-th nearest neighbor distances.

    D_KL ≈ (d/n) Σ_i log(ρ_k(x_i, Y) / ν_k(x_i, X)) + log(m/(n-1))

    where ρ_k is the distance to the k-th nearest neighbor in Y,
    ν_k is the distance to the k-th nearest neighbor in X\{x_i},
    d is dimensionality, n = |X|, m = |Y|.
    """
    from sklearn.neighbors import NearestNeighbors

    n, d = X.shape
    m = Y.shape[0]

    if n < k + 1 or m < k:
        return 0.0

    # k-th NN distance in X (leave-one-out: k+1 neighbors, take k-th)
    nn_x = NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(X)
    dist_x, _ = nn_x.kneighbors(X)
    nu_k = dist_x[:, k]  # k-th NN in X (excluding self)

    # k-th NN distance in Y
    nn_y = NearestNeighbors(n_neighbors=k, metric="euclidean").fit(Y)
    dist_y, _ = nn_y.kneighbors(X)
    rho_k = dist_y[:, k - 1]  # k-th NN in Y

    # Avoid log(0)
    nu_k = np.maximum(nu_k, 1e-12)
    rho_k = np.maximum(rho_k, 1e-12)

    # KL divergence estimate
    dkl = (d / n) * np.sum(np.log(rho_k / nu_k)) + np.log(m / max(n - 1, 1))
    return max(float(dkl), 0.0)


def jensen_shannon_msn(
    roi_features: ROIFeatureMatrix,
    n_bins: int = 20,
) -> np.ndarray:
    """
    MSN using Jensen-Shannon divergence between feature distributions.

    JSD is symmetric and bounded [0, ln2], making it a natural
    alternative to Pearson correlation. Better reliability than
    KL divergence (Wang et al. 2021).
    """
    R = roi_features.n_rois
    F = roi_features.n_features
    M = roi_features.matrix

    jsn = np.zeros((R, R), dtype=np.float64)

    for i in range(R):
        for j in range(i + 1, R):
            # Discretize feature vectors into histograms
            jsd_total = 0.0
            for f in range(F):
                bins = np.linspace(
                    min(M[i, f], M[j, f]) - 0.1,
                    max(M[i, f], M[j, f]) + 0.1,
                    n_bins,
                )
                p = np.histogram(M[i, f:f+1], bins=bins, density=True)[0] + 1e-12
                q = np.histogram(M[j, f:f+1], bins=bins, density=True)[0] + 1e-12
                p /= p.sum()
                q /= q.sum()
                m = 0.5 * (p + q)
                jsd_total += 0.5 * (
                    np.sum(p * np.log(p / m)) + np.sum(q * np.log(q / m))
                )

            # Convert to similarity
            similarity = 1.0 / (1.0 + jsd_total / F)
            jsn[i, j] = similarity
            jsn[j, i] = similarity

    np.fill_diagonal(jsn, 0.0)
    return jsn
