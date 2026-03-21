"""
Information-theoretic measures on brain graphs.

Provides graph entropy, spectral measures, and the novel "graph surprise"
score — the negative log-probability of an individual's brain graph
under a normative posterior model.

Von Neumann entropy of the graph Laplacian quantifies how "random"
or "ordered" a network's topology is. Graph surprise combines this
with Bayesian uncertainty to detect patients whose entire network
architecture deviates from the norm.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import linalg

from bayesmorphnet.estimation import PosteriorMSN

logger = logging.getLogger(__name__)


def von_neumann_entropy(
    adjacency: np.ndarray,
    normalised: bool = True,
) -> float:
    """
    Von Neumann entropy of the graph Laplacian.

    H_VN(G) = −Σ_i (λ_i / vol(G)) · log(λ_i / vol(G))

    where λ_i are eigenvalues of the combinatorial Laplacian L = D − W,
    and vol(G) = Σ_i d_i = trace(D) is the graph volume.

    High entropy → random, disordered network.
    Low entropy  → regular, structured network (star, ring, etc.).

    Parameters
    ----------
    adjacency : np.ndarray, shape (R, R)
        Weighted adjacency matrix (non-negative, symmetric).
    normalised : bool
        If True, normalise eigenvalues by graph volume.

    Returns
    -------
    entropy : float
    """
    W = np.maximum(adjacency, 0)
    np.fill_diagonal(W, 0)

    D = np.diag(W.sum(axis=1))
    L = D - W

    eigvals = np.real(linalg.eigvalsh(L))
    eigvals = np.maximum(eigvals, 0)  # numerical cleanup

    if normalised:
        vol = eigvals.sum()
        if vol < 1e-12:
            return 0.0
        p = eigvals / vol
    else:
        p = eigvals

    # Shannon entropy: −Σ p_i log(p_i)
    p = p[p > 1e-16]
    return float(-np.sum(p * np.log(p)))


def spectral_density(
    adjacency: np.ndarray,
    n_bins: int = 100,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Spectral density of the normalised Laplacian.

    The spectral density ρ(λ) is the eigenvalue distribution of
    L_norm = D^{-1/2} L D^{-1/2}, discretised into a histogram.

    Useful for comparing graph structure across subjects: similar
    graphs have similar spectral densities.

    Returns
    -------
    bin_centers : np.ndarray, shape (n_bins,)
    density : np.ndarray, shape (n_bins,)
    """
    W = np.maximum(adjacency, 0)
    np.fill_diagonal(W, 0)

    d = W.sum(axis=1)
    d_inv_sqrt = np.zeros_like(d)
    mask = d > 1e-12
    d_inv_sqrt[mask] = 1.0 / np.sqrt(d[mask])
    D_inv_sqrt = np.diag(d_inv_sqrt)

    L = np.diag(d) - W
    L_norm = D_inv_sqrt @ L @ D_inv_sqrt

    eigvals = np.real(linalg.eigvalsh(L_norm))
    eigvals = np.clip(eigvals, 0, 2)  # normalised Laplacian eigenvalues ∈ [0, 2]

    hist, bin_edges = np.histogram(eigvals, bins=n_bins, range=(0, 2), density=True)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    return bin_centers, hist


def posterior_entropy_distribution(
    posterior_msn: PosteriorMSN,
) -> np.ndarray:
    """
    Compute von Neumann entropy for each posterior graph sample.

    Returns a distribution of graph complexity values, enabling
    statements like "with 95% probability, this patient's network
    entropy is between X and Y."

    Returns
    -------
    entropies : np.ndarray, shape (M,)
    """
    M = posterior_msn.n_samples
    entropies = np.zeros(M, dtype=np.float64)

    for s in range(M):
        entropies[s] = von_neumann_entropy(posterior_msn.samples[s])

    return entropies


def graph_surprise(
    patient_msn: PosteriorMSN,
    normative_msns: List[PosteriorMSN],
    method: str = "spectral_kl",
) -> Dict[str, float]:
    """
    Graph surprise: how unexpected is this patient's network?

    Computes the anomaly score of a patient's brain graph relative
    to a normative distribution of brain graphs. Higher surprise
    means more topologically abnormal.

    Three methods:

    1. **entropy_z**: z-score of the patient's von Neumann entropy
       relative to the normative entropy distribution.

    2. **spectral_kl**: KL divergence between the patient's spectral
       density and the mean normative spectral density.

    3. **frobenius**: Frobenius distance between the patient's posterior
       mean MSN and the normative group mean MSN, normalised by the
       normative between-subject variability.

    Parameters
    ----------
    patient_msn : PosteriorMSN
        Patient's posterior MSN.
    normative_msns : list[PosteriorMSN]
        Normative cohort posterior MSNs.
    method : str
        'entropy_z', 'spectral_kl', or 'frobenius'.

    Returns
    -------
    scores : dict with 'surprise', 'z_score', 'p_value'.
    """
    from scipy import stats as sp_stats

    if method == "entropy_z":
        # Patient's entropy distribution
        pat_entropy = posterior_entropy_distribution(patient_msn)
        pat_mean_entropy = pat_entropy.mean()

        # Normative entropy distribution
        norm_entropies = np.array([
            posterior_entropy_distribution(n).mean() for n in normative_msns
        ])

        z = (pat_mean_entropy - norm_entropies.mean()) / max(norm_entropies.std(), 1e-12)
        p = 2 * sp_stats.norm.sf(abs(z))

        return {
            "surprise": float(pat_mean_entropy),
            "z_score": float(z),
            "p_value": float(p),
            "patient_entropy": float(pat_mean_entropy),
            "normative_entropy_mean": float(norm_entropies.mean()),
            "normative_entropy_std": float(norm_entropies.std()),
        }

    elif method == "spectral_kl":
        # Patient spectral density
        _, pat_spec = spectral_density(patient_msn.mean)
        pat_spec = pat_spec / (pat_spec.sum() + 1e-12)

        # Mean normative spectral density
        norm_specs = []
        for n in normative_msns:
            _, spec = spectral_density(n.mean)
            spec = spec / (spec.sum() + 1e-12)
            norm_specs.append(spec)
        norm_mean_spec = np.mean(norm_specs, axis=0)
        norm_mean_spec = norm_mean_spec / (norm_mean_spec.sum() + 1e-12)

        # KL divergence
        eps = 1e-12
        kl = np.sum(pat_spec * np.log((pat_spec + eps) / (norm_mean_spec + eps)))

        # Compare against normative KL distribution
        norm_kls = []
        for spec in norm_specs:
            kl_ctrl = np.sum(spec * np.log((spec + eps) / (norm_mean_spec + eps)))
            norm_kls.append(kl_ctrl)
        norm_kls = np.array(norm_kls)

        z = (kl - norm_kls.mean()) / max(norm_kls.std(), 1e-12)
        p = 2 * sp_stats.norm.sf(abs(z))

        return {
            "surprise": float(kl),
            "z_score": float(z),
            "p_value": float(p),
        }

    elif method == "frobenius":
        # Patient mean MSN
        pat_mean = patient_msn.mean

        # Normative mean MSN and variability
        norm_means = np.stack([n.mean for n in normative_msns])
        group_mean = norm_means.mean(axis=0)

        # Per-edge std across normative subjects
        edge_std = norm_means.std(axis=0)
        edge_std[edge_std < 1e-12] = 1e-12

        # Frobenius-like distance normalised by per-edge variability
        diff = pat_mean - group_mean
        norm_diff = diff / edge_std
        surprise = float(np.sqrt(np.mean(norm_diff ** 2)))

        # Compare against leave-one-out normative
        norm_surprises = []
        for i, n in enumerate(normative_msns):
            others = [normative_msns[j] for j in range(len(normative_msns)) if j != i]
            loo_mean = np.stack([o.mean for o in others]).mean(axis=0)
            loo_std = np.stack([o.mean for o in others]).std(axis=0)
            loo_std[loo_std < 1e-12] = 1e-12
            d = (n.mean - loo_mean) / loo_std
            norm_surprises.append(float(np.sqrt(np.mean(d ** 2))))
        norm_surprises = np.array(norm_surprises)

        z = (surprise - norm_surprises.mean()) / max(norm_surprises.std(), 1e-12)
        p = 2 * sp_stats.norm.sf(abs(z))

        return {
            "surprise": surprise,
            "z_score": float(z),
            "p_value": float(p),
        }

    else:
        raise ValueError(f"Unknown method: {method}")


def edge_kl_divergence(
    patient_msn: PosteriorMSN,
    normative_msns: List[PosteriorMSN],
) -> np.ndarray:
    """
    Per-edge KL divergence: which edges are most anomalous?

    For each edge (i,j), computes the KL divergence between the
    patient's posterior edge-weight distribution and the normative
    group distribution.

    Returns
    -------
    edge_kl : np.ndarray, shape (R, R)
        KL divergence per edge. High values = anomalous edges.
    """
    R = patient_msn.n_rois

    # Patient posterior edge distributions
    pat_samples = patient_msn.samples  # (M, R, R)

    # Normative: pool all posterior mean MSNs
    norm_means = np.stack([n.mean for n in normative_msns])  # (N, R, R)

    edge_kl = np.zeros((R, R), dtype=np.float64)

    for i in range(R):
        for j in range(i + 1, R):
            # Patient distribution for edge (i,j)
            pat_vals = pat_samples[:, i, j]
            pat_mu = pat_vals.mean()
            pat_var = pat_vals.var() + 1e-12

            # Normative distribution for edge (i,j)
            norm_vals = norm_means[:, i, j]
            norm_mu = norm_vals.mean()
            norm_var = norm_vals.var() + 1e-12

            # Gaussian KL: D_KL(P || Q)
            kl = (
                np.log(norm_var / pat_var)
                + (pat_var + (pat_mu - norm_mu) ** 2) / (2 * norm_var)
                - 0.5
            )
            edge_kl[i, j] = max(float(kl), 0)
            edge_kl[j, i] = edge_kl[i, j]

    return edge_kl
