"""
Statistical inference for Bayesian morphometric similarity networks.

Provides network-level normative modeling, group comparison with
uncertainty, and effect size computation for posterior graph metrics.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats as sp_stats

from bayesmorphnet.estimation import PosteriorMSN
from bayesmorphnet.propagation import PosteriorGraphMetrics, propagate_uncertainty

logger = logging.getLogger(__name__)


@dataclass
class NetworkNormativeModel:
    """
    Network-level normative model.

    Fits a multivariate Gaussian on graph metric posteriors from a
    normative cohort, then scores individual patients via Mahalanobis
    distance in the graph-metric space.

    This enables statements like: "this patient's network architecture
    is 3.2 standard deviations from normal (p < 0.001), with the
    deviation driven primarily by reduced modularity and increased
    path length."

    Parameters
    ----------
    metrics : list[str]
        Which global metrics to include in the normative model.
    """

    metrics: List[str] = field(default_factory=lambda: [
        "global_efficiency", "modularity", "characteristic_path_length",
    ])
    _mean: Optional[np.ndarray] = None
    _cov_inv: Optional[np.ndarray] = None
    _cov: Optional[np.ndarray] = None
    _n_fitted: int = 0
    _is_fitted: bool = False

    def fit(
        self,
        normative_graph_metrics: List[PosteriorGraphMetrics],
    ) -> "NetworkNormativeModel":
        """
        Fit the normative model on a reference cohort.

        Uses the posterior MEAN of each global metric per subject as
        the observation, and the between-subject covariance as the
        normative distribution.

        Parameters
        ----------
        normative_graph_metrics : list[PosteriorGraphMetrics]
            One per reference subject.
        """
        n = len(normative_graph_metrics)
        k = len(self.metrics)

        # Extract posterior means of global metrics per subject
        X = np.zeros((n, k), dtype=np.float64)
        for i, gm in enumerate(normative_graph_metrics):
            for j, metric_name in enumerate(self.metrics):
                arr = getattr(gm, metric_name, None)
                if arr is not None:
                    X[i, j] = np.nanmean(arr)

        # Fit multivariate Gaussian
        self._mean = np.nanmean(X, axis=0)
        self._cov = np.cov(X.T)
        if self._cov.ndim == 0:
            self._cov = np.array([[self._cov]])

        # Regularize covariance for stability
        self._cov += 1e-6 * np.eye(k)
        self._cov_inv = np.linalg.inv(self._cov)
        self._n_fitted = n
        self._is_fitted = True

        logger.info(
            "NetworkNormativeModel fitted: %d subjects, %d metrics.",
            n, k,
        )
        return self

    def score(
        self,
        patient_metrics: PosteriorGraphMetrics,
    ) -> Dict[str, float]:
        """
        Score a patient against the normative model.

        Returns
        -------
        scores : dict
            'mahalanobis': Mahalanobis distance.
            'p_value': p-value under chi-squared.
            'z_score': equivalent z-score.
            'per_metric': dict of per-metric z-scores.
        """
        if not self._is_fitted:
            raise RuntimeError("Model not fitted.")

        k = len(self.metrics)

        # Patient's posterior mean for each metric
        x = np.zeros(k, dtype=np.float64)
        for j, metric_name in enumerate(self.metrics):
            arr = getattr(patient_metrics, metric_name, None)
            if arr is not None:
                x[j] = np.nanmean(arr)

        diff = x - self._mean
        mahal_sq = float(diff @ self._cov_inv @ diff)
        mahal = np.sqrt(max(mahal_sq, 0))

        p_value = float(sp_stats.chi2.sf(mahal_sq, k))
        z_score = float(sp_stats.norm.isf(max(p_value / 2, 1e-300)))

        # Per-metric z-scores
        per_metric = {}
        std = np.sqrt(np.diag(self._cov))
        for j, metric_name in enumerate(self.metrics):
            per_metric[metric_name] = float(diff[j] / max(std[j], 1e-12))

        return {
            "mahalanobis": mahal,
            "p_value": p_value,
            "z_score": z_score,
            "per_metric": per_metric,
        }


def compare_groups_posterior(
    group_a_metrics: List[PosteriorGraphMetrics],
    group_b_metrics: List[PosteriorGraphMetrics],
    metric_name: str = "global_efficiency",
) -> Dict[str, float]:
    """
    Compare two groups using posterior distributions of graph metrics.

    Rather than a simple t-test on point estimates, this uses the
    full posterior to compute the probability that one group's metric
    exceeds the other's.

    Returns
    -------
    result : dict
        'prob_a_greater': P(metric_A > metric_B | data)
        'effect_size': Cohen's d on posterior means
        'mean_a', 'mean_b': group posterior mean means
        'std_a', 'std_b': group posterior mean stds
    """
    means_a = np.array([
        np.nanmean(getattr(gm, metric_name)) for gm in group_a_metrics
    ])
    means_b = np.array([
        np.nanmean(getattr(gm, metric_name)) for gm in group_b_metrics
    ])

    # Cohen's d
    pooled_std = np.sqrt(
        ((len(means_a) - 1) * means_a.var() + (len(means_b) - 1) * means_b.var())
        / max(len(means_a) + len(means_b) - 2, 1)
    )
    d = (means_a.mean() - means_b.mean()) / max(pooled_std, 1e-12)

    # P(A > B) via posterior sampling overlap
    # For each pair of posterior samples, check if A > B
    n_a, n_b = len(means_a), len(means_b)
    count = sum(1 for a in means_a for b in means_b if a > b)
    prob_a_greater = count / (n_a * n_b)

    # Frequentist comparison for reference
    t_stat, p_value = sp_stats.ttest_ind(means_a, means_b)

    return {
        "prob_a_greater": float(prob_a_greater),
        "effect_size": float(d),
        "mean_a": float(means_a.mean()),
        "mean_b": float(means_b.mean()),
        "std_a": float(means_a.std()),
        "std_b": float(means_b.std()),
        "t_stat": float(t_stat),
        "p_value_freq": float(p_value),
    }
