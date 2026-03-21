"""
Tests for BayesMorphNet core modules.

Uses synthetic ROI feature matrices to validate MSN construction,
Bayesian estimation (NIW — no PyMC needed), uncertainty propagation,
and graph entropy computations.
"""

import numpy as np
import pytest


@pytest.fixture
def synthetic_features():
    """Create a synthetic ROI feature matrix (10 ROIs × 5 features)."""
    from bayesmorphnet.features import ROIFeatureMatrix
    rng = np.random.RandomState(42)
    matrix = rng.randn(10, 5) * 0.5 + 2.0
    return ROIFeatureMatrix(
        matrix=matrix,
        roi_names=[f"ROI_{i}" for i in range(10)],
        feature_names=["thickness", "curv", "sulc", "area", "volume"],
        subject_id="sub-test",
        hemi="lh",
    )


@pytest.fixture
def synthetic_cohort():
    """Create features for 5 synthetic subjects."""
    from bayesmorphnet.features import ROIFeatureMatrix
    rng = np.random.RandomState(42)
    results = []
    for s in range(5):
        matrix = rng.randn(10, 5) * 0.5 + 2.0
        results.append(ROIFeatureMatrix(
            matrix=matrix,
            roi_names=[f"ROI_{i}" for i in range(10)],
            feature_names=["thickness", "curv", "sulc", "area", "volume"],
            subject_id=f"sub-{s:03d}",
        ))
    return results


class TestFeatures:
    def test_roi_feature_matrix(self, synthetic_features):
        assert synthetic_features.n_rois == 10
        assert synthetic_features.n_features == 5

    def test_z_normalize(self, synthetic_features):
        normed = synthetic_features.z_normalize()
        assert normed.matrix.shape == (10, 5)
        np.testing.assert_allclose(normed.matrix.mean(axis=0), 0, atol=1e-10)
        np.testing.assert_allclose(normed.matrix.std(axis=0), 1, atol=1e-10)

    def test_get_roi_profile(self, synthetic_features):
        profile = synthetic_features.get_roi_profile(0)
        assert profile.shape == (5,)


class TestFrequentistMSN:
    def test_pearson_msn(self, synthetic_features):
        from bayesmorphnet.networks import frequentist_msn
        normed = synthetic_features.z_normalize()
        msn = frequentist_msn(normed, method="pearson", fisher_z=True)
        assert msn.shape == (10, 10)
        np.testing.assert_allclose(msn, msn.T, atol=1e-10)
        np.testing.assert_allclose(np.diag(msn), 0, atol=1e-10)

    def test_spearman_msn(self, synthetic_features):
        from bayesmorphnet.networks import frequentist_msn
        normed = synthetic_features.z_normalize()
        msn = frequentist_msn(normed, method="spearman")
        assert msn.shape == (10, 10)


class TestBayesianEstimation:
    def test_niw_estimation(self, synthetic_features):
        from bayesmorphnet.estimation import BayesianMSN
        normed = synthetic_features.z_normalize()
        estimator = BayesianMSN(method="niw", n_samples=100, seed=42)
        posterior = estimator.fit(normed)

        assert posterior.samples.shape == (100, 10, 10)
        assert posterior.n_samples == 100
        assert posterior.n_rois == 10

    def test_posterior_mean(self, synthetic_features):
        from bayesmorphnet.estimation import BayesianMSN
        normed = synthetic_features.z_normalize()
        estimator = BayesianMSN(method="niw", n_samples=200, seed=42)
        posterior = estimator.fit(normed)

        mean_msn = posterior.mean
        assert mean_msn.shape == (10, 10)
        np.testing.assert_allclose(mean_msn, mean_msn.T, atol=1e-6)

    def test_credible_interval(self, synthetic_features):
        from bayesmorphnet.estimation import BayesianMSN
        normed = synthetic_features.z_normalize()
        estimator = BayesianMSN(method="niw", n_samples=200)
        posterior = estimator.fit(normed)

        lower, upper = posterior.credible_interval(alpha=0.05)
        assert lower.shape == (10, 10)
        assert upper.shape == (10, 10)
        assert np.all(lower <= upper)

    def test_edge_probability(self, synthetic_features):
        from bayesmorphnet.estimation import BayesianMSN
        normed = synthetic_features.z_normalize()
        estimator = BayesianMSN(method="niw", n_samples=200)
        posterior = estimator.fit(normed)

        prob = posterior.edge_probability(threshold=0.0)
        assert prob.shape == (10, 10)
        assert np.all(prob >= 0) and np.all(prob <= 1)

    def test_significant_edges(self, synthetic_features):
        from bayesmorphnet.estimation import BayesianMSN
        normed = synthetic_features.z_normalize()
        estimator = BayesianMSN(method="niw", n_samples=200)
        posterior = estimator.fit(normed)

        sig = posterior.significant_edges(alpha=0.05, rope=0.1)
        assert sig.shape == (10, 10)
        assert sig.dtype == bool


class TestPropagation:
    def test_propagate_uncertainty(self, synthetic_features):
        from bayesmorphnet.estimation import BayesianMSN
        from bayesmorphnet.propagation import propagate_uncertainty

        normed = synthetic_features.z_normalize()
        estimator = BayesianMSN(method="niw", n_samples=20)
        posterior = estimator.fit(normed)

        metrics = propagate_uncertainty(
            posterior,
            density=0.3,
            metrics=["strength", "clustering", "global_efficiency", "modularity"],
            verbose=False,
        )

        assert metrics.strength.shape == (20, 10)
        assert metrics.clustering.shape == (20, 10)
        assert metrics.global_efficiency.shape == (20,)
        assert metrics.modularity.shape == (20,)

    def test_summary(self, synthetic_features):
        from bayesmorphnet.estimation import BayesianMSN
        from bayesmorphnet.propagation import propagate_uncertainty

        normed = synthetic_features.z_normalize()
        posterior = BayesianMSN(method="niw", n_samples=20).fit(normed)
        metrics = propagate_uncertainty(posterior, density=0.3, verbose=False)

        summary = metrics.summary()
        assert "global_efficiency" in summary
        assert "mean" in summary["global_efficiency"]
        assert "ci_lower" in summary["global_efficiency"]

    def test_analytical_strength(self, synthetic_features):
        from bayesmorphnet.estimation import BayesianMSN
        from bayesmorphnet.propagation import analytical_strength_uncertainty

        normed = synthetic_features.z_normalize()
        posterior = BayesianMSN(method="niw", n_samples=100).fit(normed)

        mean_s, std_s = analytical_strength_uncertainty(posterior)
        assert mean_s.shape == (10,)
        assert std_s.shape == (10,)
        assert np.all(std_s >= 0)


class TestEntropy:
    def test_von_neumann_entropy(self):
        from bayesmorphnet.entropy import von_neumann_entropy
        # Complete graph with uniform weights
        W = np.ones((5, 5)) * 0.5
        np.fill_diagonal(W, 0)
        ent = von_neumann_entropy(W)
        assert ent >= 0

    def test_spectral_density(self):
        from bayesmorphnet.entropy import spectral_density
        W = np.random.rand(10, 10)
        W = (W + W.T) / 2
        np.fill_diagonal(W, 0)
        W = np.maximum(W, 0)
        bins, density = spectral_density(W, n_bins=50)
        assert bins.shape == (50,)
        assert density.shape == (50,)

    def test_posterior_entropy_distribution(self, synthetic_features):
        from bayesmorphnet.estimation import BayesianMSN
        from bayesmorphnet.entropy import posterior_entropy_distribution

        normed = synthetic_features.z_normalize()
        posterior = BayesianMSN(method="niw", n_samples=20).fit(normed)
        entropies = posterior_entropy_distribution(posterior)
        assert entropies.shape == (20,)
        assert np.all(np.isfinite(entropies))

    def test_edge_kl_divergence(self, synthetic_cohort):
        from bayesmorphnet.estimation import BayesianMSN
        from bayesmorphnet.entropy import edge_kl_divergence

        posteriors = [
            BayesianMSN(method="niw", n_samples=20).fit(f.z_normalize())
            for f in synthetic_cohort
        ]
        patient = posteriors[0]
        normative = posteriors[1:]
        kl = edge_kl_divergence(patient, normative)
        assert kl.shape == (10, 10)
        np.testing.assert_allclose(kl, kl.T, atol=1e-10)
        assert np.all(kl >= 0)


class TestStats:
    def test_network_normative_model(self, synthetic_cohort):
        from bayesmorphnet.estimation import BayesianMSN
        from bayesmorphnet.propagation import propagate_uncertainty
        from bayesmorphnet.stats import NetworkNormativeModel

        posteriors = [
            BayesianMSN(method="niw", n_samples=20).fit(f.z_normalize())
            for f in synthetic_cohort
        ]
        all_metrics = [
            propagate_uncertainty(p, density=0.3, verbose=False)
            for p in posteriors
        ]

        norm_model = NetworkNormativeModel()
        norm_model.fit(all_metrics[1:])
        scores = norm_model.score(all_metrics[0])
        assert "mahalanobis" in scores
        assert "p_value" in scores
        assert "per_metric" in scores


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
