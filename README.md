# BayesMorphNet

**Bayesian Morphometric Similarity Networks with full uncertainty propagation through graph-theoretic metrics.**

BayesMorphNet constructs brain graphs from structural MRI (T1w) data using Bayesian estimation of inter-regional morphometric correlations. Unlike all existing MSN tools, it provides posterior distributions over edge weights AND propagates that uncertainty through graph metrics — yielding credible intervals on every graph-theoretic measure.

## Key innovations

**Bayesian MSN construction** — the first framework to provide posterior distributions over morphometric similarity edge weights. Three estimation methods: LKJ correlation prior (PyMC/NUTS), graphical horseshoe (adaptive sparsity), conjugate NIW (fast closed-form).

**Uncertainty propagation** — Monte Carlo propagation of posterior edge-weight uncertainty through graph metrics (degree, clustering, betweenness, modularity, efficiency, path length). Based on the framework of Janssen et al. (2014) but extended to weighted structural similarity networks.

**Graph surprise** — information-theoretic anomaly score quantifying how unexpected a patient's entire network architecture is relative to normative distributions. Uses von Neumann entropy, spectral KL divergence, and Frobenius distance.

## Quick start

```python
from bayesmorphnet.features import ROIFeatureMatrix
from bayesmorphnet.estimation import BayesianMSN
from bayesmorphnet.propagation import propagate_uncertainty

# 1. Build ROI feature matrix (from FreeSurfer outputs)
features = ROIFeatureMatrix(matrix=data, roi_names=names, feature_names=feat_names)
features = features.z_normalize()

# 2. Bayesian MSN estimation (NIW = fast, no PyMC needed)
estimator = BayesianMSN(method="niw", n_samples=1000)
posterior = estimator.fit(features)

# 3. Posterior mean and credible intervals
mean_msn = posterior.mean
lower, upper = posterior.credible_interval(alpha=0.05)
significant = posterior.significant_edges(rope=0.1)

# 4. Propagate uncertainty through graph metrics
metrics = propagate_uncertainty(posterior, density=0.15)
print(metrics.summary())
```

## Architecture

```
bayesmorphnet/
├── features.py      # ROI morphometric feature extraction
├── estimation.py    # Bayesian MSN estimation (LKJ, horseshoe, NIW)
├── networks.py      # Frequentist MSN/MIND baselines
├── propagation.py   # Uncertainty propagation through graph metrics
├── entropy.py       # Von Neumann entropy, graph surprise
├── stats.py         # Network-level normative model, group comparison
└── viz.py           # Posterior network visualization
```

## License

MIT
