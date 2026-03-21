"""
BayesMorphNet — Bayesian Morphometric Similarity Networks.

Constructs brain graphs from structural MRI (T1w) using Bayesian
estimation of inter-regional morphometric correlations, with full
posterior uncertainty propagation through graph-theoretic metrics.

No existing MSN tool provides uncertainty on edge weights or graph
metrics. BayesMorphNet fills this gap by:

    1. Extracting morphometric feature profiles per ROI (FreeSurfer)
    2. Estimating posterior distributions over the similarity matrix
       via PyMC (LKJ prior, graphical horseshoe, or conjugate NIW)
    3. Sampling M adjacency matrices from the posterior
    4. Computing graph metrics for each sample → posterior distributions
       over degree, clustering, modularity, efficiency, betweenness
    5. Defining "graph surprise" for individual anomaly detection

Modules
-------
features      : Morphometric feature extraction per ROI
estimation    : Bayesian estimation of correlation/precision matrices
networks      : MSN / MIND construction with uncertainty
propagation   : Uncertainty propagation through graph metrics
entropy       : Von Neumann entropy, graph surprise, spectral measures
stats         : Group comparison, network-level normative model
viz           : Posterior network visualization
"""

__version__ = "0.1.0"
__author__ = "Velho Mago (rdneuro)"


def __getattr__(name: str):
    _MAP = {
        "extract_roi_features": ("bayesmorphnet.features", "extract_roi_features"),
        "ROIFeatureMatrix": ("bayesmorphnet.features", "ROIFeatureMatrix"),
        "BayesianMSN": ("bayesmorphnet.estimation", "BayesianMSN"),
        "FrequentistMSN": ("bayesmorphnet.networks", "FrequentistMSN"),
        "MINDNetwork": ("bayesmorphnet.networks", "MINDNetwork"),
        "PosteriorNetwork": ("bayesmorphnet.propagation", "PosteriorNetwork"),
        "propagate_uncertainty": ("bayesmorphnet.propagation", "propagate_uncertainty"),
        "graph_surprise": ("bayesmorphnet.entropy", "graph_surprise"),
        "von_neumann_entropy": ("bayesmorphnet.entropy", "von_neumann_entropy"),
        "NetworkNormativeModel": ("bayesmorphnet.stats", "NetworkNormativeModel"),
    }
    if name in _MAP:
        module_path, attr = _MAP[name]
        import importlib
        mod = importlib.import_module(module_path)
        return getattr(mod, attr)
    raise AttributeError(f"module 'bayesmorphnet' has no attribute {name!r}")


__all__ = [
    "extract_roi_features", "ROIFeatureMatrix",
    "BayesianMSN", "FrequentistMSN", "MINDNetwork",
    "PosteriorNetwork", "propagate_uncertainty",
    "graph_surprise", "von_neumann_entropy",
    "NetworkNormativeModel",
]
