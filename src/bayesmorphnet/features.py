"""
Morphometric feature extraction per ROI for MSN construction.

Extracts per-ROI feature vectors from FreeSurfer outputs. Each ROI
(region of interest, defined by a parcellation) gets a vector of
morphometric measures: cortical thickness, surface area, volume,
mean curvature, Gaussian curvature, sulcal depth, gyrification index.

The inter-regional correlation (or divergence) of these feature vectors
is what defines the Morphometric Similarity Network.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)

# Standard FreeSurfer morphometric features for T1w-only MSN
DEFAULT_FEATURES = ["thickness", "curv", "sulc", "area", "volume"]

# Extended feature set (requires additional FreeSurfer outputs)
EXTENDED_FEATURES = DEFAULT_FEATURES + ["pial_lgi"]


@dataclass
class ROIFeatureMatrix:
    """
    Per-ROI morphometric feature matrix for one subject.

    This is the fundamental data structure for MSN construction.
    Each row is an ROI, each column is a morphometric feature.
    The MSN is built by computing similarity between rows.

    Attributes
    ----------
    matrix : np.ndarray, shape (n_rois, n_features)
        Feature values per ROI. Rows are ROIs, columns are features.
    roi_names : list[str]
        Names of the ROIs.
    feature_names : list[str]
        Names of the morphometric features.
    subject_id : str
        Subject identifier.
    hemi : str
        Hemisphere ('lh' or 'rh').
    """

    matrix: np.ndarray
    roi_names: List[str]
    feature_names: List[str]
    subject_id: str = ""
    hemi: str = "lh"

    @property
    def n_rois(self) -> int:
        return self.matrix.shape[0]

    @property
    def n_features(self) -> int:
        return self.matrix.shape[1]

    def get_roi_profile(self, roi_idx: int) -> np.ndarray:
        """Get the feature vector for one ROI."""
        return self.matrix[roi_idx]

    def z_normalize(self, reference_mean: Optional[np.ndarray] = None,
                    reference_std: Optional[np.ndarray] = None) -> "ROIFeatureMatrix":
        """
        Z-normalize each feature across ROIs.

        This is standard in MSN construction: correlations are computed
        between z-scored profiles so that features with different units
        (mm for thickness, mm² for area) contribute equally.
        """
        if reference_mean is None:
            mu = np.nanmean(self.matrix, axis=0)
        else:
            mu = reference_mean
        if reference_std is None:
            sigma = np.nanstd(self.matrix, axis=0)
        else:
            sigma = reference_std
        sigma[sigma < 1e-12] = 1.0

        return ROIFeatureMatrix(
            matrix=(self.matrix - mu) / sigma,
            roi_names=self.roi_names,
            feature_names=self.feature_names,
            subject_id=self.subject_id,
            hemi=self.hemi,
        )


def extract_roi_features(
    subjects_dir: Union[str, Path],
    subject_id: str,
    hemi: str = "lh",
    parcellation: str = "aparc",
    features: Optional[List[str]] = None,
) -> ROIFeatureMatrix:
    """
    Extract per-ROI morphometric features from FreeSurfer outputs.

    For each ROI in the parcellation, computes the mean of each
    vertex-wise morphometric measure across all vertices in that ROI.

    Parameters
    ----------
    subjects_dir : path
        FreeSurfer SUBJECTS_DIR.
    subject_id : str
        Subject folder name.
    hemi : 'lh' or 'rh'
    parcellation : str
        Annotation file name (e.g. 'aparc', 'aparc.a2009s').
    features : list[str] or None
        Morphometric features to extract. Default: DEFAULT_FEATURES.

    Returns
    -------
    ROIFeatureMatrix
    """
    import nibabel as nib

    if features is None:
        features = DEFAULT_FEATURES.copy()

    base = Path(subjects_dir) / subject_id / "surf"
    annot_path = (
        Path(subjects_dir) / subject_id / "label" / f"{hemi}.{parcellation}.annot"
    )

    # Load parcellation
    labels, ctab, names = nib.freesurfer.read_annot(str(annot_path))
    names = [n.decode() if isinstance(n, bytes) else n for n in names]

    # Load overlays
    overlay_data = {}
    for feat in features:
        fpath = base / f"{hemi}.{feat}"
        if fpath.exists():
            overlay_data[feat] = nib.freesurfer.read_morph_data(str(fpath))
        else:
            logger.warning("Feature '%s' not found at %s", feat, fpath)

    available_features = [f for f in features if f in overlay_data]
    if not available_features:
        raise RuntimeError(f"No features found for {subject_id}/{hemi}")

    # Compute mean per ROI (excluding 'unknown' / medial wall, label index 0)
    unique_labels = np.unique(labels)
    valid_labels = [l for l in unique_labels if l >= 0 and names[l] != "unknown"]

    n_rois = len(valid_labels)
    n_feats = len(available_features)
    matrix = np.zeros((n_rois, n_feats), dtype=np.float64)
    roi_names = []

    for i, lab in enumerate(valid_labels):
        mask = labels == lab
        roi_names.append(names[lab])
        for j, feat in enumerate(available_features):
            vals = overlay_data[feat][mask]
            matrix[i, j] = np.nanmean(vals)

    logger.info(
        "Extracted %d ROIs × %d features for %s/%s",
        n_rois, n_feats, subject_id, hemi,
    )

    return ROIFeatureMatrix(
        matrix=matrix,
        roi_names=roi_names,
        feature_names=available_features,
        subject_id=subject_id,
        hemi=hemi,
    )


def extract_cohort_features(
    subjects_dir: Union[str, Path],
    subject_ids: List[str],
    hemi: str = "lh",
    parcellation: str = "aparc",
    features: Optional[List[str]] = None,
    z_normalize: bool = True,
) -> List[ROIFeatureMatrix]:
    """
    Extract ROI features for an entire cohort.

    Optionally z-normalizes each feature across ROIs using the
    cohort-level mean and std (recommended for MSN construction).

    Returns
    -------
    list[ROIFeatureMatrix]
        One per subject.
    """
    results = []
    for sid in subject_ids:
        try:
            rfm = extract_roi_features(
                subjects_dir, sid, hemi=hemi,
                parcellation=parcellation, features=features,
            )
            results.append(rfm)
        except Exception as e:
            logger.error("Failed for %s: %s", sid, e)

    if z_normalize and results:
        # Compute cohort-level statistics for normalization
        all_matrices = np.stack([r.matrix for r in results])  # (S, R, F)
        cohort_mean = np.nanmean(all_matrices, axis=(0, 1))  # (F,) — global mean
        cohort_std = np.nanstd(all_matrices, axis=(0, 1))    # (F,)

        # Actually, MSN z-normalization is per-subject across ROIs, not across subjects
        # Each subject's features are z-scored independently
        results = [r.z_normalize() for r in results]

    return results
