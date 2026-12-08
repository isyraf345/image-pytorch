"""From-scratch SVD/PCA outlier detection for Silver-layer dataset curation.

Projects each domain's CIELAB visual descriptors onto the top-k principal
components via SVD, then flags images that are extreme outliers in either:
  1. Standardized latent PC distance (far from the domain's typical framing/lighting)
  2. Orthogonal reconstruction residual (doesn't lie on the portrait manifold)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PCAResult:
    """PCA projection coordinates, outlier scores, and explained variance."""

    coords_2d: np.ndarray            # (N, 2) PC1 & PC2 coordinates for plotting
    outlier_scores: np.ndarray       # (N,) combined z-score outlier metric
    is_outlier: np.ndarray           # (N,) boolean mask (True = drop as outlier)
    explained_variance_ratio: np.ndarray
    n_components: int


def detect_pca_outliers(
    descriptors: np.ndarray,
    n_components: int = 16,
    max_outlier_fraction: float = 0.08,
    z_threshold: float = 2.5,
) -> PCAResult:
    """Run SVD-based PCA from scratch in NumPy and flag visual outliers.

    Args:
        descriptors: Matrix of shape (N, D) where each row is an image descriptor.
        n_components: Number of principal components to retain.
        max_outlier_fraction: Cap on fraction of images flagged as outliers.
        z_threshold: Robust MAD z-score threshold for flagging an outlier.
    """
    n_samples, n_features = descriptors.shape
    if n_samples < 5:
        return PCAResult(
            coords_2d=np.zeros((n_samples, 2), dtype=np.float32),
            outlier_scores=np.zeros(n_samples, dtype=np.float32),
            is_outlier=np.zeros(n_samples, dtype=bool),
            explained_variance_ratio=np.array([1.0], dtype=np.float32),
            n_components=1,
        )

    # 1. Standardize features (zero mean, unit variance)
    mean = descriptors.mean(axis=0, keepdims=True)
    std = descriptors.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    x_std = (descriptors - mean) / std

    # 2. Economy SVD: X_std = U * S * Vt
    u, s, vt = np.linalg.svd(x_std, full_matrices=False)
    k = min(n_components, len(s), max(2, n_samples - 1))

    variances = (s**2) / max(1, n_samples - 1)
    total_var = float(variances.sum()) + 1e-12
    evr = (variances[:k] / total_var).astype(np.float32)

    # 3. Project onto top-k PCs & compute reconstruction residual
    scores = x_std @ vt[:k].T  # (N, k)
    reconstructed = scores @ vt[:k]
    recon_error = np.linalg.norm(x_std - reconstructed, axis=1)

    # Normalized Mahalanobis-like distance in PC space (weighted by singular values)
    pc_std = np.maximum(s[:k] / np.sqrt(max(1, n_samples - 1)), 1e-6)
    mahal_dist = np.linalg.norm(scores / pc_std[None, :], axis=1)

    # 4. Combine latent distance + reconstruction error via robust Median/MAD z-score
    def _robust_z(vec: np.ndarray) -> np.ndarray:
        med = float(np.median(vec))
        mad = float(np.median(np.abs(vec - med)))
        scale = max(1.4826 * mad, 1e-6)
        return (vec - med) / scale

    combined_z = 0.5 * _robust_z(mahal_dist) + 0.5 * _robust_z(recon_error)

    # Flag outliers above z_threshold, capped at max_outlier_fraction
    is_outlier = combined_z > z_threshold
    max_outliers = int(np.floor(n_samples * max_outlier_fraction))
    if int(is_outlier.sum()) > max_outliers:
        if max_outliers == 0:
            is_outlier[:] = False
        else:
            top_idx = np.argsort(combined_z)[-max_outliers:]
            is_outlier[:] = False
            is_outlier[top_idx] = True

    coords_2d = scores[:, :2].astype(np.float32)
    return PCAResult(
        coords_2d=coords_2d,
        outlier_scores=combined_z.astype(np.float32),
        is_outlier=is_outlier,
        explained_variance_ratio=evr,
        n_components=k,
    )
