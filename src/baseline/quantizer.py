"""Color space math (sRGB <-> CIELAB), from-scratch K-Means++, and Bayer dithering.

Implementing these in pure NumPy keeps the underlying unsupervised ML and
perceptual color geometry transparent rather than hiding it behind a black box.
"""

from __future__ import annotations

import numpy as np

# 4x4 Bayer threshold matrix normalized to [-0.5, 0.5]
_BAYER_4X4 = (
    np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float32,
    )
    / 16.0
    - 0.5
)

# CIE D65 reference white point in XYZ space
_D65_WHITE = np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert an sRGB image (uint8 [0..255] or float [0..1]) to CIELAB.

    CIELAB is approximately perceptually uniform: Euclidean distance (Delta-E)
    in LAB space matches human perceived color difference far better than RGB.
    """
    arr = rgb.astype(np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)

    # 1. Inverse sRGB gamma companding -> linear RGB
    linear = np.where(
        arr <= 0.04045,
        arr / 12.92,
        np.power((arr + 0.055) / 1.055, 2.4),
    )

    # 2. Linear RGB -> CIE XYZ (sRGB D65 matrix)
    m_rgb_to_xyz = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float32,
    )
    xyz = linear @ m_rgb_to_xyz.T

    # 3. CIE XYZ -> CIELAB
    xyz_scaled = xyz / _D65_WHITE
    epsilon = 216.0 / 24389.0  # (6/29)^3
    kappa = 24389.0 / 27.0     # (29/3)^3

    f = np.where(
        xyz_scaled > epsilon,
        np.cbrt(xyz_scaled),
        (kappa * xyz_scaled + 16.0) / 116.0,
    )

    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def lab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """Convert CIELAB array back to uint8 sRGB [0..255]."""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]

    fy = (L + 16.0) / 116.0
    fx = a / 500.0 + fy
    fz = fy - b / 200.0

    epsilon = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    xr = np.where(fx**3 > epsilon, fx**3, (116.0 * fx - 16.0) / kappa)
    yr = np.where(L > kappa * epsilon, ((L + 16.0) / 116.0) ** 3, L / kappa)
    zr = np.where(fz**3 > epsilon, fz**3, (116.0 * fz - 16.0) / kappa)

    xyz = np.stack([xr, yr, zr], axis=-1) * _D65_WHITE

    m_xyz_to_rgb = np.array(
        [
            [3.2404542, -1.5371385, -0.4985314],
            [-0.9692660, 1.8760108, 0.0415560],
            [0.0556434, -0.2040259, 1.0572252],
        ],
        dtype=np.float32,
    )
    linear = np.clip(xyz @ m_xyz_to_rgb.T, 0.0, 1.0)

    srgb = np.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * np.power(linear, 1.0 / 2.4) - 0.055,
    )
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


def kmeans_plus_plus_lab(
    pixels_lab: np.ndarray,
    k: int = 16,
    max_iter: int = 30,
    tol: float = 1e-3,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Run K-Means++ clustering in CIELAB space from scratch using NumPy.

    Args:
        pixels_lab: Array of shape (N, 3) in CIELAB coordinates.
        k: Number of palette colors (clusters).
        max_iter: Maximum Lloyd iterations.
        tol: Convergence threshold on centroid shift (Delta-E).
        seed: Random seed for reproducibility.

    Returns:
        centroids_lab: (k, 3) optimal palette colors in CIELAB.
        labels: (N,) cluster index for each pixel.
        inertia: Sum of squared Delta-E distances (WCSS objective).
    """
    rng = np.random.default_rng(seed)
    n_samples = pixels_lab.shape[0]
    k = min(k, n_samples)

    # --- K-Means++ initialization ---
    centroids = np.empty((k, 3), dtype=np.float32)
    first_idx = rng.integers(0, n_samples)
    centroids[0] = pixels_lab[first_idx]

    min_sq_dists = np.sum((pixels_lab - centroids[0]) ** 2, axis=1)
    for c in range(1, k):
        total = float(min_sq_dists.sum())
        if total <= 1e-12:
            centroids[c] = pixels_lab[rng.integers(0, n_samples)]
        else:
            probs = min_sq_dists / total
            next_idx = rng.choice(n_samples, p=probs)
            centroids[c] = pixels_lab[next_idx]
        new_sq_dists = np.sum((pixels_lab - centroids[c]) ** 2, axis=1)
        min_sq_dists = np.minimum(min_sq_dists, new_sq_dists)

    # --- Lloyd's algorithm ---
    labels = np.zeros(n_samples, dtype=np.int32)
    for _ in range(max_iter):
        # Compute squared Euclidean distances in LAB (Delta-E^2): shape (N, k)
        dists = np.sum(
            (pixels_lab[:, None, :] - centroids[None, :, :]) ** 2,
            axis=-1,
        )
        labels = np.argmin(dists, axis=1)

        new_centroids = centroids.copy()
        for c in range(k):
            mask = labels == c
            if np.any(mask):
                new_centroids[c] = pixels_lab[mask].mean(axis=0)
            else:
                # Re-seed empty cluster to the farthest pixel
                farthest = int(np.argmax(np.min(dists, axis=1)))
                new_centroids[c] = pixels_lab[farthest]

        shift = float(np.max(np.linalg.norm(new_centroids - centroids, axis=1)))
        centroids = new_centroids
        if shift < tol:
            break

    final_dists = np.sum((pixels_lab - centroids[labels]) ** 2, axis=1)
    inertia = float(final_dists.sum())
    return centroids, labels, inertia


def apply_bayer_dither_lab(
    image_lab: np.ndarray,
    palette_lab: np.ndarray,
    strength: float = 0.0,
) -> np.ndarray:
    """Map each LAB pixel to its nearest palette centroid with optional 4x4 Bayer dithering.

    Args:
        image_lab: (H, W, 3) CIELAB image.
        palette_lab: (k, 3) CIELAB palette centroids.
        strength: Dithering amplitude in CIELAB units (0.0 disables dithering;
                  ~6.0 to 12.0 gives subtle classic 16-bit shading).

    Returns:
        quantized_lab: (H, W, 3) quantized CIELAB image.
    """
    h, w, _ = image_lab.shape
    work = image_lab.copy()

    if strength > 0.0:
        tiled_bayer = np.tile(_BAYER_4X4, (h // 4 + 1, w // 4 + 1))[:h, :w]
        # Apply ordered dither primarily to lightness (L*) to preserve hue cleanly
        work[..., 0] = np.clip(work[..., 0] + tiled_bayer * strength, 0.0, 100.0)

    flat = work.reshape(-1, 3)
    dists = np.sum((flat[:, None, :] - palette_lab[None, :, :]) ** 2, axis=-1)
    nearest = np.argmin(dists, axis=1)
    return palette_lab[nearest].reshape(h, w, 3)
