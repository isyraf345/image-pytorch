"""Quantitative evaluation metrics for comparing Classical ML vs. Neural models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter

from .quantizer import srgb_to_lab


@dataclass
class BaselineMetrics:
    """Summary metrics for a single pixel-art conversion."""

    mean_delta_e: float
    p95_delta_e: float
    ssim: float
    kmeans_inertia: float
    unique_colors: int
    grid_size: int
    face_detected: bool
    runtime_ms: float

    def to_dict(self) -> dict[str, float | int | bool]:
        return {
            "mean_delta_e": round(self.mean_delta_e, 3),
            "p95_delta_e": round(self.p95_delta_e, 3),
            "ssim": round(self.ssim, 4),
            "kmeans_inertia": round(self.kmeans_inertia, 2),
            "unique_colors": self.unique_colors,
            "grid_size": self.grid_size,
            "face_detected": self.face_detected,
            "runtime_ms": round(self.runtime_ms, 2),
        }


def compute_delta_e(original_rgb: np.ndarray, quantized_rgb: np.ndarray) -> tuple[float, float]:
    """Compute perceptual CIE76 Delta-E (mean and 95th percentile) in CIELAB space."""
    lab_a = srgb_to_lab(original_rgb)
    lab_b = srgb_to_lab(quantized_rgb)
    delta_e = np.linalg.norm(lab_a - lab_b, axis=-1)
    return float(delta_e.mean()), float(np.percentile(delta_e, 95))


def compute_ssim(
    img_a: np.ndarray,
    img_b: np.ndarray,
    window_size: int = 7,
) -> float:
    """Compute mean Structural Similarity Index (SSIM) across RGB channels using SciPy."""
    a = img_a.astype(np.float64)
    b = img_b.astype(np.float64)

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    ssim_channels = []
    for ch in range(3):
        x = a[..., ch]
        y = b[..., ch]

        mu_x = uniform_filter(x, size=window_size)
        mu_y = uniform_filter(y, size=window_size)

        mu_x2 = mu_x * mu_x
        mu_y2 = mu_y * mu_y
        mu_xy = mu_x * mu_y

        sigma_x2 = uniform_filter(x * x, size=window_size) - mu_x2
        sigma_y2 = uniform_filter(y * y, size=window_size) - mu_y2
        sigma_xy = uniform_filter(x * y, size=window_size) - mu_xy

        num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
        den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
        ssim_map = num / np.maximum(den, 1e-12)
        ssim_channels.append(float(ssim_map.mean()))

    return float(np.mean(ssim_channels))
