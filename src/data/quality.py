"""Image quality scoring, perceptual hashing (dHash), and compact visual descriptors."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import convolve

from src.baseline.quantizer import srgb_to_lab

# 3x3 discrete Laplacian kernel for sharpness/blur estimation
_LAPLACIAN_KERNEL = np.array(
    [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
    dtype=np.float32,
)


@dataclass
class ImageQualityRecord:
    """Quality telemetry extracted for a single Bronze image."""

    source_path: str
    domain: str
    width: int
    height: int
    dhash: str
    sharpness: float
    mean_luminance: float
    rms_contrast: float
    border_clutter: float
    descriptor: np.ndarray


def compute_dhash(image: Image.Image, hash_size: int = 8) -> str:
    """Compute a 64-bit perceptual difference hash (dHash) for near-duplicate detection."""
    gray = image.convert("L").resize(
        (hash_size + 1, hash_size), Image.Resampling.LANCZOS
    )
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def compute_sharpness(gray_arr: np.ndarray) -> float:
    """Variance of the discrete Laplacian (higher = sharper edges, lower = blurry)."""
    lap = convolve(gray_arr.astype(np.float32), _LAPLACIAN_KERNEL, mode="reflect")
    return float(lap.var())


def compute_border_clutter(gray_arr: np.ndarray, border_frac: float = 0.15) -> float:
    """Estimate background busyness via edge energy along the outer border frame."""
    h, w = gray_arr.shape
    bh = max(2, int(h * border_frac))
    bw = max(2, int(w * border_frac))
    lap = np.abs(convolve(gray_arr.astype(np.float32), _LAPLACIAN_KERNEL, mode="reflect"))

    mask = np.ones((h, w), dtype=bool)
    mask[bh : h - bh, bw : w - bw] = False
    return float(lap[mask].mean())


def extract_pca_descriptor(image: Image.Image, grid: int = 16) -> np.ndarray:
    """Build a compact CIELAB spatial+color descriptor for SVD/PCA outlier detection.

    Combines a downsampled 16x16 CIELAB grid (captures coarse face framing & lighting)
    with per-channel mean/std summary statistics.
    """
    small = image.convert("RGB").resize((grid, grid), Image.Resampling.BOX)
    lab = srgb_to_lab(np.asarray(small, dtype=np.uint8))
    spatial = lab.reshape(-1)  # 16*16*3 = 768 dims
    stats = np.concatenate([lab.mean(axis=(0, 1)), lab.std(axis=(0, 1))])  # 6 dims
    return np.concatenate([spatial, stats]).astype(np.float32)


def extract_quality_and_descriptor(
    path: Path,
    domain: str,
    eval_size: int = 128,
) -> ImageQualityRecord | None:
    """Load an image safely and extract all Silver-layer quality metrics + PCA descriptor."""
    try:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            width, height = rgb.size
            resized = rgb.resize((eval_size, eval_size), Image.Resampling.LANCZOS)
            gray = np.asarray(resized.convert("L"), dtype=np.float32)

            return ImageQualityRecord(
                source_path=str(path),
                domain=domain,
                width=width,
                height=height,
                dhash=compute_dhash(resized),
                sharpness=compute_sharpness(gray),
                mean_luminance=float(gray.mean()),
                rms_contrast=float(gray.std()),
                border_clutter=compute_border_clutter(gray),
                descriptor=extract_pca_descriptor(resized),
            )
    except Exception:
        return None
