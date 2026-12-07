"""End-to-end Classical ML baseline pipeline for Portrait -> 16-bit Pixel Art."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .metrics import BaselineMetrics, compute_delta_e, compute_ssim
from .preprocess import crop_portrait_square, smooth_preserving_edges
from .quantizer import (
    apply_bayer_dither_lab,
    kmeans_plus_plus_lab,
    lab_to_srgb,
    srgb_to_lab,
)


@dataclass
class BaselineConfig:
    """Configuration for the Classical ML pixel-art baseline."""

    grid_size: int = 64          # Native pixel-art resolution (64 or 128)
    output_size: int = 512       # Nearest-neighbor upscaled display resolution
    num_colors: int = 16         # K for K-Means++ in CIELAB space (e.g., 16 or 32)
    dither_strength: float = 6.0 # 0.0 for flat cel-shading, 5.0-10.0 for subtle 16-bit dither
    smooth_before_quant: bool = True
    seed: int = 42


@dataclass
class BaselineResult:
    """Artifacts and metrics produced by PixelArtBaseline."""

    cropped_input: Image.Image
    pixel_art_native: Image.Image
    pixel_art_upscaled: Image.Image
    palette_rgb: np.ndarray
    metrics: BaselineMetrics

    def build_comparison_sheet(self) -> Image.Image:
        """Create a side-by-side comparison sheet with the learned K-Means color palette."""
        size = self.pixel_art_upscaled.size[0]
        orig = self.cropped_input.resize((size, size), Image.Resampling.LANCZOS)
        pix = self.pixel_art_upscaled

        pad = 20
        palette_h = 44
        header_h = 34
        canvas_w = size * 2 + pad * 3
        canvas_h = header_h + size + pad * 2 + palette_h

        canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 28))
        draw = ImageDraw.Draw(canvas)

        draw.text((pad, 10), "Original (Cropped)", fill=(235, 235, 240))
        draw.text(
            (pad * 2 + size, 10),
            f"Classical ML Baseline ({self.metrics.grid_size}px, K={self.metrics.unique_colors})",
            fill=(235, 235, 240),
        )

        canvas.paste(orig, (pad, header_h))
        canvas.paste(pix, (pad * 2 + size, header_h))

        # Draw learned K-Means palette swatches sorted by lightness
        y0 = header_h + size + pad
        y1 = y0 + palette_h - 10
        bar_w = canvas_w - pad * 2
        n_colors = len(self.palette_rgb)
        for idx, color in enumerate(self.palette_rgb):
            x0 = pad + int(idx * bar_w / n_colors)
            x1 = pad + int((idx + 1) * bar_w / n_colors)
            draw.rectangle([x0, y0, x1, y1], fill=tuple(int(c) for c in color))

        return canvas


class PixelArtBaseline:
    """Classical ML portrait-to-pixel-art converter using CIELAB K-Means++."""

    def __init__(self, config: BaselineConfig | None = None) -> None:
        self.config = config or BaselineConfig()

    def convert(self, image: Image.Image) -> BaselineResult:
        t0 = time.perf_counter()
        cfg = self.config

        # 1. Portrait square crop (face-guided when OpenCV is available)
        cropped, face_detected = crop_portrait_square(image)

        # 2. Downsample to native pixel-art grid (BOX averages area cleanly)
        working = cropped.resize(
            (cfg.grid_size * 2, cfg.grid_size * 2), Image.Resampling.LANCZOS
        )
        if cfg.smooth_before_quant:
            working = smooth_preserving_edges(working)

        native_rgb_img = working.resize(
            (cfg.grid_size, cfg.grid_size), Image.Resampling.BOX
        )
        native_rgb = np.array(native_rgb_img, dtype=np.uint8)

        # 3. Convert to perceptual CIELAB and run K-Means++ from scratch
        native_lab = srgb_to_lab(native_rgb)
        flat_lab = native_lab.reshape(-1, 3)
        palette_lab, _, inertia = kmeans_plus_plus_lab(
            flat_lab,
            k=cfg.num_colors,
            seed=cfg.seed,
        )

        # Sort palette by lightness (L*) for clean visual inspection
        order = np.argsort(palette_lab[:, 0])
        palette_lab = palette_lab[order]

        # 4. Quantize (+ optional 4x4 Bayer ordered dithering)
        quantized_lab = apply_bayer_dither_lab(
            native_lab,
            palette_lab,
            strength=cfg.dither_strength,
        )
        quantized_rgb = lab_to_srgb(quantized_lab)
        palette_rgb = lab_to_srgb(palette_lab)

        pixel_art_native = Image.fromarray(quantized_rgb, mode="RGB")
        pixel_art_upscaled = pixel_art_native.resize(
            (cfg.output_size, cfg.output_size),
            Image.Resampling.NEAREST,
        )

        # 5. Evaluate perceptual quantization error & structural similarity
        ref_upscaled = np.array(
            cropped.resize((cfg.output_size, cfg.output_size), Image.Resampling.LANCZOS)
        )
        out_upscaled = np.array(pixel_art_upscaled)
        mean_de, p95_de = compute_delta_e(native_rgb, quantized_rgb)
        ssim_score = compute_ssim(ref_upscaled, out_upscaled)
        unique_colors = int(np.unique(quantized_rgb.reshape(-1, 3), axis=0).shape[0])
        runtime_ms = (time.perf_counter() - t0) * 1000.0

        metrics = BaselineMetrics(
            mean_delta_e=mean_de,
            p95_delta_e=p95_de,
            ssim=ssim_score,
            kmeans_inertia=inertia,
            unique_colors=unique_colors,
            grid_size=cfg.grid_size,
            face_detected=face_detected,
            runtime_ms=runtime_ms,
        )

        return BaselineResult(
            cropped_input=cropped,
            pixel_art_native=pixel_art_native,
            pixel_art_upscaled=pixel_art_upscaled,
            palette_rgb=palette_rgb,
            metrics=metrics,
        )

    def convert_file(self, input_path: str | Path) -> BaselineResult:
        with Image.open(input_path) as img:
            return self.convert(img.copy())
