"""Local CPU/GPU inference for trained PyTorch CUT and Hybrid (CUT + CIELAB K-Means)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from src.baseline.metrics import compute_ssim
from src.baseline.pipeline import BaselineConfig, BaselineResult, PixelArtBaseline
from src.baseline.preprocess import crop_portrait_square

from .generator import ResNetGenerator


@dataclass
class NeuralResult:
    """Outputs and metrics from local CUT + Hybrid inference."""

    cropped_input: Image.Image
    cut_raw_upscaled: Image.Image
    hybrid_native: Image.Image
    hybrid_upscaled: Image.Image
    cut_runtime_ms: float
    hybrid_runtime_ms: float
    cut_ssim: float
    hybrid_ssim: float
    device: str

    def to_metrics_dict(self) -> dict[str, float | str]:
        return {
            "device": self.device,
            "cut_runtime_ms": round(self.cut_runtime_ms, 2),
            "hybrid_runtime_ms": round(self.hybrid_runtime_ms, 2),
            "cut_ssim": round(self.cut_ssim, 4),
            "hybrid_ssim": round(self.hybrid_ssim, 4),
        }


class CUTPortraitConverter:
    """Loads a trained ResNetGenerator checkpoint for local Portrait -> 16-bit Pixel Art."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        img_size: int = 128,
        output_size: int = 512,
        hybrid_grid_size: int = 64,
        hybrid_colors: int = 16,
        hybrid_dither: float = 4.0,
        device: str | None = None,
    ) -> None:
        self.img_size = img_size
        self.output_size = output_size
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.model = ResNetGenerator(base_filters=64, n_res_blocks=6).to(self.device)
        if checkpoint_path is not None:
            ckpt = Path(checkpoint_path)
            if not ckpt.exists():
                raise FileNotFoundError(
                    f"Checkpoint not found at '{ckpt}'. Download 'cut_portrait2pixel.pt' "
                    "from Google Drive into the local 'models/' folder first."
                )
            state_dict = torch.load(ckpt, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state_dict)
        self.model.eval()

        # Post-quantizer for the True Hybrid mode (snaps CUT output onto a crisp pixel grid)
        self.post_quantizer = PixelArtBaseline(
            BaselineConfig(
                grid_size=hybrid_grid_size,
                output_size=output_size,
                num_colors=hybrid_colors,
                dither_strength=hybrid_dither,
                smooth_before_quant=False,
            )
        )

    def _to_tensor(self, image: Image.Image) -> torch.Tensor:
        resized = image.resize((self.img_size, self.img_size), Image.Resampling.LANCZOS)
        arr = np.array(resized, dtype=np.float32) / 255.0
        arr = (arr - 0.5) / 0.5  # Normalize to [-1, 1]
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        return tensor.to(self.device)

    @staticmethod
    def _from_tensor(tensor: torch.Tensor) -> Image.Image:
        arr = (tensor[0].detach().cpu() * 0.5 + 0.5).clamp(0.0, 1.0)
        arr = (arr.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")

    def convert(self, image: Image.Image) -> NeuralResult:
        cropped, _ = crop_portrait_square(image)

        t0 = time.perf_counter()
        x = self._to_tensor(cropped)
        with torch.no_grad():
            y = self.model(x)
        cut_raw = self._from_tensor(y)
        cut_raw_upscaled = cut_raw.resize(
            (self.output_size, self.output_size), Image.Resampling.NEAREST
        )
        cut_ms = (time.perf_counter() - t0) * 1000.0

        # Hybrid: snap CUT neural output onto a crisp 16-bit grid + CIELAB K-Means palette
        t1 = time.perf_counter()
        hybrid_res = self.post_quantizer.convert(cut_raw)
        hybrid_ms = cut_ms + (time.perf_counter() - t1) * 1000.0

        ref_arr = np.array(
            cropped.resize((self.output_size, self.output_size), Image.Resampling.LANCZOS)
        )
        cut_ssim = compute_ssim(ref_arr, np.array(cut_raw_upscaled))
        hybrid_ssim = compute_ssim(ref_arr, np.array(hybrid_res.pixel_art_upscaled))

        return NeuralResult(
            cropped_input=cropped,
            cut_raw_upscaled=cut_raw_upscaled,
            hybrid_native=hybrid_res.pixel_art_native,
            hybrid_upscaled=hybrid_res.pixel_art_upscaled,
            cut_runtime_ms=cut_ms,
            hybrid_runtime_ms=hybrid_ms,
            cut_ssim=cut_ssim,
            hybrid_ssim=hybrid_ssim,
            device=str(self.device),
        )


def build_four_way_sheet(
    baseline_res: BaselineResult,
    neural_res: NeuralResult,
) -> Image.Image:
    """Create a 4-panel comparison: Original | Classical ML | PyTorch CUT | Hybrid."""
    size = baseline_res.pixel_art_upscaled.size[0]
    panels = [
        ("1. Original", baseline_res.cropped_input.resize((size, size), Image.Resampling.LANCZOS)),
        (
            f"2. Classical ML ({baseline_res.metrics.grid_size}px, K={baseline_res.metrics.unique_colors})",
            baseline_res.pixel_art_upscaled,
        ),
        ("3. PyTorch CUT (Raw 128px)", neural_res.cut_raw_upscaled),
        ("4. Hybrid (CUT + CIELAB K-Means)", neural_res.hybrid_upscaled),
    ]

    pad = 16
    header_h = 34
    canvas_w = size * 4 + pad * 5
    canvas_h = header_h + size + pad * 2

    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)

    for idx, (title, img) in enumerate(panels):
        x0 = pad + idx * (size + pad)
        draw.text((x0, 10), title, fill=(235, 235, 240))
        canvas.paste(img, (x0, header_h))

    return canvas
