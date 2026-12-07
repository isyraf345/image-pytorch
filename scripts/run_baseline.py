"""CLI runner for the Classical ML Portrait -> 16-bit Pixel Art baseline.

Examples:
    python scripts/run_baseline.py --demo
    python scripts/run_baseline.py --input path/to/portrait.jpg --grid 64 --colors 16
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# Ensure project root is on sys.path when invoked as a script
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline import BaselineConfig, PixelArtBaseline


def create_synthetic_portrait(size: int = 512) -> Image.Image:
    """Generate a smooth shaded synthetic portrait for quick local smoke-testing."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / size
    bg_r = np.clip(40 + 50 * y, 0, 255)
    bg_g = np.clip(58 + 45 * (1.0 - x), 0, 255)
    bg_b = np.clip(85 + 60 * y, 0, 255)
    bg = np.stack([bg_r, bg_g, bg_b], axis=-1).astype(np.uint8)
    img = Image.fromarray(bg, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Shoulders / jacket
    draw.ellipse([size * 0.14, size * 0.68, size * 0.86, size * 1.15], fill=(56, 72, 96))
    # Neck
    draw.rectangle([size * 0.42, size * 0.58, size * 0.58, size * 0.76], fill=(214, 168, 138))
    # Hair back
    draw.ellipse([size * 0.22, size * 0.12, size * 0.78, size * 0.68], fill=(48, 34, 28))
    # Face oval
    draw.ellipse([size * 0.28, size * 0.20, size * 0.72, size * 0.68], fill=(235, 192, 162))
    # Subtle cheek blush & nose shadow
    draw.ellipse([size * 0.31, size * 0.45, size * 0.41, size * 0.52], fill=(224, 162, 142))
    draw.ellipse([size * 0.59, size * 0.45, size * 0.69, size * 0.52], fill=(224, 162, 142))
    # Hair bangs
    draw.chord([size * 0.25, size * 0.14, size * 0.75, size * 0.44], 180, 360, fill=(58, 40, 32))
    # Eyes
    draw.ellipse([size * 0.36, size * 0.38, size * 0.44, size * 0.44], fill=(38, 32, 34))
    draw.ellipse([size * 0.56, size * 0.38, size * 0.64, size * 0.44], fill=(38, 32, 34))
    draw.ellipse([size * 0.38, size * 0.39, size * 0.40, size * 0.41], fill=(245, 245, 250))
    draw.ellipse([size * 0.58, size * 0.39, size * 0.60, size * 0.41], fill=(245, 245, 250))
    # Smile
    draw.arc([size * 0.42, size * 0.50, size * 0.58, size * 0.59], 15, 165, fill=(140, 72, 68), width=5)

    return img.filter(ImageFilter.GaussianBlur(radius=2.5))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Classical ML (CIELAB K-Means++) Portrait -> 16-bit Pixel Art baseline."
    )
    parser.add_argument("--input", type=Path, help="Path to an input portrait image.")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Generate a synthetic portrait to test the pipeline without an input file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "baseline",
        help="Directory to save pixel art, comparison sheet, and metrics.json.",
    )
    parser.add_argument("--grid", type=int, default=64, help="Native pixel grid size (e.g., 64 or 128).")
    parser.add_argument("--colors", type=int, default=16, help="Number of K-Means palette colors.")
    parser.add_argument(
        "--dither",
        type=float,
        default=6.0,
        help="4x4 Bayer dithering strength in CIELAB units (0 disables dithering).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for K-Means++.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input and not args.demo:
        print("Please provide --input <path_to_portrait> or pass --demo to run on a synthetic portrait.")
        sys.exit(1)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    config = BaselineConfig(
        grid_size=args.grid,
        num_colors=args.colors,
        dither_strength=args.dither,
        seed=args.seed,
    )
    pipeline = PixelArtBaseline(config)

    if args.demo:
        image = create_synthetic_portrait()
        stem = "demo_portrait"
        image.save(args.output_dir / f"{stem}_input.png")
        result = pipeline.convert(image)
    else:
        stem = args.input.stem
        result = pipeline.convert_file(args.input)

    native_path = args.output_dir / f"{stem}_pixel_{args.grid}px.png"
    upscaled_path = args.output_dir / f"{stem}_pixel_upscaled.png"
    compare_path = args.output_dir / f"{stem}_comparison.png"
    metrics_path = args.output_dir / f"{stem}_metrics.json"

    result.pixel_art_native.save(native_path)
    result.pixel_art_upscaled.save(upscaled_path)
    result.build_comparison_sheet().save(compare_path)
    metrics_path.write_text(json.dumps(result.metrics.to_dict(), indent=2), encoding="utf-8")

    print("Saved outputs:")
    print(f"  Native pixel art : {native_path}")
    print(f"  Upscaled preview : {upscaled_path}")
    print(f"  Comparison sheet : {compare_path}")
    print(f"  Metrics JSON     : {metrics_path}")
    print("\nMetrics:")
    print(json.dumps(result.metrics.to_dict(), indent=2))


if __name__ == "__main__":
    main()
