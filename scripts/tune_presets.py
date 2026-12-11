"""Grid-search preset hyperparameters for Classical ML and Hybrid v2 modes.

Examples:
    python scripts/tune_presets.py --demo
    python scripts/tune_presets.py --input path/to/portrait.jpg
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_baseline import create_synthetic_portrait
from src.baseline import BaselineConfig, PixelArtBaseline
from src.neural import CUTPortraitConverter


def build_contact_sheet(
    items: list[tuple[str, Image.Image]],
    cols: int = 4,
    tile_size: int = 256,
) -> Image.Image:
    rows = (len(items) + cols - 1) // cols
    pad = 12
    header_h = 26
    canvas_w = cols * tile_size + (cols + 1) * pad
    canvas_h = rows * (tile_size + header_h + pad) + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (22, 24, 30))
    draw = ImageDraw.Draw(canvas)

    for idx, (label, img) in enumerate(items):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_size + pad)
        y0 = pad + r * (tile_size + header_h + pad)
        draw.text((x0, y0), label, fill=(235, 235, 240))
        resized = img.resize((tile_size, tile_size), Image.Resampling.NEAREST)
        canvas.paste(resized, (x0, y0 + header_h))
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep presets for Classical ML & Hybrid v2.")
    parser.add_argument("--input", type=Path, help="Portrait image to tune on.")
    parser.add_argument("--demo", action="store_true", help="Run sweep on synthetic portrait.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "models" / "cut_portrait2pixel_v2.pt",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "tuning",
    )
    args = parser.parse_args()
    if not args.input and not args.demo:
        print("Provide --input <portrait> or --demo.")
        sys.exit(1)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    image = create_synthetic_portrait(512) if args.demo else Image.open(args.input).convert("RGB")

    # --- 1. Classical ML sweep ---
    classical_grid = [
        (64, 12, 0.0),
        (64, 16, 0.0),
        (64, 16, 4.0),
        (64, 16, 6.0),
        (64, 24, 4.0),
        (64, 24, 6.0),
        (96, 16, 4.0),
        (96, 24, 4.0),
    ]
    classical_rows = []
    classical_tiles = []
    for grid, colors, dither in classical_grid:
        res = PixelArtBaseline(
            BaselineConfig(grid_size=grid, num_colors=colors, dither_strength=dither)
        ).convert(image)
        row = {
            "grid_size": grid,
            "num_colors": colors,
            "dither_strength": dither,
            "ssim": round(res.metrics.ssim, 4),
            "mean_delta_e": round(res.metrics.mean_delta_e, 3),
            "runtime_ms": round(res.metrics.runtime_ms, 1),
        }
        classical_rows.append(row)
        classical_tiles.append(
            (f"{grid}px K={colors} d={dither:.0f} | SSIM {row['ssim']:.3f}", res.pixel_art_upscaled)
        )

    build_contact_sheet(classical_tiles, cols=4).save(args.output_dir / "classical_sweep.png")

    # --- 2. Hybrid v2 sweep ---
    hybrid_rows = []
    hybrid_tiles = []
    if args.checkpoint.exists():
        converter = CUTPortraitConverter(checkpoint_path=args.checkpoint)
        hybrid_grid = [
            (64, 12, 0.0),
            (64, 16, 0.0),
            (64, 16, 3.0),
            (64, 16, 4.0),
            (64, 24, 2.0),
            (64, 24, 4.0),
            (96, 16, 2.0),
            (96, 24, 2.0),
        ]
        for grid, colors, dither in hybrid_grid:
            converter.post_quantizer = PixelArtBaseline(
                BaselineConfig(
                    grid_size=grid,
                    output_size=512,
                    num_colors=colors,
                    dither_strength=dither,
                    smooth_before_quant=False,
                )
            )
            res = converter.convert(image)
            row = {
                "grid_size": grid,
                "num_colors": colors,
                "dither_strength": dither,
                "hybrid_ssim": round(res.hybrid_ssim, 4),
                "cut_ssim": round(res.cut_ssim, 4),
                "runtime_ms": round(res.hybrid_runtime_ms, 1),
            }
            hybrid_rows.append(row)
            hybrid_tiles.append(
                (f"{grid}px K={colors} d={dither:.0f} | SSIM {row['hybrid_ssim']:.3f}", res.hybrid_upscaled)
            )
        build_contact_sheet(hybrid_tiles, cols=4).save(args.output_dir / "hybrid_sweep.png")

    summary = {"classical": classical_rows, "hybrid_v2": hybrid_rows}
    (args.output_dir / "sweep_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
