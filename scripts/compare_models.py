"""Compare Original vs. Classical ML vs. PyTorch CUT vs. Hybrid (CUT + K-Means) locally.

Examples:
    python scripts/compare_models.py --input path/to/portrait.jpg
    python scripts/compare_models.py --input path/to/portrait.jpg --checkpoint models/cut_portrait2pixel.pt
    python scripts/compare_models.py --demo --untrained-smoke-test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_baseline import create_synthetic_portrait
from src.baseline import BaselineConfig, PixelArtBaseline
from src.neural import CUTPortraitConverter, build_four_way_sheet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a 4-way local comparison: Original | Classical ML | PyTorch CUT | Hybrid."
    )
    parser.add_argument("--input", type=Path, help="Path to an input portrait image.")
    parser.add_argument("--demo", action="store_true", help="Use a synthetic demo portrait.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "models" / "cut_portrait2pixel.pt",
        help="Path to the trained PyTorch CUT generator weights (.pt).",
    )
    parser.add_argument(
        "--untrained-smoke-test",
        action="store_true",
        help="Skip loading checkpoint weights (only for verifying the code pipeline).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "compare",
        help="Directory to save the 4-way comparison sheet and metrics JSON.",
    )
    parser.add_argument("--grid", type=int, default=64, help="Pixel grid size for Classical ML & Hybrid.")
    parser.add_argument("--colors", type=int, default=16, help="Palette size K for CIELAB K-Means++.")
    parser.add_argument("--dither", type=float, default=6.0, help="Bayer dither strength for Classical ML.")
    parser.add_argument("--hybrid-dither", type=float, default=4.0, help="Bayer dither strength for Hybrid.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input and not args.demo:
        print("Provide --input <path_to_portrait> or pass --demo.")
        sys.exit(1)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.demo:
        image = create_synthetic_portrait()
        stem = "demo_portrait"
    else:
        with Image.open(args.input) as img:
            image = img.copy()
        stem = args.input.stem

    baseline = PixelArtBaseline(
        BaselineConfig(
            grid_size=args.grid,
            num_colors=args.colors,
            dither_strength=args.dither,
        )
    )
    ckpt_path = None if args.untrained_smoke_test else args.checkpoint
    converter = CUTPortraitConverter(
        checkpoint_path=ckpt_path,
        hybrid_grid_size=args.grid,
        hybrid_colors=args.colors,
        hybrid_dither=args.hybrid_dither,
    )

    baseline_res = baseline.convert(image)
    neural_res = converter.convert(image)

    sheet = build_four_way_sheet(baseline_res, neural_res)
    sheet_path = args.output_dir / f"{stem}_4way_comparison.png"
    hybrid_path = args.output_dir / f"{stem}_hybrid_{args.grid}px.png"
    metrics_path = args.output_dir / f"{stem}_compare_metrics.json"

    sheet.save(sheet_path)
    neural_res.hybrid_native.save(hybrid_path)

    report = {
        "checkpoint": str(ckpt_path) if ckpt_path else "untrained_smoke_test",
        "classical_baseline": baseline_res.metrics.to_dict(),
        "neural_and_hybrid": neural_res.to_metrics_dict(),
    }
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("Saved comparison outputs:")
    print(f"  4-way sheet  : {sheet_path}")
    print(f"  Hybrid native: {hybrid_path}")
    print(f"  Metrics JSON : {metrics_path}")
    print("\nMetrics:")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
