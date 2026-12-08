"""CLI runner for the Bronze -> Silver -> Gold portrait Data Engineering pipeline.

Examples:
    python scripts/run_data_pipeline.py --demo
    python scripts/run_data_pipeline.py --domain-a data/bronze/domain_A_real --domain-b data/bronze/domain_B_pixel
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_baseline import create_synthetic_portrait
from src.baseline import BaselineConfig, PixelArtBaseline
from src.data import MedallionConfig, run_medallion_pipeline


def create_demo_bronze(bronze_root: Path, n_clean: int = 24) -> tuple[Path, Path]:
    """Generate a tiny Bronze dataset with intentional duplicates, blur, dark & PCA outliers."""
    dir_a = bronze_root / "domain_A_real"
    dir_b = bronze_root / "domain_B_pixel"
    dir_a.mkdir(parents=True, exist_ok=True)
    dir_b.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    base_portrait = create_synthetic_portrait(128)
    quantizer = PixelArtBaseline(BaselineConfig(grid_size=64, output_size=128, num_colors=16))

    for i in range(n_clean):
        arr = np.array(base_portrait, dtype=np.float32)
        shift = rng.uniform(-18.0, 18.0, size=(1, 1, 3))
        noise = rng.normal(0.0, 4.0, size=arr.shape)
        img_a = Image.fromarray(np.clip(arr + shift + noise, 0, 255).astype(np.uint8))
        img_a.save(dir_a / f"clean_{i:03d}.png")

        img_b = quantizer.convert(img_a).pixel_art_upscaled
        img_b.save(dir_b / f"clean_{i:03d}.png")

    # Inject realistic data quality defects into Domain A
    # 1. Exact duplicate
    (dir_a / "clean_000.png").replace(dir_a / "clean_000.png")
    Image.open(dir_a / "clean_000.png").save(dir_a / "defect_duplicate.png")
    # 2. Severely blurry image
    base_portrait.filter(ImageFilter.GaussianBlur(radius=9)).save(dir_a / "defect_blurry.png")
    # 3. Underexposed (too dark) image
    dark = Image.fromarray((np.array(base_portrait) * 0.08).astype(np.uint8))
    dark.save(dir_a / "defect_dark.png")
    # 4. High-contrast extreme color/pattern outlier (caught by SVD/PCA)
    checker = np.indices((128, 128)).sum(axis=0) % 2
    outlier = np.zeros((128, 128, 3), dtype=np.uint8)
    outlier[checker == 0] = [255, 0, 220]
    outlier[checker == 1] = [0, 255, 40]
    Image.fromarray(outlier).save(dir_a / "defect_pca_outlier.png")

    return dir_a, dir_b


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Bronze -> Silver -> Gold portrait Data Engineering pipeline."
    )
    parser.add_argument("--domain-a", type=Path, help="Bronze folder for Domain A (real portraits).")
    parser.add_argument("--domain-b", type=Path, help="Bronze folder for Domain B (pixel portraits).")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "medallion",
        help="Root folder for Gold dataset splits and catalog.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Generate synthetic Bronze images with injected defects to test all Silver filters.",
    )
    parser.add_argument("--img-size", type=int, default=128, help="Output Gold image size.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.demo:
        demo_root = PROJECT_ROOT / "outputs" / "de_demo"
        dir_a, dir_b = create_demo_bronze(demo_root / "bronze")
        out_root = demo_root / "medallion"
    else:
        if not args.domain_a or not args.domain_b:
            print("Provide --domain-a and --domain-b, or pass --demo.")
            sys.exit(1)
        dir_a, dir_b = args.domain_a, args.domain_b
        out_root = args.output_root

    cfg = MedallionConfig(
        bronze_domain_a=dir_a,
        bronze_domain_b=dir_b,
        output_root=out_root,
        img_size=args.img_size,
    )
    report = run_medallion_pipeline(cfg)
    print("Bronze -> Silver -> Gold Pipeline Report:")
    print(json.dumps(report.to_dict(), indent=2))


if __name__ == "__main__":
    main()
