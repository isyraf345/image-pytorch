"""Bronze -> Silver -> Gold Medallion ETL pipeline with Parquet & DuckDB catalog."""

from __future__ import annotations

import csv
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .pca_filter import detect_pca_outliers
from .quality import ImageQualityRecord, extract_quality_and_descriptor

try:
    import pandas as pd

    _HAS_PANDAS = True
except ImportError:
    _HAS_PANDAS = False

try:
    import duckdb

    _HAS_DUCKDB = True
except ImportError:
    _HAS_DUCKDB = False

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


@dataclass
class MedallionConfig:
    """Thresholds and settings for Bronze -> Silver -> Gold portrait curation."""

    bronze_domain_a: Path
    bronze_domain_b: Path
    output_root: Path
    img_size: int = 128
    min_resolution: int = 64
    min_sharpness_a: float = 18.0
    min_sharpness_b: float = 8.0
    min_luminance: float = 25.0
    max_luminance: float = 235.0
    min_contrast: float = 16.0
    pca_components: int = 16
    pca_max_outlier_fraction: float = 0.08
    pca_z_threshold: float = 2.5
    val_fraction: float = 0.10
    seed: int = 42


@dataclass
class MedallionReport:
    """Structured summary of images kept and dropped at every stage."""

    domain_a_bronze: int
    domain_a_gold: int
    domain_b_bronze: int
    domain_b_gold: int
    drop_reasons: dict[str, int]
    manifest_path: str
    duckdb_path: str | None
    gold_root: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _list_images(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
    )


def _curate_domain(
    raw_dir: Path,
    domain: str,
    cfg: MedallionConfig,
) -> tuple[list[dict[str, Any]], int]:
    """Run Bronze scan -> Silver quality + dedup + PCA outlier filter for one domain."""
    paths = _list_images(raw_dir)
    min_sharp = cfg.min_sharpness_a if domain == "domain_A_real" else cfg.min_sharpness_b

    rows: list[dict[str, Any]] = []
    valid_records: list[tuple[int, ImageQualityRecord]] = []
    seen_hashes: set[str] = set()

    for path in paths:
        rec = extract_quality_and_descriptor(path, domain=domain, eval_size=cfg.img_size)
        if rec is None:
            rows.append(
                {
                    "domain": domain,
                    "source_path": str(path),
                    "status": "dropped",
                    "drop_reason": "corrupt_image",
                }
            )
            continue

        drop_reason = ""
        if min(rec.width, rec.height) < cfg.min_resolution:
            drop_reason = "low_resolution"
        elif rec.dhash in seen_hashes:
            drop_reason = "duplicate_dhash"
        elif rec.sharpness < min_sharp:
            drop_reason = "too_blurry"
        elif rec.mean_luminance < cfg.min_luminance:
            drop_reason = "too_dark"
        elif rec.mean_luminance > cfg.max_luminance:
            drop_reason = "too_bright"
        elif rec.rms_contrast < cfg.min_contrast:
            drop_reason = "low_contrast"

        row_idx = len(rows)
        row: dict[str, Any] = {
            "domain": domain,
            "source_path": rec.source_path,
            "width": rec.width,
            "height": rec.height,
            "dhash": rec.dhash,
            "sharpness": round(rec.sharpness, 3),
            "mean_luminance": round(rec.mean_luminance, 3),
            "rms_contrast": round(rec.rms_contrast, 3),
            "border_clutter": round(rec.border_clutter, 3),
            "pc1": None,
            "pc2": None,
            "pca_outlier_score": None,
            "status": "dropped" if drop_reason else "silver_candidate",
            "drop_reason": drop_reason,
            "split": "",
            "gold_path": "",
        }
        rows.append(row)

        if not drop_reason:
            seen_hashes.add(rec.dhash)
            valid_records.append((row_idx, rec))

    # --- Silver Stage 2: SVD/PCA Outlier Filtering ---
    if valid_records:
        descriptors = np.stack([rec.descriptor for _, rec in valid_records], axis=0)
        pca_res = detect_pca_outliers(
            descriptors,
            n_components=cfg.pca_components,
            max_outlier_fraction=cfg.pca_max_outlier_fraction,
            z_threshold=cfg.pca_z_threshold,
        )
        for i, (row_idx, _) in enumerate(valid_records):
            rows[row_idx]["pc1"] = round(float(pca_res.coords_2d[i, 0]), 4)
            rows[row_idx]["pc2"] = round(float(pca_res.coords_2d[i, 1]), 4)
            rows[row_idx]["pca_outlier_score"] = round(float(pca_res.outlier_scores[i]), 4)
            if bool(pca_res.is_outlier[i]):
                rows[row_idx]["status"] = "dropped"
                rows[row_idx]["drop_reason"] = "pca_outlier"
            else:
                rows[row_idx]["status"] = "gold"

    return rows, len(paths)


def _materialize_gold(
    rows: list[dict[str, Any]],
    domain: str,
    gold_root: Path,
    img_size: int,
    val_fraction: float,
    seed: int,
) -> int:
    """Deterministically split Gold rows into train/val and save standardized PNGs."""
    gold_indices = [i for i, r in enumerate(rows) if r["status"] == "gold"]
    rng = random.Random(seed)
    rng.shuffle(gold_indices)

    n_val = max(1, int(round(len(gold_indices) * val_fraction))) if len(gold_indices) > 1 else 0
    val_set = set(gold_indices[:n_val])
    resample = (
        Image.Resampling.NEAREST
        if domain == "domain_B_pixel"
        else Image.Resampling.LANCZOS
    )

    for count, idx in enumerate(gold_indices):
        split = "val" if idx in val_set else "train"
        out_dir = gold_root / split / domain
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{count:05d}.png"

        with Image.open(rows[idx]["source_path"]) as img:
            img.convert("RGB").resize((img_size, img_size), resample).save(out_path)

        rows[idx]["split"] = split
        rows[idx]["gold_path"] = str(out_path)

    return len(gold_indices)


def _write_catalog(
    all_rows: list[dict[str, Any]],
    catalog_dir: Path,
) -> tuple[str, str | None]:
    """Persist metadata manifest (Parquet if available, else CSV) and DuckDB catalog."""
    catalog_dir.mkdir(parents=True, exist_ok=True)
    manifest_path: Path

    if _HAS_PANDAS:
        df = pd.DataFrame(all_rows)
        try:
            manifest_path = catalog_dir / "dataset_manifest.parquet"
            df.to_parquet(manifest_path, index=False)
        except Exception:
            manifest_path = catalog_dir / "dataset_manifest.csv"
            df.to_csv(manifest_path, index=False)
    else:
        manifest_path = catalog_dir / "dataset_manifest.csv"
        fieldnames = list(all_rows[0].keys()) if all_rows else ["domain", "status"]
        with open(manifest_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_rows)

    duckdb_path_str: str | None = None
    if _HAS_DUCKDB:
        db_path = catalog_dir / "catalog.duckdb"
        con = duckdb.connect(str(db_path))
        if manifest_path.suffix == ".parquet":
            con.execute(
                f"CREATE OR REPLACE TABLE images AS SELECT * FROM read_parquet('{manifest_path.as_posix()}')"
            )
        else:
            con.execute(
                f"CREATE OR REPLACE TABLE images AS SELECT * FROM read_csv_auto('{manifest_path.as_posix()}')"
            )
        con.execute(
            """
            CREATE OR REPLACE VIEW domain_summary AS
            SELECT
                domain,
                status,
                drop_reason,
                COUNT(*) AS n_images,
                ROUND(AVG(sharpness), 2) AS avg_sharpness,
                ROUND(AVG(mean_luminance), 2) AS avg_luminance,
                ROUND(AVG(pca_outlier_score), 3) AS avg_pca_score
            FROM images
            GROUP BY domain, status, drop_reason
            ORDER BY domain, status, n_images DESC
            """
        )
        con.close()
        duckdb_path_str = str(db_path)

    return str(manifest_path), duckdb_path_str


def run_medallion_pipeline(cfg: MedallionConfig) -> MedallionReport:
    """Execute the full Bronze -> Silver -> Gold portrait curation pipeline."""
    gold_root = cfg.output_root / "gold"
    catalog_dir = cfg.output_root / "catalog"

    rows_a, bronze_a = _curate_domain(cfg.bronze_domain_a, "domain_A_real", cfg)
    rows_b, bronze_b = _curate_domain(cfg.bronze_domain_b, "domain_B_pixel", cfg)

    gold_a = _materialize_gold(
        rows_a, "domain_A_real", gold_root, cfg.img_size, cfg.val_fraction, cfg.seed
    )
    gold_b = _materialize_gold(
        rows_b, "domain_B_pixel", gold_root, cfg.img_size, cfg.val_fraction, cfg.seed + 1
    )

    all_rows = rows_a + rows_b
    drop_reasons: dict[str, int] = {}
    for r in all_rows:
        if r["status"] == "dropped":
            reason = r.get("drop_reason") or "unknown"
            drop_reasons[reason] = drop_reasons.get(reason, 0) + 1

    manifest_path, duckdb_path = _write_catalog(all_rows, catalog_dir)

    report = MedallionReport(
        domain_a_bronze=bronze_a,
        domain_a_gold=gold_a,
        domain_b_bronze=bronze_b,
        domain_b_gold=gold_b,
        drop_reasons=drop_reasons,
        manifest_path=manifest_path,
        duckdb_path=duckdb_path,
        gold_root=str(gold_root),
    )
    (catalog_dir / "pipeline_report.json").write_text(
        json.dumps(report.to_dict(), indent=2), encoding="utf-8"
    )
    return report
