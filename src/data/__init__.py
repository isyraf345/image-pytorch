"""Lean Bronze -> Silver -> Gold Data Engineering pipeline for Portrait -> 16-bit Pixel Art."""

from .medallion import MedallionConfig, MedallionReport, run_medallion_pipeline
from .pca_filter import PCAResult, detect_pca_outliers
from .quality import ImageQualityRecord, extract_quality_and_descriptor

__all__ = [
    "MedallionConfig",
    "MedallionReport",
    "run_medallion_pipeline",
    "PCAResult",
    "detect_pca_outliers",
    "ImageQualityRecord",
    "extract_quality_and_descriptor",
]
