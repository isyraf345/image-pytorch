"""FastAPI ML serving backend for Portrait -> 16-bit Pixel Art.

Run locally (accessible from your phone on the same Wi-Fi):
    uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, ImageOps
from pydantic import BaseModel

from src.baseline import BaselineConfig, PixelArtBaseline
from src.neural import CUTPortraitConverter

from .telemetry import TelemetryStore

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"
MODELS_DIR = PROJECT_ROOT / "models"
TELEMETRY_DB = PROJECT_ROOT / "data" / "telemetry.db"

app = FastAPI(
    title="Portrait -> 16-bit Pixel Art API",
    description="Hybrid ML serving backend (Classical CIELAB K-Means++ & PyTorch CUT) with SQLite telemetry.",
    version="1.0.0",
)

# Allow mobile apps (Expo / Flutter) and local web clients to connect cleanly
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

telemetry = TelemetryStore(TELEMETRY_DB)

# Empirically tuned default presets per ML mode (from scripts/tune_presets.py)
MODE_PRESETS: dict[str, dict[str, int | float | bool]] = {
    "classical": {
        "grid_size": 64,
        "num_colors": 16,
        "dither_strength": 4.0,
        "uses_quant_controls": True,
    },
    "hybrid": {
        "grid_size": 64,
        "num_colors": 16,
        "dither_strength": 0.0,
        "uses_quant_controls": True,
    },
    "cut": {
        "grid_size": 128,
        "num_colors": 16,
        "dither_strength": 0.0,
        "uses_quant_controls": False,
    },
}

# Discover available PyTorch checkpoints (prefer v2 over v1)
_MODEL_CANDIDATES: list[tuple[str, Path]] = [
    ("cut_v2", MODELS_DIR / "cut_portrait2pixel_v2.pt"),
    ("cut_v1", MODELS_DIR / "cut_portrait2pixel.pt"),
]
_LOADED_CONVERTERS: dict[str, CUTPortraitConverter] = {}
_DEFAULT_NEURAL_VERSION: str | None = None

for _ver, _path in _MODEL_CANDIDATES:
    if _path.exists():
        _LOADED_CONVERTERS[_ver] = CUTPortraitConverter(checkpoint_path=_path)
        if _DEFAULT_NEURAL_VERSION is None:
            _DEFAULT_NEURAL_VERSION = _ver


def _image_to_base64_png(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _rgb_to_hex(rgb_row) -> str:
    return "#{:02x}{:02x}{:02x}".format(int(rgb_row[0]), int(rgb_row[1]), int(rgb_row[2]))


class FeedbackRequest(BaseModel):
    job_id: str
    rating: Literal["up", "down"]
    note: str | None = None


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    modes = ["classical"]
    if _DEFAULT_NEURAL_VERSION is not None:
        modes.extend(["cut", "hybrid"])
    device = (
        str(_LOADED_CONVERTERS[_DEFAULT_NEURAL_VERSION].device)
        if _DEFAULT_NEURAL_VERSION
        else "cpu"
    )
    return {
        "status": "ok",
        "device": device,
        "default_neural_version": _DEFAULT_NEURAL_VERSION,
        "available_neural_versions": list(_LOADED_CONVERTERS.keys()),
        "available_modes": modes,
        "presets": MODE_PRESETS,
    }


@app.post("/convert")
async def convert_portrait(
    file: UploadFile = File(...),
    mode: Literal["classical", "cut", "hybrid"] = Form("classical"),
    model_version: str | None = Form(None),
    grid_size: int | None = Form(None),
    num_colors: int | None = Form(None),
    dither_strength: float | None = Form(None),
) -> dict:
    preset = MODE_PRESETS[mode]
    grid_size = int(preset["grid_size"]) if grid_size is None else grid_size
    num_colors = int(preset["num_colors"]) if num_colors is None else num_colors
    dither_strength = float(preset["dither_strength"]) if dither_strength is None else dither_strength
    if grid_size not in (32, 64, 96, 128):
        raise HTTPException(status_code=400, detail="grid_size must be one of 32, 64, 96, 128.")
    if not (4 <= num_colors <= 32):
        raise HTTPException(status_code=400, detail="num_colors must be between 4 and 32.")
    if not (0.0 <= dither_strength <= 15.0):
        raise HTTPException(status_code=400, detail="dither_strength must be between 0 and 15.")

    raw_bytes = await file.read()
    try:
        img = Image.open(io.BytesIO(raw_bytes))
        # Respect phone EXIF orientation so selfies aren't rotated sideways!
        img = ImageOps.exif_transpose(img).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    in_w, in_h = img.size

    if mode == "classical":
        baseline = PixelArtBaseline(
            BaselineConfig(
                grid_size=grid_size,
                num_colors=num_colors,
                dither_strength=dither_strength,
            )
        )
        res = baseline.convert(img)
        job_id = telemetry.log_conversion(
            mode="classical",
            model_version="cielab_kmeans_v1",
            input_width=in_w,
            input_height=in_h,
            grid_size=grid_size,
            num_colors=num_colors,
            dither_strength=dither_strength,
            runtime_ms=res.metrics.runtime_ms,
            ssim=res.metrics.ssim,
            mean_delta_e=res.metrics.mean_delta_e,
        )
        return {
            "job_id": job_id,
            "mode": "classical",
            "model_version": "cielab_kmeans_v1",
            "image_base64": _image_to_base64_png(res.pixel_art_upscaled),
            "native_base64": _image_to_base64_png(res.pixel_art_native),
            "palette_hex": [_rgb_to_hex(c) for c in res.palette_rgb],
            "metrics": res.metrics.to_dict(),
        }

    # Neural modes: "cut" or "hybrid"
    chosen_ver = model_version or _DEFAULT_NEURAL_VERSION
    if chosen_ver is None or chosen_ver not in _LOADED_CONVERTERS:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Neural model '{chosen_ver}' is not loaded. "
                f"Available: {list(_LOADED_CONVERTERS.keys())}"
            ),
        )

    converter = _LOADED_CONVERTERS[chosen_ver]
    converter.post_quantizer = PixelArtBaseline(
        BaselineConfig(
            grid_size=grid_size,
            output_size=512,
            num_colors=num_colors,
            dither_strength=dither_strength,
            smooth_before_quant=False,
        )
    )
    res = converter.convert(img)

    if mode == "cut":
        out_img = res.cut_raw_upscaled
        native_img = res.cut_raw_upscaled
        runtime_ms = res.cut_runtime_ms
        ssim = res.cut_ssim
    else:
        out_img = res.hybrid_upscaled
        native_img = res.hybrid_native
        runtime_ms = res.hybrid_runtime_ms
        ssim = res.hybrid_ssim

    job_id = telemetry.log_conversion(
        mode=mode,
        model_version=chosen_ver,
        input_width=in_w,
        input_height=in_h,
        grid_size=grid_size,
        num_colors=num_colors,
        dither_strength=dither_strength,
        runtime_ms=runtime_ms,
        ssim=ssim,
    )
    return {
        "job_id": job_id,
        "mode": mode,
        "model_version": chosen_ver,
        "image_base64": _image_to_base64_png(out_img),
        "native_base64": _image_to_base64_png(native_img),
        "palette_hex": [],
        "metrics": {
            "runtime_ms": round(runtime_ms, 2),
            "ssim": round(ssim, 4),
            "device": res.device,
        },
    }


@app.post("/feedback")
def submit_feedback(payload: FeedbackRequest) -> dict:
    updated = telemetry.record_feedback(
        job_id=payload.job_id,
        rating=payload.rating,
        note=payload.note,
    )
    if not updated:
        raise HTTPException(status_code=404, detail=f"Unknown job_id '{payload.job_id}'.")
    return {"status": "recorded", "job_id": payload.job_id, "rating": payload.rating}


@app.get("/stats")
def get_stats() -> dict:
    return telemetry.get_summary_stats()
