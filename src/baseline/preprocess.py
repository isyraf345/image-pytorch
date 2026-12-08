"""Portrait preprocessing: face-centered square crop and edge-preserving smoothing."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

try:
    import cv2

    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False


def crop_portrait_square(
    image: Image.Image,
    face_padding: float = 0.45,
) -> tuple[Image.Image, bool]:
    """Crop a portrait into a centered square, prioritizing detected face bounds.

    Uses OpenCV's Haar frontal-face cascade when available; falls back cleanly
    to an upper-center square crop (which is standard for portraits).

    Returns:
        cropped_image: Square RGB PIL Image.
        face_detected: True if a face bounding box guided the crop.
    """
    rgb = image.convert("RGB")
    w, h = rgb.size

    if _HAS_CV2 and hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        try:
            gray = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2GRAY)
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            detector = cv2.CascadeClassifier(cascade_path)
            faces = detector.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(max(32, min(w, h) // 8), max(32, min(w, h) // 8)),
            )
            if len(faces) > 0:
                # Pick the largest detected face
                x, y, fw, fh = max(faces, key=lambda box: box[2] * box[3])
                cx = x + fw / 2.0
                cy = y + fh * 0.46  # Slightly above center to include hair/top of head
                side = max(fw, fh) * (1.0 + 2.0 * face_padding)
                side = min(side, float(min(w, h)))

                left = int(round(np.clip(cx - side / 2.0, 0, w - side)))
                top = int(round(np.clip(cy - side / 2.0, 0, h - side)))
                right = int(round(left + side))
                bottom = int(round(top + side))
                return rgb.crop((left, top, right, bottom)), True
        except Exception:
            pass

    # Fallback: upper-center square crop
    side = min(w, h)
    left = (w - side) // 2
    top = max(0, int((h - side) * 0.25))
    return rgb.crop((left, top, left + side, top + side)), False


def smooth_preserving_edges(
    image: Image.Image,
    diameter: int = 7,
    sigma_color: float = 45.0,
    sigma_space: float = 45.0,
) -> Image.Image:
    """Apply edge-preserving bilateral smoothing to remove noisy skin/background texture.

    Falls back to a mild PIL MedianFilter if OpenCV is not installed.
    """
    arr = np.array(image.convert("RGB"))
    if _HAS_CV2 and hasattr(cv2, "bilateralFilter"):
        smoothed = cv2.bilateralFilter(
            arr, d=diameter, sigmaColor=sigma_color, sigmaSpace=sigma_space
        )
        return Image.fromarray(smoothed)
    return image.convert("RGB").filter(ImageFilter.MedianFilter(size=3))
