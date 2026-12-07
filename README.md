# Portrait -> 16-bit Pixel Art (Hybrid ML)

A hybrid ML project comparing a **from-scratch Classical ML baseline** (CIELAB K-Means++ color quantization + 4×4 Bayer ordered dithering) against a **custom-trained PyTorch neural model** (CUT — Contrastive Unpaired Translation, trained on Google Colab).

## Project Structure

```text
├── src/
│   └── baseline/
│       ├── preprocess.py   # Portrait square crop & edge-preserving smoothing
│       ├── quantizer.py    # sRGB <-> CIELAB math, K-Means++ in NumPy, Bayer dithering
│       ├── metrics.py      # CIE76 Delta-E perceptual error & SSIM
│       └── pipeline.py     # End-to-end PixelArtBaseline + comparison sheet builder
├── scripts/
│   └── run_baseline.py     # CLI runner for any portrait or --demo
└── requirements.txt
```

## Quick Start (Step 1: Classical ML Baseline)

Run a quick smoke test on a synthetic portrait:

```bash
python scripts/run_baseline.py --demo
```

Run on your own portrait image:

```bash
python scripts/run_baseline.py --input path/to/portrait.jpg --grid 64 --colors 16 --dither 6.0
```
