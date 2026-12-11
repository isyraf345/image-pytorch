---
title: Gambar DIY — Portrait to 16-bit Pixel Art
emoji: 🎨
colorFrom: indigo
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
---

# Portrait -> 16-bit Pixel Art (Hybrid ML)

A hybrid ML project comparing a **from-scratch Classical ML baseline** (CIELAB K-Means++ color quantization + 4×4 Bayer ordered dithering) against a **custom-trained PyTorch neural model** (**CUT — Contrastive Unpaired Translation**, trained on Google Colab).

## Project Structure

```text
├── src/
│   ├── baseline/
│   │   ├── preprocess.py     # Portrait square crop & edge-preserving smoothing
│   │   ├── quantizer.py      # sRGB <-> CIELAB math, K-Means++ in NumPy, Bayer dithering
│   │   ├── metrics.py        # CIE76 Delta-E perceptual error & SSIM
│   │   └── pipeline.py       # End-to-end PixelArtBaseline + comparison sheet builder
│   ├── neural/
│   │   ├── generator.py      # ResNetGenerator with multi-scale encoder hooks
│   │   ├── discriminator.py  # PatchGAN discriminator
│   │   ├── losses.py         # LSGAN adversarial loss + PatchNCE contrastive loss
│   │   └── inference.py      # Local CUT + Hybrid (CUT + K-Means) inference & 4-way sheet
│   ├── data/
│   │   ├── quality.py        # dHash deduplication, Laplacian sharpness, luminance & CIELAB descriptors
│   │   ├── pca_filter.py     # From-scratch SVD/PCA outlier detection (Mahalanobis + recon residual)
│   │   └── medallion.py      # Bronze -> Silver -> Gold ETL + Parquet/CSV & DuckDB catalog
│   └── api/
│       ├── telemetry.py      # SQLite conversion & user feedback telemetry store
│       └── main.py           # FastAPI ML serving backend (/health, /convert, /feedback, /stats)
├── notebooks/
│   ├── train_cut_colab.ipynb     # v1 Colab GPU training (raw data baseline)
│   └── train_cut_v2_colab.ipynb  # v2 Colab GPU training (Gold DE data + tuned CUT loss)
├── scripts/
│   ├── run_baseline.py       # CLI runner for Classical ML baseline or --demo
│   ├── compare_models.py     # 4-way local comparison: Original | Classical | CUT | Hybrid
│   └── run_data_pipeline.py  # CLI runner for Bronze -> Silver -> Gold DE pipeline or --demo
└── requirements.txt
```

## Step 1: Classical ML Baseline (Local, Pure Python)

Run a quick smoke test on a synthetic portrait:

```bash
python scripts/run_baseline.py --demo
```

Run on your own portrait image:

```bash
python scripts/run_baseline.py --input path/to/portrait.jpg --grid 64 --colors 16 --dither 6.0
```

## Step 2: Custom PyTorch CUT Model (Google Colab GPU)

1. Push the repo to GitHub, then open `notebooks/train_cut_colab.ipynb` in **Google Colab** (`Runtime -> Change runtime type -> T4 GPU`).
2. The notebook automatically clones this repo, streams a clean subset of **FFHQ** (real portraits) and **`nullHawk/anime-pixel-art-animefacesv2`** (pixel-art portraits), trains **CUT** from scratch, and compares **Original vs. Classical ML Baseline vs. Trained PyTorch CUT** side-by-side.
3. Download the exported `cut_portrait2pixel.pt` weights from Google Drive into a local `models/` folder, then run a 4-way local comparison (**Original vs. Classical ML vs. PyTorch CUT vs. Hybrid**):

```bash
python scripts/compare_models.py --input path/to/portrait.jpg --checkpoint models/cut_portrait2pixel.pt
```

## Step 4: Local FastAPI Serving Backend + Telemetry

Start the ML API on your local Wi-Fi (so your phone app or browser can reach it):

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Interactive API docs are available at `http://localhost:8000/docs` (`/health`, `/convert`, `/feedback`, `/stats`).
