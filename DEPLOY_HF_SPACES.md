# Deploying FastAPI Backend to Hugging Face Spaces (Free Gradio SDK, 24/7 HTTPS)

Deploy your Portrait -> 16-bit Pixel Art FastAPI backend for **$0** on **Hugging Face Spaces (Gradio Blank + CPU Basic)** so your Flutter phone app works anywhere on 4G/5G even when your laptop is closed.

## 1. Create a Free Gradio Space
1. Go to https://huggingface.co/new-space
2. **Space name:** `portrait2pixel` (your permanent URL will be `https://<your-hf-username>-portrait2pixel.hf.space`)
3. **Select the Space SDK:** Choose **Gradio** → **Blank**
4. **Space hardware:** **CPU Basic (Free)**
5. **Visibility:** **Public** → click **Create Space**

## 2. Push This Repo to Your Space
In your project folder, add your HF Space as a git remote and push:
```bash
git remote add hf https://huggingface.co/spaces/<your-hf-username>/portrait2pixel
git push hf main
```
*(If Hugging Face asks for a password, paste a Hugging Face **Write Access Token** from https://huggingface.co/settings/tokens.)*

## 3. Upload Your Trained Model Weights (`cut_portrait2pixel_v2.pt`)
Since `models/*.pt` is gitignored on GitHub, upload `models/cut_portrait2pixel_v2.pt` directly in your HF Space's **Files** tab:
1. Open your Space → **Files** → **Add file** → **Upload files**
2. Upload `cut_portrait2pixel_v2.pt` (~31 MB) into the `models/` folder
3. Click **Commit changes to main** — HF Spaces will restart `app.py` automatically!

## 4. Verify It's Live
Open `https://<your-hf-username>-portrait2pixel.hf.space/health` in your browser—you should see:
```json
{
  "status": "ok",
  "device": "cpu",
  "default_neural_version": "cut_v2",
  "available_modes": ["classical", "cut", "hybrid"]
}
```

## 5. Point Your Flutter Phone App to It
Paste your live `https://<your-hf-username>-portrait2pixel.hf.space` URL into `mobile_flutter/lib/main.dart`, push to GitHub, and GitHub Actions will automatically build a fresh `app-release.apk` that works anywhere 24/7!
