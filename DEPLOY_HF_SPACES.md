# Deploying FastAPI Backend to Hugging Face Spaces (Free, 24/7 HTTPS)

Deploy your Portrait -> 16-bit Pixel Art FastAPI backend for free on **Hugging Face Spaces (Docker)** so your Flutter phone app works anywhere on 4G/5G even when your laptop is closed.

## 1. Create a Free Docker Space
1. Go to https://huggingface.co/new-space
2. **Space name:** `portrait2pixel` (your permanent URL will be `https://<your-hf-username>-portrait2pixel.hf.space`)
3. **Select the Space SDK:** Choose **Docker** → **Blank**
4. **Hardware:** **CPU basic · 2 vCPU · 16 GB RAM · Free**
5. Click **Create Space**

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
2. Create folder `models/` and upload `cut_portrait2pixel_v2.pt` (~31 MB)
3. Click **Commit changes to main** — HF Spaces will automatically rebuild the Docker image in ~2 minutes!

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
And `https://<your-hf-username>-portrait2pixel.hf.space/` gives you the live web app too!

## 5. Point Your Flutter Phone App to It
In `mobile_flutter/lib/main.dart`, replace `http://10.171.77.236:8000` with your permanent `https://<your-hf-username>-portrait2pixel.hf.space` URL, push to GitHub, and GitHub Actions will automatically build a fresh `app-release.apk` that works anywhere!
