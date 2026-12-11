"""Hugging Face Spaces (Free Gradio SDK) entrypoint.

Runs our exact FastAPI ML backend (/health, /convert, /feedback, /stats, /)
on port 7860 with Gradio mounted at /gradio so it deploys on a free HF Gradio Space.
"""

from __future__ import annotations

import gradio as gr
import uvicorn

from src.api.main import app as fastapi_app

with gr.Blocks(title="Portrait -> 16-bit Pixel Art") as demo:
    gr.Markdown(
        "# Portrait -> 16-bit Pixel Art\n"
        "- Mobile Web UI: [`/`](/)\n"
        "- FastAPI Swagger Docs: [`/docs`](/docs)\n"
        "- Health Check: [`/health`](/health)"
    )

app = gr.mount_gradio_app(fastapi_app, demo, path="/gradio")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
