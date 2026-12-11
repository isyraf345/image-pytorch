"""Hugging Face Spaces (Free Gradio SDK) entrypoint.

Runs our exact FastAPI ML backend (/health, /convert, /feedback, /stats, /)
on port 7860 with Gradio mounted at /gradio so it deploys on a free HF Gradio Space
(compatible with both CPU Basic and ZeroGPU).
"""

from __future__ import annotations

import os

import gradio as gr
import uvicorn

try:
    import spaces

    @spaces.GPU
    def _zerogpu_ping() -> str:
        return "ready"
except ImportError:
    def _zerogpu_ping() -> str:
        return "ready"

from src.api.main import app as fastapi_app

with gr.Blocks(title="Portrait -> 16-bit Pixel Art") as demo:
    gr.Markdown(
        "# Portrait -> 16-bit Pixel Art\n"
        "- Mobile Web UI: [`/`](/)\n"
        "- FastAPI Swagger Docs: [`/docs`](/docs)\n"
        "- Health Check: [`/health`](/health)"
    )
    ping_btn = gr.Button("Check Backend Ready", visible=False)
    ping_out = gr.Textbox(visible=False)
    ping_btn.click(fn=_zerogpu_ping, outputs=ping_out)

app = gr.mount_gradio_app(fastapi_app, demo, path="/gradio")

if __name__ == "__main__":
    port = int(os.environ.get("GRADIO_SERVER_PORT") or os.environ.get("PORT") or "7860")
    print(f"Starting FastAPI + Gradio server on 0.0.0.0:{port}")
    uvicorn.run(app, host="0.0.0.0", port=port)
