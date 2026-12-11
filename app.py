"""Hugging Face Spaces (Free Gradio + ZeroGPU) entrypoint.

Launches Gradio via demo.launch() so HF ZeroGPU manages the port cleanly,
and registers our FastAPI endpoints (/health, /convert, /feedback, /stats)
directly onto Gradio's underlying FastAPI app.
"""

from __future__ import annotations

import gradio as gr
from fastapi.routing import APIRoute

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
        "# Portrait -> 16-bit Pixel Art API\n"
        "Backend for the **Portrait2Pixel** Flutter mobile app.\n\n"
        "- Health Check: [`/health`](/health)\n"
        "- Live Telemetry Stats: [`/stats`](/stats)\n"
        "- FastAPI Docs: [`/docs`](/docs)"
    )
    ping_btn = gr.Button("Check Backend Ready", visible=False)
    ping_out = gr.Textbox(visible=False)
    ping_btn.click(fn=_zerogpu_ping, outputs=ping_out)


if __name__ == "__main__":
    demo.launch(prevent_thread_lock=True, ssr_mode=False)
    # Attach our FastAPI routes (/health, /convert, /feedback, /stats) onto Gradio's FastAPI app
    for route in fastapi_app.routes:
        if isinstance(route, APIRoute) and route.path != "/":
            demo.app.router.routes.insert(0, route)
    demo.block_thread()

