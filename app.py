"""Hugging Face Spaces (Free Gradio 6 + ZeroGPU) entrypoint.

Launches Gradio via demo.launch() and mounts our FastAPI ML backend under
`/gradio_api/v1` (which Gradio 6's SvelteKit proxy forwards directly to FastAPI):
  - GET  /gradio_api/v1/health
  - POST /gradio_api/v1/convert
  - POST /gradio_api/v1/feedback
  - GET  /gradio_api/v1/stats
"""

from __future__ import annotations

import gradio as gr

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
        "- Health Check: [`/gradio_api/v1/health`](/gradio_api/v1/health)\n"
        "- Mobile Web UI: [`/gradio_api/v1/`](/gradio_api/v1/)\n"
        "- Live Telemetry Stats: [`/gradio_api/v1/stats`](/gradio_api/v1/stats)"
    )
    ping_btn = gr.Button("Check Backend Ready", visible=False)
    ping_out = gr.Textbox(visible=False)
    ping_btn.click(fn=_zerogpu_ping, outputs=ping_out)


if __name__ == "__main__":
    demo.launch(prevent_thread_lock=True)
    demo.app.mount("/gradio_api/v1", fastapi_app)
    demo.block_thread()
