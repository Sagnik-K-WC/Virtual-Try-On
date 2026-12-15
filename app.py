"""Launch VTO Studio; dotenv and GUI configuration work with Gradio 5/6."""
import os
from pathlib import Path
import inspect
import gradio as gr
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).with_name(".env"))
except ImportError:
    pass
from frontend.ui import build_app, CSS

if __name__ == "__main__":
    theme = gr.themes.Soft(primary_hue="lime", secondary_hue="emerald")
    demo = build_app()
    launch_options = dict(server_name="127.0.0.1", server_port=int(os.getenv("VTO_PORT", "7860")), show_error=True)
    if "css" in inspect.signature(demo.launch).parameters:
        launch_options.update(css=CSS, theme=theme)
    demo.queue().launch(**launch_options)
