"""Launch the VTO Studio fashion stylist application."""
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import gradio as gr
from frontend.ui import build_app, CSS

if __name__ == "__main__":
    app = build_app()
    app.queue().launch(server_name="127.0.0.1", server_port=7860, show_error=True, css=CSS, theme=gr.themes.Soft(primary_hue="lime", secondary_hue="emerald"))
