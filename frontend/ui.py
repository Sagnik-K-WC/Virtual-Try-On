"""Gradio interface for the VTO Studio fashion stylist experience."""
import gradio as gr
import inspect
from integration.pipeline import (
    run_tryon, run_pose_preview, run_segmentation_preview,
    garment_options_for_collection, run_person_check,
)
from garment_retrieval import recommend_with_images
from vton.quality_backend import LOCAL, CLOUD

CSS = """
.gradio-container .prose h1, .gradio-container .prose h2, .gradio-container .prose h3 { color: #edf1ec !important; }
:root {
  --ink: #f3f5ef;
  --muted: #9ba49d;
  --lime: #d7f58a;
  --emerald: #83b995;
  --surface: #171918;
  --surface-raised: #1d201f;
  --surface-soft: #242724;
  --line: #303531;
}

html, body, .gradio-container {
  background: #101211 !important;
  color: var(--ink) !important;
}

body, .gradio-container, button, input, textarea, select {
  font-family: "Segoe UI", sans-serif !important;
}

.gradio-container {
  max-width: 1240px !important;
  margin: 0 auto !important;
  padding: 22px 20px 38px !important;
  background: #101211 !important;
}

#hero {
  position: relative;
  overflow: hidden;
  min-height: 250px;
  padding: 34px 38px;
  border: 1px solid #354139;
  border-radius: 8px;
  margin-bottom: 16px;
  color: #f7faf5;
  background:
    linear-gradient(90deg, rgba(16,18,17,.96) 0%, rgba(16,18,17,.76) 58%, rgba(16,18,17,.18) 100%),
    url("https://images.unsplash.com/photo-1445205170230-053b83016050?auto=format&fit=crop&w=1600&q=85") center 42% / cover;
}

#hero:after {
  content: "";
  position: absolute;
  width: 210px;
  height: 210px;
  right: 9%;
  bottom: -165px;
  border: 1px solid rgba(215,245,138,.48);
  border-radius: 50%;
}

#hero .eyebrow {
  color: var(--lime);
  font-size: 11px;
  font-weight: 800;
  letter-spacing: .16em;
}

#hero h1 {
  max-width: 620px;
  margin: 12px 0 12px;
  color: #f7faf5;
  font-size: clamp(38px, 5vw, 64px);
  line-height: .98;
  font-weight: 760;
  letter-spacing: 0;
}

#hero p {
  max-width: 640px;
  margin: 0;
  color: #d1d7d2;
  font-size: 14px;
  line-height: 1.65;
}

#hero .pill {
  display: inline-block;
  margin: 18px 7px 0 0;
  padding: 7px 10px;
  border: 1px solid #667269;
  border-radius: 4px;
  color: #edf2e9;
  background: rgba(12,14,13,.58);
  font-size: 10px;
  font-weight: 800;
  letter-spacing: .08em;
}

.panel,
.gradio-group,
[data-testid="block"] {
  border-color: var(--line) !important;
}

.panel {
  min-height: 100%;
  padding: 16px;
  border: 1px solid var(--line);
  border-radius: 8px;
  background: var(--surface) !important;
}

.gradio-group {
  border-radius: 8px !important;
  background: var(--surface) !important;
}

.subtle {
  color: var(--muted);
  font-size: 12px;
  line-height: 1.55;
}

.section-title {
  color: var(--ink);
  font-size: 18px;
  line-height: 1.25;
  font-weight: 800;
}

.step {
  margin-bottom: 5px;
  color: var(--emerald);
  font-size: 10px;
  font-weight: 800;
  letter-spacing: .14em;
}

label,
label > span,
.svelte-1ed2p3z,
[data-testid="block-info"],
.wrap label,
.block label,
.markdown,
.markdown p,
.markdown strong,
.markdown b,
.markdown em,
.markdown li,
.gradio-container p,
.gradio-container span,
.gradio-container small,
.gradio-container strong,
.gradio-container b,
.gradio-container li,
.subtle {
  color: #d8ded9 !important;
}

.markdown strong,
.gradio-container strong,
.gradio-container b {
  color: #f3f5ef !important;
}

label,
label > span,
.wrap label,
.block label,
[data-testid="block-info"] {
  background: #1d201f !important;
  color: #f2f5f1 !important;
}

.wrap label.svelte-1ngjgej,
.block label.svelte-1ngjgej,
[data-testid="block-label"] {
  padding: 5px 7px !important;
  border: 1px solid #3a403c !important;
  border-radius: 4px !important;
  background: #1d201f !important;
  color: #ffffff !important;
}

[data-testid="block-info"],
.subtle,
.gradio-container .prose,
.gradio-container .info {
  color: #c2cbc4 !important;
}

.gradio-container [data-testid="block"] svg,
.gradio-container [data-testid="block"] .icon,
.gradio-container [data-testid="block"] [class*="empty"] {
  color: #dce3de !important;
  opacity: 1 !important;
}

.gradio-container input::placeholder,
.gradio-container textarea::placeholder {
  color: #aeb7b1 !important;
  opacity: 1;
}

.wrap,
.block,
.form,
.svelte-1ipelgc,
.svelte-aqlk7e,
input,
textarea,
select {
  background-color: var(--surface-raised) !important;
  color: var(--ink) !important;
  border-color: var(--line) !important;
}

input,
textarea,
select,
.wrap {
  border-radius: 6px !important;
}

.image-container,
.file-preview,
.gallery-container,
.wrap.svelte-1ngjgej {
  background: #141615 !important;
  border: 1px solid var(--line) !important;
  border-radius: 6px !important;
}

button {
  border-radius: 6px !important;
  border: 1px solid #39423d !important;
  color: #edf1ec !important;
  background: #242824 !important;
  font-weight: 750 !important;
}

button:hover {
  border-color: #657366 !important;
  background: #2b302c !important;
}

#recommend {
  min-height: 48px;
  border: 0 !important;
  color: #151915 !important;
  background: var(--lime) !important;
  font-size: 14px;
  font-weight: 900 !important;
}

#recommend:hover {
  background: #e2fca5 !important;
}

#generate {
  min-height: 48px;
  border: 1px solid #91b69a !important;
  color: #f7faf5 !important;
  background: #304e3a !important;
  font-size: 14px;
  font-weight: 900 !important;
}

#generate:hover {
  background: #3b6047 !important;
}

.accordion {
  border: 1px solid var(--line) !important;
  border-radius: 8px !important;
  background: var(--surface) !important;
}

footer {
  margin-top: 18px;
  color: #747e77;
  font-size: 11px;
  opacity: 1;
}

#component-0,
#component-1,
#component-2 {
  border-radius: 8px;
}

@media (max-width: 760px) {
  .gradio-container { padding: 10px 8px 24px !important; }
  #hero { min-height: 220px; padding: 26px 22px; }
  #hero h1 { font-size: 40px; }
  #hero p { font-size: 13px; }
  #hero .pill { margin-top: 10px; }
  .panel { padding: 12px; }
}
"""


def build_app():
    opts = {"title": "VTO Studio — AI Fashion Stylist"}
    if "css" in inspect.signature(gr.Blocks).parameters:
        opts.update(css=CSS, theme=gr.themes.Soft(primary_hue="lime", secondary_hue="emerald"))
    with gr.Blocks(**opts) as demo:
        gr.HTML("""<header id='hero'><div class='eyebrow'>VTO STUDIO · PERSONAL FASHION INTELLIGENCE</div>
        <h1>Find your look.<br>Then try it on.</h1>
        <p>Your AI fashion stylist studies the garment you upload, uses your occasion and style preferences to build outfit ideas, and lets you preview the selected garment with the project's Virtual Try-On inference pipeline.</p>
        <span class='pill'>PERSONALIZED STYLING</span><span class='pill'>OUTFIT DISCOVERY</span><span class='pill'>VIRTUAL TRY-ON</span></header>""")
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, elem_classes="panel"):
                gr.Markdown("<div class='step'>01 / YOUR PHOTOS</div><div class='section-title'>Start with two images</div>")
                person = gr.Image(label="Your photo", type="filepath", sources=["upload"], height=330)
                gr.Markdown("<div class='subtle'>Tip: use a clear, front-facing, well-lit full or half-body photo.</div>")
                person_status = gr.Markdown("Photo check is optional and runs locally.")
                check_person = gr.Button("Check photo (optional local YOLO)", size="sm")
                person_preview = gr.Image(label="Person check", height=170, interactive=False, show_label=True)
            with gr.Column(scale=1, elem_classes="panel"):
                gr.Markdown("<div class='step'>02 / GARMENT</div><div class='section-title'>Choose what to try</div>")
                garment = gr.Image(label="Garment photo", type="filepath", sources=["upload"], height=330)
                gr.Markdown("<div class='subtle'>Best results: one clearly visible garment, good lighting, and minimal background clutter.</div>")
        gr.Markdown("<div class='step'>03 / PERSONALIZATION</div><div class='section-title'>Tell your stylist what you need</div>")
        with gr.Group(elem_classes="panel"):
            with gr.Row():
                occasion = gr.Dropdown(["Everyday / Casual", "Formal / Work", "Party / Evening", "Wedding / Festive"], value="Everyday / Casual", label="Where are you wearing it?")
                style = gr.Dropdown(["Smart casual", "Minimal", "Streetwear", "Classic", "Trend-led"], value="Smart casual", label="Your style")
            with gr.Row():
                budget = gr.Dropdown(["Under ₹1,500", "₹1,500–₹5,000", "₹5,000+"], value="₹1,500–₹5,000", label="Shopping budget")
                fit = gr.Dropdown(["Regular", "Relaxed", "Slim"], value="Regular", label="Fit preference")
            catalog_collection = gr.Dropdown(["Men's", "Women's", "All collections"], value="All collections", label="Catalog collection")
            recommend_btn = gr.Button("✦  Build my personalized looks", elem_id="recommend", variant="primary")
            garment_insight = gr.Markdown()
            recommendations = gr.Markdown("Your personalized outfit directions will appear here.")
            selected_pairing = gr.Dropdown(label="Choose a styling direction", choices=[], interactive=True, info="This is styling guidance; the uploaded garment remains the item used for try-on.")
            catalog_gallery = gr.Gallery(label="Recommended garments from Hugging Face", columns=3, height=360, object_fit="contain")
            catalog_status = gr.Markdown("Vision, stylist and retrieval status will appear here.")
        recommend_btn.click(
            fn=recommend_with_images,
            inputs=[garment, occasion, style, budget, fit, catalog_collection],
            outputs=[recommendations, selected_pairing, garment_insight, catalog_gallery, catalog_status],
        )
        gr.Markdown("<div class='step'>04 / VIRTUAL FITTING ROOM</div><div class='section-title'>See the garment on your photo</div>")
        with gr.Group(elem_classes="panel"):
            with gr.Row():
                collection = gr.Dropdown(choices=["All types", "Men's", "Women's", "Unisex"], value="All types", label="Garment collection")
                outfit_type = gr.Dropdown(choices=garment_options_for_collection("All types"), value=None, label="Garment type (required)", info="Select Dress or Gown for a one-piece outfit. This replaces the complete clothing region.")
            collection.change(lambda c: gr.Dropdown(choices=garment_options_for_collection(c), value=None), inputs=collection, outputs=outfit_type)
            engine = gr.Radio([LOCAL, CLOUD], value=LOCAL, label="Generative try-on engine")
            consent = gr.Checkbox(value=False, label="I allow both uploaded photos to be sent to the public Hugging Face CatVTON Space for cloud generation.", visible=False)
            engine.change(lambda model: gr.Checkbox(visible=model == CLOUD, value=False), engine, consent)
            gr.Markdown("Local generation requires an installed CatVTON CUDA environment. Cloud generation uses a third-party GPU and may have queues or quotas. No pixel-overlay fallback.")
            with gr.Accordion("Generation quality settings", open=False):
                steps = gr.Slider(20, 75, value=50, step=5, label="Diffusion steps")
                seed = gr.Slider(0, 10000, value=42, step=1, label="Random seed")
            generate_btn = gr.Button("Generate high-quality virtual try-on", elem_id="generate", variant="primary")
            generation_status = gr.Markdown("Select the garment type and generation engine to begin.")
            with gr.Row(equal_height=True):
                result = gr.Image(label="Generated try-on", type="filepath", height=440, interactive=False)
                download = gr.File(label="Download your result")
            with gr.Accordion("Clothing replacement mask (local inference)", open=False):
                mask_preview = gr.Image(label="White area is regenerated by CatVTON", type="filepath", interactive=False)
            generate_btn.click(run_tryon, inputs=[person, garment, outfit_type, engine, consent, steps, seed], outputs=[result, download, generation_status, mask_preview])
        with gr.Accordion("Advanced perception tools", open=False):
            gr.Markdown("Optional model diagnostics from this repository. They are separate from the fashion recommendation and try-on steps.")
            with gr.Row():
                pose_button = gr.Button("Preview pose estimation")
                schp_button = gr.Button("Preview human parsing (SCHP)")
            with gr.Row():
                pose_image = gr.Image(label="Pose preview")
                schp_image = gr.Image(label="Human parsing preview")
            diag_status = gr.Markdown()
            pose_button.click(run_pose_preview, inputs=person, outputs=[pose_image, diag_status])
            schp_button.click(run_segmentation_preview, inputs=person, outputs=[schp_image, diag_status])
        check_person.click(fn=run_person_check, inputs=person, outputs=[person_status, person_preview])
        gr.HTML("<footer><center>VTO STUDIO · Personalized fashion, powered by your project models</center></footer>")
    return demo
