"""Gradio interface for VTO Studio: fashion recommendations and virtual try-on."""

import gradio as gr
import inspect

from integration.pipeline import (
    run_tryon,
    run_combined_tryon,
    run_pose_preview,
    run_segmentation_preview,
    garment_options_for_collection,
    run_person_check,
)

from garment_retrieval import recommend_with_images
from vton.quality_backend import LOCAL, CLOUD


# ============================================================
# STYLING
# ============================================================

CSS = """
:root {
  --ink: #f3f5ef;
  --muted: #9ba49d;
  --lime: #d7f58a;
  --emerald: #83b995;
  --surface: #171918;
  --surface-raised: #1d201f;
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

#hero .eyebrow {
  color: var(--lime);
  font-size: 11px;
  font-weight: 800;
  letter-spacing: .16em;
}

#hero h1 {
  max-width: 620px;
  margin: 12px 0;
  color: #f7faf5;
  font-size: clamp(38px, 5vw, 64px);
  line-height: .98;
  font-weight: 760;
}

#hero p {
  max-width: 640px;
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
}

.panel, .gradio-group, [data-testid="block"] {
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

label, label > span, .markdown, .markdown p, .markdown strong,
.gradio-container p, .gradio-container span,
.gradio-container small, .gradio-container li {
  color: #d8ded9 !important;
}

.markdown strong, .gradio-container strong, .gradio-container b {
  color: #f3f5ef !important;
}

.wrap, .block, .form, input, textarea, select {
  background-color: var(--surface-raised) !important;
  color: var(--ink) !important;
  border-color: var(--line) !important;
}

input, textarea, select, .wrap {
  border-radius: 6px !important;
}

.image-container, .file-preview, .gallery-container {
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

#generate, #generate-combined {
  min-height: 48px;
  border: 1px solid #91b69a !important;
  color: #f7faf5 !important;
  background: #304e3a !important;
  font-size: 14px;
  font-weight: 900 !important;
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
}

@media (max-width: 760px) {
  .gradio-container { padding: 10px 8px 24px !important; }
  #hero { min-height: 220px; padding: 26px 22px; }
  #hero h1 { font-size: 40px; }
  .panel { padding: 12px; }
}
"""


# ============================================================
# GALLERY SELECTION
# ============================================================

def select_recommended_garment(recommendations, event: gr.SelectData):
    """Return the selected recommendation metadata and its image preview."""

    if not recommendations:
        return None, None, "Generate recommendations first."

    index = event.index

    if isinstance(index, (tuple, list)):
        index = index[0] if index else None

    if (
        not isinstance(index, int)
        or not 0 <= index < len(recommendations)
    ):
        return None, None, "Could not identify that recommendation."

    selected = recommendations[index]

    if not isinstance(selected, dict) or not selected.get("path"):
        return None, None, "The selected recommendation has incomplete metadata."

    title = selected.get("title") or selected.get("type") or "Garment"

    return (
        selected,
        selected["path"],
        f"Selected **{title}**. It is ready for combined try-on."
    )


# ============================================================
# APPLICATION
# ============================================================

def build_app():

    opts = {"title": "VTO Studio - AI Fashion Stylist"}

    if "css" in inspect.signature(gr.Blocks).parameters:
        opts.update(
            css=CSS,
            theme=gr.themes.Soft(
                primary_hue="lime",
                secondary_hue="emerald"
            )
        )

    with gr.Blocks(**opts) as demo:

        # HERO
        gr.HTML("""
        <header id="hero">
            <div class="eyebrow">
                VTO STUDIO · PERSONAL FASHION INTELLIGENCE
            </div>
            <h1>Find your look.<br>Then try it on.</h1>
            <p>
                Your AI fashion stylist studies the garment you upload,
                uses your occasion and style preferences to build outfit
                ideas, and lets you preview garments using the project's
                Virtual Try-On inference pipeline.
            </p>
            <span class="pill">PERSONALIZED STYLING</span>
            <span class="pill">OUTFIT DISCOVERY</span>
            <span class="pill">VIRTUAL TRY-ON</span>
        </header>
        """)

        # USER AND GARMENT PHOTOS
        with gr.Row(equal_height=False):

            with gr.Column(scale=1, elem_classes="panel"):

                gr.Markdown(
                    "<div class='step'>01 / YOUR PHOTOS</div>"
                    "<div class='section-title'>Start with two images</div>"
                )

                person = gr.Image(
                    label="Your photo",
                    type="filepath",
                    sources=["upload"],
                    height=330
                )

                gr.Markdown(
                    "<div class='subtle'>"
                    "Tip: use a clear, front-facing, well-lit "
                    "full or half-body photo."
                    "</div>"
                )

                person_status = gr.Markdown(
                    "Photo check is optional and runs locally."
                )

                check_person = gr.Button(
                    "Check photo (optional local YOLO)",
                    size="sm"
                )

                person_preview = gr.Image(
                    label="Person check",
                    height=170,
                    interactive=False
                )

            with gr.Column(scale=1, elem_classes="panel"):

                gr.Markdown(
                    "<div class='step'>02 / GARMENT</div>"
                    "<div class='section-title'>Choose what to try</div>"
                )

                garment = gr.Image(
                    label="Your uploaded garment",
                    type="filepath",
                    sources=["upload"],
                    height=330
                )

                gr.Markdown(
                    "<div class='subtle'>"
                    "Best results: one clearly visible garment, "
                    "good lighting, and minimal background clutter."
                    "</div>"
                )

        # PERSONALIZATION
        gr.Markdown(
            "<div class='step'>03 / PERSONALIZATION</div>"
            "<div class='section-title'>Tell your stylist what you need</div>"
        )

        with gr.Group(elem_classes="panel"):

            with gr.Row():

                occasion = gr.Dropdown(
                    [
                        "Everyday / Casual",
                        "Formal / Work",
                        "Party / Evening",
                        "Wedding / Festive"
                    ],
                    value="Everyday / Casual",
                    label="Where are you wearing it?"
                )

                style = gr.Dropdown(
                    [
                        "Smart casual",
                        "Minimal",
                        "Streetwear",
                        "Classic",
                        "Trend-led"
                    ],
                    value="Smart casual",
                    label="Your style"
                )

            with gr.Row():

                budget = gr.Dropdown(
                    [
                        "Under ₹1,500",
                        "₹1,500–₹5,000",
                        "₹5,000+"
                    ],
                    value="₹1,500–₹5,000",
                    label="Shopping budget"
                )

                fit = gr.Dropdown(
                    ["Regular", "Relaxed", "Slim"],
                    value="Regular",
                    label="Fit preference"
                )

            catalog_collection = gr.Dropdown(
                ["Men's", "Women's", "All collections"],
                value="All collections",
                label="Catalog collection"
            )

            recommend_btn = gr.Button(
                "✦ Build my personalized looks",
                elem_id="recommend",
                variant="primary"
            )

            garment_insight = gr.Markdown()
            recommendations = gr.Markdown(
                "Your personalized outfit directions will appear here."
            )

            selected_pairing = gr.Dropdown(
                label="Styling direction",
                choices=[],
                interactive=True,
                info="These are stylist recommendations."
            )

            catalog_gallery = gr.Gallery(
                label="Recommended garments from Hugging Face",
                columns=3,
                height=360,
                object_fit="contain"
            )

            catalog_status = gr.Markdown(
                "Vision, stylist and retrieval status will appear here."
            )

            recommendation_items = gr.State([])
            selected_recommendation = gr.State(None)

            selection_status = gr.Markdown(
                "Select a recommended garment from the gallery "
                "to use it in a combined outfit."
            )

            selected_preview = gr.Image(
                label="Selected recommended garment",
                type="filepath",
                height=220,
                interactive=False
            )

        # RECOMMENDATION EVENTS
        recommend_btn.click(
            fn=recommend_with_images,
            inputs=[
                garment,
                occasion,
                style,
                budget,
                fit,
                catalog_collection
            ],
            outputs=[
                recommendations,
                selected_pairing,
                garment_insight,
                catalog_gallery,
                catalog_status,
                recommendation_items
            ]
        )

        catalog_gallery.select(
            fn=select_recommended_garment,
            inputs=[recommendation_items],
            outputs=[
                selected_recommendation,
                selected_preview,
                selection_status
            ]
        )

        # VIRTUAL FITTING ROOM
        gr.Markdown(
            "<div class='step'>04 / VIRTUAL FITTING ROOM</div>"
            "<div class='section-title'>See the garments on your photo</div>"
        )

        with gr.Group(elem_classes="panel"):

            with gr.Row():

                collection = gr.Dropdown(
                    choices=[
                        "All types",
                        "Men's",
                        "Women's",
                        "Unisex"
                    ],
                    value="All types",
                    label="Garment collection"
                )

                outfit_type = gr.Dropdown(
                    choices=garment_options_for_collection("All types"),
                    value=None,
                    label="Uploaded garment type (required)",
                    info="Choose Dress or Gown for a one-piece outfit."
                )

            collection.change(
                lambda value: gr.Dropdown(
                    choices=garment_options_for_collection(value),
                    value=None
                ),
                inputs=collection,
                outputs=outfit_type
            )

            engine = gr.Radio(
                [LOCAL, CLOUD],
                value=LOCAL,
                label="Generative try-on engine"
            )

            consent = gr.Checkbox(
                value=False,
                label=(
                    "I allow the photos and intermediate result "
                    "to be sent to the public Hugging Face CatVTON "
                    "Space for cloud generation."
                ),
                visible=False
            )

            engine.change(
                lambda model: gr.Checkbox(
                    visible=model == CLOUD,
                    value=False
                ),
                inputs=engine,
                outputs=consent
            )

            gr.Markdown(
                "Local generation requires an installed CatVTON CUDA "
                "environment. Cloud generation uses a third-party GPU "
                "and may have queues or quotas."
            )

            with gr.Accordion("Generation quality settings", open=False):

                steps = gr.Slider(
                    20, 75, value=50, step=5,
                    label="Diffusion steps"
                )

                seed = gr.Slider(
                    0, 10000, value=42, step=1,
                    label="Random seed"
                )

            # ORIGINAL SINGLE-GARMENT WORKFLOW
            gr.Markdown("### Single-garment try-on")

            generate_btn = gr.Button(
                "Generate uploaded garment try-on",
                elem_id="generate",
                variant="primary"
            )

            generation_status = gr.Markdown(
                "Select the garment type and generation engine to begin."
            )

            result = gr.Image(
                label="Single-garment result",
                type="filepath",
                height=440,
                interactive=False
            )

            download = gr.File(
                label="Download single-garment result"
            )

            with gr.Accordion(
                "Clothing replacement mask (local inference)",
                open=False
            ):

                mask_preview = gr.Image(
                    label="White area is regenerated by CatVTON",
                    type="filepath",
                    interactive=False
                )

            generate_btn.click(
                fn=run_tryon,
                inputs=[
                    person,
                    garment,
                    outfit_type,
                    engine,
                    consent,
                    steps,
                    seed
                ],
                outputs=[
                    result,
                    download,
                    generation_status,
                    mask_preview
                ]
            )

            # COMBINED OUTFIT WORKFLOW
            gr.Markdown(
                "### Combined outfit try-on\n"
                "This applies your uploaded garment first, then applies "
                "the selected recommended garment to the complementary "
                "clothing region."
            )

            combined_btn = gr.Button(
                "Generate combined outfit",
                elem_id="generate-combined",
                variant="primary"
            )

            combined_status = gr.Markdown(
                "Generate recommendations, select one from the gallery, "
                "and choose the uploaded garment type before generating."
            )

            with gr.Row(equal_height=True):

                first_stage_result = gr.Image(
                    label="First pass — uploaded garment",
                    type="filepath",
                    height=400,
                    interactive=False
                )

                combined_result = gr.Image(
                    label="Final combined outfit",
                    type="filepath",
                    height=400,
                    interactive=False
                )

            combined_download = gr.File(
                label="Download combined outfit"
            )

            combined_btn.click(
                fn=run_combined_tryon,
                inputs=[
                    person,
                    garment,
                    outfit_type,
                    selected_recommendation,
                    engine,
                    consent,
                    steps,
                    seed
                ],
                outputs=[
                    first_stage_result,
                    combined_result,
                    combined_status,
                    mask_preview
                ]
            )

            combined_result.change(
                fn=lambda path: path,
                inputs=[combined_result],
                outputs=[combined_download]
            )

        # ADVANCED PERCEPTION TOOLS
        with gr.Accordion("Advanced perception tools", open=False):

            gr.Markdown(
                "Optional model diagnostics from this repository. "
                "They are separate from the fashion recommendation "
                "and try-on steps."
            )

            with gr.Row():

                pose_button = gr.Button("Preview pose estimation")
                schp_button = gr.Button("Preview human parsing (SCHP)")

            with gr.Row():

                pose_image = gr.Image(label="Pose preview")
                schp_image = gr.Image(label="Human parsing preview")

            diag_status = gr.Markdown()

            pose_button.click(
                run_pose_preview,
                inputs=person,
                outputs=[pose_image, diag_status]
            )

            schp_button.click(
                run_segmentation_preview,
                inputs=person,
                outputs=[schp_image, diag_status]
            )

        # PERSON CHECK
        check_person.click(
            fn=run_person_check,
            inputs=person,
            outputs=[person_status, person_preview]
        )

        # FOOTER
        gr.HTML("""
        <footer>
            <center>
                VTO STUDIO · Personalized fashion, powered by your project models
            </center>
        </footer>
        """)

    return demo