# Agentic Personalized Fashion Recommendation

## User journey

1. Upload a person photo and a target garment photo.
2. The optional person-presence checker validates the person photo. It does not infer gender or identity.
3. Select occasion, preferred style, shopping budget, and fit preference.
4. The stylist analyzes the garment's dominant visible color, ranks compatible outfit pairings, and explains why each pairing suits the selected occasion/style.
5. Choose a garment type and run the Virtual Try-On pipeline. The uploaded garment is passed to the configured VTO inference service with the person's photo.
6. View and download the generated result.

## Current recommendation implementation

`recommendations.py` is a lightweight, deterministic recommendation agent. Its current visual signal is the garment's dominant color (Pillow), combined with the user's explicit preferences. The result is three explained outfit directions. It does not claim to identify a brand, fabric, exact garment type, body type, or gender. This keeps the first iteration usable without requiring an external LLM key.

## Virtual Try-On backend

The UI calls `integration.pipeline.run_tryon`, which calls `vton.inference.generate_tryon`. That adapter expects a running Gradio-compatible VTO service. Configure the exact API endpoint and argument order in `.env`:

```env
CATVTON_API_URL=http://127.0.0.1:7861
CATVTON_API_NAME=/tryon
CATVTON_ARGS_JSON=["$person", "$garment", "$category"]
```

The API name and argument template must match the Gradio service's `Client(url).view_api()` output. The repository does not bundle a VTO checkpoint or model weights, so the UI cannot produce an image until the trained VTO model is available through that service. The SCHP and YOLO components are separate perception utilities and are not themselves garment-generation models.

## Run

```bash
pip install -r requirements/app-requirements.txt
cp .env.example .env
python app.py
```

Open `http://127.0.0.1:7860`.
