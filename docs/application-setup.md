# VTO Studio — application setup

## Included in this repository

- Gradio photo workflow: person upload, garment upload, garment category, generation, result preview and download.
- CatVTON adapter that calls a separately running CatVTON Gradio service. The API endpoint and argument template are configurable; the adapter does not guess the upstream API schema.
- Optional SCHP/LIP-20 human-parsing preview using the model ID already referenced by this project. The processor/model are cached for the lifetime of the app.
- Optional YOLO pose preview using a local checkpoint. The model is cached after its first load.
- Diagnostic previews remain independent; neither output is silently injected into CatVTON.

## Important limits of the supplied project

The original repository ZIP does not include CatVTON source or weights, YOLO pose weights, SCHP checkpoint files, or the LIP dataset. The project documentation describes prior CatVTON testing, but the exact tested API signature is not present in the ZIP. Consequently, the UI and adapters are implemented, but CatVTON generation cannot be honestly marked verified until it is connected to the exact CatVTON service and endpoint on your machine.

This is a **photo-based** application. It does not provide real-time webcam garment tracking, a 3D avatar, or live cloth simulation. Those require a separate real-time rendering/pose pipeline and are outside the supplied model assets.

## Windows 11 setup (Python 3.11)

```powershell
cd Virtual-Try-On-main
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install PyTorch for your machine using the official PyTorch install selector. For an Intel integrated-graphics-only machine, choose CPU wheels; do not install a CUDA build unless you have a supported NVIDIA GPU. Then install the app dependencies:

```powershell
pip install -r requirements/app-requirements.txt
Copy-Item .env.example .env
python app.py
```

Open `http://127.0.0.1:7860`.

## Connect the CatVTON service

1. Set up and start the CatVTON project separately, following its own instructions and obtaining its required model weights. Keep it running in another terminal.
2. Inspect the exact API exposed by that running version:

```python
from gradio_client import Client
client = Client("http://127.0.0.1:7861")
client.view_api()
```

3. Edit `.env` to match the endpoint name and **all input arguments in their exact order and types**. Example template:

```dotenv
CATVTON_API_URL=http://127.0.0.1:7861
CATVTON_API_NAME=/tryon
CATVTON_ARGS_JSON=["$person", "$garment", "$category"]
```

`CATVTON_ARGS_JSON` is a JSON array. Replace the example with the actual signature. Supported tokens are `$person`, `$garment`, and `$category`; literal JSON values can also be supplied. For example, if your endpoint takes two image inputs followed by two boolean flags, the template could be `["$person", "$garment", true, false]` — **only if** that is what `view_api()` reports. If the API expects Gradio image dictionaries or another structure, use the structure shown by the API documentation and place `$person`/`$garment` at the appropriate positions.

Restart VTO Studio after changing `.env`. If generation fails, the full exception is shown below the Generate button. Do not assume the example endpoint or argument order matches every CatVTON fork/version.

## Optional YOLO pose preview

The repository contains pose experiment documentation, not a trained checkpoint. Set the path to a compatible Ultralytics pose `.pt` file in `.env`:

```dotenv
YOLO_POSE_WEIGHTS=D:/models/your-pose-model.pt
```

The preview explicitly runs on CPU for compatibility with systems without NVIDIA GPUs.

## Performance expectations

- The Gradio UI itself is lightweight.
- SCHP and YOLO diagnostics may be slow on CPU. The first SCHP run also downloads the Hugging Face model and processor.
- Diffusion-based CatVTON inference generally needs substantial RAM/VRAM; an Intel integrated GPU is not a practical substitute for a supported NVIDIA GPU. You may need a remote GPU service or hosted CatVTON endpoint.

## Git workflow

Use a feature branch and keep model files, datasets, generated outputs, private photos, and `.env` out of Git:

```powershell
git checkout -b feature/vton-ui
git status --short
git add app.py frontend integration perception vton docs/application-setup.md requirements .env.example
git commit -m "Add Gradio virtual try-on application"
```

Review the diff before opening a pull request. Never commit `.env`, checkpoints, datasets, or personal images.

## Automatic person detection

The first person-photo upload runs Ultralytics YOLO on CPU using `yolo11n.pt` by default. Ultralytics downloads this small checkpoint on first use, so an internet connection is needed once. To use another compatible COCO detection checkpoint, set `PERSON_DETECTION_WEIGHTS` in `.env`. The detector filters to COCO class 0 (`person`) and only controls whether the outfit tabs are revealed; it does not make gender or identity predictions.

## Outfit collection and type selector

After a person photo is uploaded, the app runs a lightweight YOLO COCO person-detection check on CPU (default weights: `yolo11n.pt`, downloaded by Ultralytics on first use). If at least one person is detected, the UI reveals three browsable tabs: **Men's**, **Women's**, and **Unisex**. Each tab has its own detailed outfit selector and Generate button. This is a person-presence check only: it does not infer gender, sex, identity, or clothing preference. If detection fails or no person is found, the collection tabs remain hidden and the status explains what to do.

The outfit choices include styles such as shirts, kurtas, jeans, skirts, dresses, and gowns. The selected detailed outfit is mapped to CatVTON's broad category before inference:

- Tops, shirts, jackets, kurtas, etc. → `Upper-body`
- Jeans, trousers, shorts, skirts → `Lower-body`
- Dresses and gowns → `Dress`

This is a user-selected clothing collection, not gender recognition. The app does not infer a person's gender from their photo. This avoids making an unreliable assumption based on appearance and lets the user choose the clothing styles they want to try.
