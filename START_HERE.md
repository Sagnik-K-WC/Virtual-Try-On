# VTO Studio — generative quality upgrade

This archive consolidates the original project, the CLIP/LLM personalized
recommendations and Hugging Face image gallery, and the CatVTON quality upgrade.
You do not need to apply separate ZIP patches.

## Run locally on Windows

1. Extract this archive into a new folder. Open the inner `Virtual-Try-On-main` folder in VS Code.
2. If your existing Python environment already has the project dependencies, use it.
   Otherwise install the UI-only dependencies once:

       python -m pip install -r requirements/ui-requirements.txt

   For CLIP semantic ranking, YOLO and SCHP diagnostics, install the full
   dependencies once: `python -m pip install -r requirements/app-requirements.txt`.
   These optional local models may download weights on their first use.
3. Run `python app.py` (or double-click `start_vto.bat`).
4. Open http://127.0.0.1:7860.

## Generate the green dress example

Upload the actual original person and garment images (not screenshots for best quality).
Select **All types → Dress**. Choose a generation engine:

- **Hugging Face CatVTON (cloud GPU)** for Intel/AMD-only or CPU laptops.
  Explicitly tick consent to send both photos to the official public Space
  (https://huggingface.co/spaces/zhengchong/CatVTON).
  If required by the Space, put an HF_TOKEN in your own local .env file.
  Public inference can be queued, limited or unavailable. No automatic upload or fallback.
- **Local CatVTON (NVIDIA GPU)** if you have CUDA-compatible NVIDIA hardware.
  Install Python 3.10 and Git, then use `setup_catvton.ps1` or manually follow
  https://github.com/Zheng-Chong/CatVTON. The setup script tries the upstream requirements
  and checks CUDA; if your GPU requires a different CUDA PyTorch build, follow the
  official PyTorch installation instructions. CatVTON uses multi-GB model weights.
  If you already have a separate CatVTON installation, set CATVTON_DIR and
  CATVTON_PYTHON in .env (see .env.example).
  No CatVTON weights or third-party repo are bundled in this archive.

Click **Generate high-quality virtual try-on**. Keep steps at 50 and seed at 42 initially.
For local generation, inspect the mask preview: white should cover the original garment
region that must be regenerated. If incorrect, ensure you chose Dress (overall region)
and a clear single-person full-body image. Adjust seed if the first result is visually poor.
The local output is 768 x 1024 with padding to preserve the person's full body.

## What changed

* Full-look region is an explicit choice; person detection no longer overrides this.
* Generative CatVTON replaces the overlay path; old compositing implementation is retained
  for research but is never silently called as a fallback.
* Automatic DensePose/SCHP masking targets upper, lower or whole-dress regions.
* Local mask coverage validation and soft mask edges.
* Local GPU or optional cloud GPU; cloud uploads are opt-in.
* Output is checked for valid, non-blank and non-identical images.
  These checks are NOT an objective garment-fidelity/accuracy measure.
* Existing image recommendation gallery preserved.

## Verification and limitations

- 8 offline behavioral tests passed, including cloud payload shape, region mapping,
  consent handling and failure behavior. Tests mock model inference.
- Gradio 6.33.1 started in the test environment; HTTP 200 and new component config verified.
- Official CatVTON source API checked against the published Space source.
- Actual CUDA inference was not run because the test environment had no NVIDIA GPU.
- Public Space info endpoint returned HTTP 503 during testing.
  The cloud live endpoint, queue and real generation remain unverified.
- A visual example produced independently using image generation is not a CatVTON
  result or evidence that the project's visual accuracy improved.
- Virtual try-on is a visual estimate, not a guarantee of exact pattern, fit, sizing or identity.
  Follow CatVTON and fashion dataset licensing terms, particularly for commercial use.

Run local regression tests: `python -m unittest discover -s tests -v`.
