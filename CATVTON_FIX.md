# Local CatVTON checkpoint fix

Apply this patch by extracting it into the existing cloned Virtual-Try-On project
folder (where app.py is). Replace the included files only. It works with the
previously supplied clothing-collection/classification update and also the prior
quality upgrade. Keep your existing .env, Python environment, CatVTON checkout,
and downloaded weights.

## Why the previous worker could fail

The legacy base model at booksforcharlie/stable-diffusion-inpainting does not have
a default UNet Safetensors file. Diffusers can warn and attempt to load a .bin
checkpoint; this may also hit dependency/security restrictions. The screenshot
was truncated before the final exception, so that warning alone does not prove
the precise cause of the crash.

The new worker uses the SD1.5 inpainting checkpoint from
stable-diffusion-v1-5/stable-diffusion-inpainting, selects the published FP16
Safetensors UNet and safety checker, and exposes the default filenames expected
by the upstream CatVTON pipeline. It validates the 9-channel inpainting
configuration. The base-model loader does not fall back to .bin files or bypass
security checks. Other existing CatVTON dependencies/checkpoints are unchanged.

References:
- https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting/tree/main/unet
- https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting/tree/main/safety_checker
- https://huggingface.co/spaces/zhengchong/CatVTON/blob/main/model/pipeline.py

## Run again

1. Stop the current Gradio server (Ctrl+C).
2. Extract the update into your project folder.
3. Open the same Python environment you used previously, and run:
       python app.py
4. Select the local NVIDIA GPU engine, upload both images and select the region.
5. Click Generate high-quality virtual try-on. The new base checkpoint may
   require a one-time download of approximately 2.3 GB (plus any other uncached
   CatVTON dependencies). Future attempts reuse the Hugging Face cache.
   On a cache stored on another drive the worker may temporarily copy the
   files, so keep several additional GB of disk space available.
6. If CUDA runs out of memory, add CATVTON_LOW_VRAM=1 to the existing .env
   (512x768 output instead of the default 768x1024), restart, and try again.
   The worker now releases its segmentation model before loading diffusion.
7. If generation still fails, copy the actual error text displayed at the
   beginning of the status message. The worker now also writes full diagnostic
   logs under outputs/catvton_<job>.log when a subprocess fails. Share that
   log after checking and redacting personal paths or credentials if necessary.

Do not reinstall every dependency or delete your model cache by default. If
the error names a missing package, repair only the specific CatVTON environment.
No actual CUDA generation was tested in the development environment; the
checkpoint file inventory and pipeline loading interface were checked against
the public upstream source, and offline regression tests cover the staging,
resolution options and error summaries.
