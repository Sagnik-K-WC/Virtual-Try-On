"""Launch CatVTON in a separate CUDA environment, with explicit failure diagnostics."""
import os
import sys
import subprocess
from pathlib import Path
from uuid import uuid4


def summarize_failure(stderr, stdout, log_path):
    """Display the real final exception first, rather than download warnings."""
    stderr = stderr or ""
    stdout = stdout or ""
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    stage = next((s.split(":", 1)[1].strip() for s in reversed(lines)
                  if s.startswith("CATVTON_STAGE:")), "Unknown stage")
    error = next((s.split(":", 1)[1].strip() for s in reversed(lines)
                  if s.startswith("CATVTON_ERROR:")), None)
    if not error:
        # Older workers may have no markers. Prioritize the final exception.
        error = lines[-1] if lines else (stdout.strip().splitlines()[-1] if stdout.strip() else
                                         "Worker did not create an image.")
    lower = error.lower()
    guidance = ""
    if "out of memory" in lower:
        guidance = "Close GPU-heavy applications and set CATVTON_LOW_VRAM=1 in .env, then restart the app. Alternatively choose cloud GPU."
    elif "cuda" in lower and ("unavailable" in lower or "not available" in lower):
        guidance = "Check CUDA-enabled PyTorch in CATVTON_PYTHON; if you do not have an NVIDIA GPU, choose cloud GPU."
    elif "safetensors" in lower or "checkpoint" in lower or "download" in lower:
        guidance = "Check the internet connection, free disk space and Hugging Face cache. Do not disable safe loading."
    elif "no module named" in lower or "cannot import name" in lower:
        guidance = "Install or repair dependencies in the CatVTON Python environment (not just the UI environment)."
    elif "torch.load" in lower or "weights only" in lower or "weights_only" in lower:
        guidance = "Inspect the exact dependency/model-loading error in the log; do not bypass PyTorch security checks."
    return (f"CatVTON failed during {stage}: {error[:1400]}\n\n"
            + (guidance + "\n\n" if guidance else "")
            + f"Full local log: {log_path}")


def generate(person, garment, category, steps=50, seed=42):
    root = Path(__file__).resolve().parents[1]
    default = root / "CatVTON"
    repo = Path(os.getenv("CATVTON_DIR") or default).expanduser().resolve()
    if not (repo / "model" / "pipeline.py").is_file():
        raise RuntimeError("Local CatVTON not installed. Run setup_catvton.ps1 or choose Hugging Face cloud GPU. See START_HERE.md.")
    venv_python = repo / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python = os.getenv("CATVTON_PYTHON") or (str(venv_python) if venv_python.is_file() else sys.executable)
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    job = uuid4().hex
    out = out_dir / f"catvton_{job}.png"
    mask = out_dir / f"mask_{job}.png"
    log = out_dir / f"catvton_{job}.log"
    worker = Path(__file__).with_name("catvton_worker.py")
    cmd = [python, str(worker), str(repo), str(Path(person).resolve()),
           str(Path(garment).resolve()), category, str(out), str(mask), str(steps), str(seed)]
    # Match the child log encoding on Windows and preserve useful error text.
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    try:
        completed = subprocess.run(cmd, cwd=str(repo), capture_output=True, text=True,
                                   encoding="utf-8", errors="replace", env=env, timeout=3600)
    except subprocess.TimeoutExpired as exc:
        def to_text(value):
            return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else (value or "")
        log.write_text("STDOUT\n" + to_text(exc.stdout) + "\nSTDERR\n" + to_text(exc.stderr), encoding="utf-8")
        raise RuntimeError(f"Local generation timed out. First-time model downloads may need more time. Full local log: {log}") from exc
    except OSError as exc:
        raise RuntimeError(f"Could not launch CatVTON Python: {python}. Check CATVTON_PYTHON in .env. {exc}") from exc
    if completed.returncode or not out.is_file():
        log.write_text("STDOUT\n" + (completed.stdout or "") + "\nSTDERR\n" + (completed.stderr or ""), encoding="utf-8")
        raise RuntimeError(summarize_failure(completed.stderr, completed.stdout, log))
    return str(out), str(mask) if mask.is_file() else None
