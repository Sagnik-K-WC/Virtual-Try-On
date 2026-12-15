"""Launch CatVTON in a separate CUDA environment, with explicit failure diagnostics."""
import os
import sys
import subprocess
from pathlib import Path
from uuid import uuid4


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
    worker = Path(__file__).with_name("catvton_worker.py")
    cmd = [python, str(worker), str(repo), str(Path(person).resolve()),
           str(Path(garment).resolve()), category, str(out), str(mask), str(steps), str(seed)]
    try:
        completed = subprocess.run(cmd, cwd=str(repo), capture_output=True, text=True, timeout=1800)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Local generation timed out. First-time model downloads may need more time.") from exc
    if completed.returncode or not out.is_file():
        detail = (completed.stderr or completed.stdout or "Worker did not create an image")[-3500:]
        raise RuntimeError("CatVTON failed. Check CUDA, model downloads and installation.\n" + detail)
    return str(out), str(mask) if mask.is_file() else None
