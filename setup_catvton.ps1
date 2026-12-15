# Run once in PowerShell. Requires Git, Python 3.10, and an NVIDIA CUDA GPU.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Get-Command git -ErrorAction SilentlyContinue)) { throw "Install Git first." }
if (-not (Get-Command py -ErrorAction SilentlyContinue)) { throw "Install Python 3.10 and its Windows launcher first." }
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { throw "No NVIDIA driver detected. Use the cloud GPU mode." }
if (-not (Test-Path ".\CatVTON\model\pipeline.py")) {
    git clone https://github.com/Zheng-Chong/CatVTON.git CatVTON
    if ($LASTEXITCODE -ne 0) { throw "CatVTON clone failed." }
}
if (-not (Test-Path ".\CatVTON\.venv\Scripts\python.exe")) {
    py -3.10 -m venv .\CatVTON\.venv
    if ($LASTEXITCODE -ne 0) { throw "Unable to create Python 3.10 environment." }
}
$python = (Resolve-Path ".\CatVTON\.venv\Scripts\python.exe").Path
& $python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip setup failed." }
& $python -m pip install -r .\CatVTON\requirements.txt
if ($LASTEXITCODE -ne 0) { throw "CatVTON dependencies failed. Consult its official installation guide." }
& $python -c "import torch; print('CUDA available:', torch.cuda.is_available()); assert torch.cuda.is_available(), 'Install CUDA-compatible PyTorch following the official PyTorch guide.'"
if ($LASTEXITCODE -ne 0) { throw "CUDA verification failed. Use cloud mode or correct the local PyTorch installation." }
Write-Host "CUDA verified. First generation will download the CatVTON model." -ForegroundColor Green
