# Run from the repository root: PyInstaller writes to ./build and ./dist.
param([switch]$CpuOnly)

# Install uv if not already installed
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    pip install uv
}

# Build CPU version
Write-Host "Building CPU version..." -ForegroundColor Cyan
uv sync --extra cli --extra cpu
uv pip install pyinstaller
uv run --no-sync pyinstaller packaging/windows/rembg.spec
Rename-Item -Path "dist/rembg" -NewName "rembg-cpu"

# Build GPU version
if ($CpuOnly) {
    Write-Host "Build complete!" -ForegroundColor Green
    Write-Host "CPU version: dist/rembg-cpu"
    exit 0
}
Write-Host "Building GPU version..." -ForegroundColor Cyan
uv sync --extra cli --extra gpu
uv pip install pyinstaller
uv run --no-sync pyinstaller packaging/windows/rembg.spec --noconfirm
Rename-Item -Path "dist/rembg" -NewName "rembg-gpu"

Write-Host "Build complete!" -ForegroundColor Green
Write-Host "CPU version: dist/rembg-cpu"
Write-Host "GPU version: dist/rembg-gpu"
