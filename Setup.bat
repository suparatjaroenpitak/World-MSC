@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion

echo ============================================================
echo   MSC AI 3D Studio - Automated Environment Setup (Windows 11)
echo ============================================================
echo.

cd /d "%~dp0"

echo [1/6] Checking Python 3.10 - 3.12 compatibility...
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found in PATH. Please install Python 3.10-3.12.
    pause
    exit /b 1
)

python scripts\verify_environment.py --pre-install
if errorlevel 1 (
    echo [ERROR] Pre-install compatibility check failed. Please resolve the errors above.
    pause
    exit /b 1
)

echo.
echo [2/6] Creating isolated Virtual Environment (.venv)...
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv
        pause
        exit /b 1
    )
)

call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip wheel setuptools

echo.
echo [3/6] Installing PyTorch with CUDA 12.4 (for NVIDIA RTX GPU)...
nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo [WARN] NVIDIA GPU not detected via nvidia-smi. Installing CPU PyTorch...
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
) else (
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
)

echo.
echo [4/6] Installing MSC AI 3D Studio core dependencies...
pip install -r requirements.txt
pip install -r requirements-triposr.txt

echo.
echo [5/6] Setting up TripoSR source code (MIT License)...
if not exist "third_party" mkdir third_party
if not exist "third_party\TripoSR\tsr\system.py" (
    git --version >nul 2>&1
    if errorlevel 1 (
        echo [WARN] Git not found. Please clone https://github.com/VAST-AI-Research/TripoSR into third_party\TripoSR manually.
    ) else (
        git clone --depth 1 https://github.com/VAST-AI-Research/TripoSR.git third_party\TripoSR
    )
)

echo.
echo [6/6] Running post-install compatibility check...
python main.py --check-env

echo.
echo ============================================================
echo   Setup Complete! Run "Run.bat" to start MSC AI 3D Studio.
echo   Note: Download TripoSR model weights from the GUI or via:
echo         huggingface-cli download stabilityai/TripoSR --local-dir workspace_data\models_cache\triposr
echo ============================================================
pause
