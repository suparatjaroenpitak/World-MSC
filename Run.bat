@echo off
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual Environment (.venv) not found.
    echo Please run Setup.bat first.
    pause
    exit /b 1
)

call ".venv\Scripts\activate.bat"
python main.py %*
if errorlevel 1 (
    echo.
    echo [ERROR] MSC AI 3D Studio exited with an error.
    pause
)
