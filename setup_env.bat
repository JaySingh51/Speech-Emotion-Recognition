@echo off
echo ========================================
echo Speech Emotion Analyzer - Setup Script
echo ========================================
echo.

REM Check if virtual environment exists
if not exist "venv\" (
    echo Creating virtual environment...
    python -m venv venv
    if errorlevel 1 (
        echo ERROR: Failed to create virtual environment
        pause
        exit /b 1
    )
    echo Virtual environment created successfully!
) else (
    echo Virtual environment already exists.
)

echo.
echo Activating virtual environment...
call venv\Scripts\activate.bat

echo.
echo Upgrading pip...
python -m pip install --upgrade pip

echo.
echo Installing dependencies...
pip install -r requirements.txt

if errorlevel 1 (
    echo.
    echo ERROR: Failed to install some dependencies
    echo.
    echo Note: If PyAudio installation fails on Windows, you may need to:
    echo 1. Download the wheel file from: https://www.lfd.uci.edu/~gohlke/pythonlibs/#pyaudio
    echo 2. Install it manually: pip install PyAudio-0.2.11-cp<version>-cp<version>m-win_amd64.whl
    echo.
    pause
    exit /b 1
)

echo.
echo ========================================
echo Setup completed successfully!
echo ========================================
echo.
echo To activate the virtual environment in the future, run:
echo   venv\Scripts\activate.bat
echo.
echo To deactivate, simply type: deactivate
echo.
pause

