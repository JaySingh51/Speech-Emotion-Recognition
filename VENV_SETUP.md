# Virtual Environment Setup Guide

This guide will help you set up a virtual environment for the Speech Emotion Analyzer project.

## Why Use a Virtual Environment?

A virtual environment isolates your project dependencies from your system Python installation, preventing conflicts and making it easier to manage packages.

## Quick Setup

### Windows

**Option 1: Use the setup script (Recommended)**
```bash
setup_env.bat
```

**Option 2: Manual setup**
```bash
# Create virtual environment
python -m venv venv

# Activate it
venv\Scripts\activate.bat

# Upgrade pip
python -m pip install --upgrade pip

# Install dependencies
pip install -r requirements.txt
```

### Linux/macOS

**Option 1: Use the setup script (Recommended)**
```bash
chmod +x setup_env.sh
./setup_env.sh
```

**Option 2: Manual setup**
```bash
# Create virtual environment
python3 -m venv venv

# Activate it
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install dependencies
pip install -r requirements.txt
```

## Activating the Virtual Environment

### Windows
```bash
venv\Scripts\activate.bat
```

Or in PowerShell:
```powershell
venv\Scripts\Activate.ps1
```

### Linux/macOS
```bash
source venv/bin/activate
```

When activated, you'll see `(venv)` at the beginning of your command prompt.

## Deactivating

Simply type:
```bash
deactivate
```

## Installing Dependencies

Once the virtual environment is activated, install all required packages:

```bash
pip install -r requirements.txt
```

## Troubleshooting

### PyAudio Installation Issues (Windows)

If PyAudio fails to install on Windows:

1. Download the appropriate wheel file from: https://www.lfd.uci.edu/~gohlke/pythonlibs/#pyaudio
   - Look for: `PyAudio-0.2.11-cp<version>-cp<version>m-win_amd64.whl`
   - Match the `<version>` to your Python version (e.g., `cp312` for Python 3.12)

2. Install it manually:
   ```bash
   pip install PyAudio-0.2.11-cp312-cp312-win_amd64.whl
   ```

### PyAudio Installation Issues (Linux)

Install system dependencies first:

**Ubuntu/Debian:**
```bash
sudo apt-get update
sudo apt-get install portaudio19-dev python3-pyaudio
```

**Fedora:**
```bash
sudo dnf install portaudio-devel
```

**macOS:**
```bash
brew install portaudio
```

Then install PyAudio:
```bash
pip install pyaudio
```

### Virtual Environment Not Found

If you get an error that the virtual environment doesn't exist:
- Make sure you're in the project directory
- Run the setup script again or create it manually

### Permission Errors (Linux/macOS)

If you get permission errors:
```bash
chmod +x setup_env.sh
```

## Verifying Installation

After setup, verify everything is working:

```bash
# Activate virtual environment
# Windows: venv\Scripts\activate.bat
# Linux/macOS: source venv/bin/activate

# Check Python version
python --version

# Check installed packages
pip list

# Test imports
python -c "import librosa; import tensorflow; import flask; print('All imports successful!')"
```

## Project Structure

After setup, your project should look like:

```
Speech-Emotion-Analyzer/
├── venv/                    # Virtual environment (don't commit this)
├── requirements.txt         # Python dependencies
├── setup_env.bat           # Windows setup script
├── setup_env.sh            # Linux/macOS setup script
├── model.json              # Model architecture
├── saved_models/           # Trained model weights
└── ... (other project files)
```

## Best Practices

1. **Always activate the virtual environment** before working on the project
2. **Don't commit the `venv/` folder** to version control (add it to `.gitignore`)
3. **Update requirements.txt** when adding new dependencies:
   ```bash
   pip freeze > requirements.txt
   ```
4. **Keep dependencies up to date**:
   ```bash
   pip install --upgrade -r requirements.txt
   ```

## Next Steps

After setting up the virtual environment:

1. Activate it (see instructions above)
2. Install dependencies: `pip install -r requirements.txt`
3. Run the application:
   - Web interface: `python app.py`
   - Command line: `python predict_emotion.py output10.wav`

## Need Help?

If you encounter issues:
1. Check that Python is installed: `python --version`
2. Ensure you're using Python 3.6 or higher
3. Try recreating the virtual environment
4. Check the error messages for specific package installation issues

