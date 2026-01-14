#!/bin/bash
# Football Analytics - Environment Setup Script
# 
# This script creates a Python virtual environment and installs all dependencies.
#
# Usage:
#   chmod +x setup.sh
#   ./setup.sh
#
# Or run with bash:
#   bash setup.sh

set -e  # Exit on error

echo "============================================================"
echo "Football Analytics - Environment Setup"
echo "============================================================"
echo ""

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# Check Python version
echo "Checking Python installation..."
if command -v python3 &> /dev/null; then
    PYTHON_CMD="python3"
elif command -v python &> /dev/null; then
    PYTHON_CMD="python"
else
    echo "Error: Python is not installed or not in PATH"
    echo "Please install Python 3.8+ and try again"
    exit 1
fi

PYTHON_VERSION=$($PYTHON_CMD --version 2>&1 | cut -d' ' -f2)
echo "  Found: $PYTHON_CMD ($PYTHON_VERSION)"

# Check Python version is 3.8+
MAJOR_VERSION=$($PYTHON_CMD -c "import sys; print(sys.version_info.major)")
MINOR_VERSION=$($PYTHON_CMD -c "import sys; print(sys.version_info.minor)")

if [ "$MAJOR_VERSION" -lt 3 ] || ([ "$MAJOR_VERSION" -eq 3 ] && [ "$MINOR_VERSION" -lt 8 ]); then
    echo "Error: Python 3.8+ is required (found $PYTHON_VERSION)"
    exit 1
fi

echo ""

# Create virtual environment
VENV_DIR="venv"
if [ -d "$VENV_DIR" ]; then
    echo "Virtual environment already exists at: $VENV_DIR"
    read -p "Do you want to recreate it? (y/N): " -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "Removing existing virtual environment..."
        rm -rf "$VENV_DIR"
    else
        echo "Using existing virtual environment"
    fi
fi

if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment..."
    $PYTHON_CMD -m venv "$VENV_DIR"
    echo "  Created: $VENV_DIR/"
fi

echo ""

# Activate virtual environment
echo "Activating virtual environment..."
source "$VENV_DIR/bin/activate"

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip --quiet

echo ""

# Install dependencies
echo "Installing dependencies from requirements.txt..."
pip install -r requirements.txt

echo ""

# Verify installation
echo "Verifying installation..."
echo ""

echo "  Checking PyTorch..."
python -c "import torch; print(f'    PyTorch: {torch.__version__}')"

echo "  Checking CUDA/MPS availability..."
python -c "
import torch
if torch.cuda.is_available():
    print(f'    CUDA: Available ({torch.cuda.get_device_name(0)})')
elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
    print('    MPS: Available (Apple Silicon)')
else:
    print('    GPU: Not available (using CPU)')
"

echo "  Checking Ultralytics (YOLO)..."
python -c "import ultralytics; print(f'    Ultralytics: {ultralytics.__version__}')"

echo "  Checking HuggingFace Hub..."
python -c "import huggingface_hub; print(f'    HuggingFace Hub: {huggingface_hub.__version__}')"

echo "  Checking OpenCV..."
python -c "import cv2; print(f'    OpenCV: {cv2.__version__}')"

echo ""
echo "============================================================"
echo "Setup Complete!"
echo "============================================================"
echo ""
echo "To activate the environment, run:"
echo "  source venv/bin/activate"
echo ""
echo "Quick start:"
echo "  # Detect players in a video"
echo "  python scripts/detect.py --video your_video.mp4 --model-type yolo11"
echo ""
echo "  # Download Soccana dataset"
echo "  python scripts/download_soccana_dataset.py"
echo ""
echo "  # Fine-tune Soccana model"
echo "  python scripts/finetune_soccana.py --epochs 50"
echo ""
