#!/usr/bin/env bash
set -e

VENV_NAME=".venv"
PYTHON_BIN="python3"

echo "=== Emotion Cam environment setup ==="

# sprawdzenie dostępności interpretera Python
if ! command -v ${PYTHON_BIN} >/dev/null 2>&1; then
  echo "ERROR: python3 not found"
  exit 1
fi

# odczyt wersji Pythona
PY_VER=$(${PYTHON_BIN} -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
echo "Using Python ${PY_VER}"

# utworzenie wirtualnego środowiska
if [ ! -d "${VENV_NAME}" ]; then
  echo "Creating virtual environment: ${VENV_NAME}"
  ${PYTHON_BIN} -m venv ${VENV_NAME}
else
  echo "Virtual environment already exists: ${VENV_NAME}"
fi

# aktywacja wirtualnego środowiska
# shellcheck disable=SC1091
source ${VENV_NAME}/bin/activate

# aktualizacja narzędzi pip
python -m pip install --upgrade pip setuptools wheel

# instalacja zależności projektu
# torch instaluje backend MPS automatycznie na macOS
# opencv-python zawiera klasyfikatory Haar
# mediapipe nie jest używany celowo
echo "Installing dependencies..."

pip install \
  numpy \
  pillow \
  opencv-python \
  torch \
  torchvision

# test poprawności instalacji bibliotek
echo "Running sanity checks..."

python - << 'EOF'
import torch
import cv2
import numpy as np

print("Torch version:", torch.__version__)
print("MPS available:", torch.backends.mps.is_available())
print("OpenCV version:", cv2.__version__)
print("NumPy version:", np.__version__)

if not torch.backends.mps.is_available():
    print("WARNING: MPS not available – will fall back to CPU")
else:
    print("MPS backend ready")
EOF

echo ""
echo "=== Setup complete ==="
echo ""
echo "Next steps:"
echo "  source ${VENV_NAME}/bin/activate"
echo "  python realtime_emotion_affectnet8.py"

# uruchomienie aplikacji
# source .venv/bin/activate
# python realtime_emotion_affectnet8_opencv.py
