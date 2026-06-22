#!/bin/bash
# ──────────────────────────────────────────────
# gemma-4-12B-coder-fable5-composer2.5 v1 (Gemma 4 12B coder)
# Environment setup script (Ubuntu + CUDA 12.x)
# ──────────────────────────────────────────────

set -e

echo "================================================"
echo "  Setup: Gemma4-12B-Coder · Composer 2.5 x Fable 5 (Q6_K)"
echo "  Target: NVIDIA GPU, 12GB+ VRAM (single GPU OK)"
echo "================================================"

# 1. GPU check
echo ""
echo "Checking GPUs..."
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
else
    echo "nvidia-smi not found. Check your CUDA driver installation."
    exit 1
fi

# 2. Install huggingface_hub
echo ""
echo "Installing huggingface_hub..."
pip install huggingface_hub --break-system-packages -q

# 3. Install llama-cpp-python CUDA build
echo ""
echo "Installing llama-cpp-python (CUDA build)..."
echo "   This includes a compile step and may take a few minutes..."
echo "   NOTE: the model uses the gemma4_unified architecture — a recent build is required."
CMAKE_ARGS="-DGGML_CUDA=on" \
pip install "llama-cpp-python>=0.3.10" \
    --force-reinstall \
    --no-cache-dir \
    --break-system-packages

# 4. Verify install
echo ""
echo "Verifying installation..."
python3 -c "
from llama_cpp import Llama
print('llama-cpp-python installed')
import llama_cpp
print(f'   version: {llama_cpp.__version__}')
"

# 5. Pre-download model (optional)
echo ""
read -p "Download the model now? (Q6_K ~9.11GB) [y/N]: " download_now

if [[ "$download_now" =~ ^[Yy]$ ]]; then
    python3 -c "
from huggingface_hub import hf_hub_download
from pathlib import Path

model_dir = Path.home() / 'models'
model_dir.mkdir(parents=True, exist_ok=True)

print('Starting download...')
path = hf_hub_download(
    repo_id='yuxinlu1/gemma-4-12B-coder-fable5-composer2.5-v1-GGUF',
    filename='gemma4-coding-Q6_K.gguf',
    local_dir=str(model_dir),
    local_dir_use_symlinks=False,
)
print(f'Download complete: {path}')
"
fi

echo ""
echo "================================================"
echo "  Setup complete!"
echo ""
echo "  How to run:"
echo "    gemmable                         # Interactive coding agent (in any project)"
echo "    python3 run_gemmable.py          # Standalone chat demo"
echo "    python3 run_gemmable.py --demo   # One-shot inference example"
echo "================================================"
