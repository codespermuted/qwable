"""GPU detection and model configuration."""
from __future__ import annotations

import os
import subprocess
import logging

logger = logging.getLogger(__name__)

# Minimum VRAM (MB) for the default Q6_K model (~9.11GB) plus context headroom.
# ~12GB lands a usable context; for 8GB cards switch model.file to Q4_K_M (~6.87GB).
MIN_TOTAL_VRAM_MB = 11_000


def detect_gpus() -> list[dict]:
    """Detect NVIDIA GPUs and their VRAM. Returns a list of {name, total_mb, free_mb}.

    Honors CUDA_VISIBLE_DEVICES — nvidia-smi lists all physical GPUs, but llama.cpp
    only sees the ones CUDA exposes. Without this filter, pinning (e.g.
    CUDA_VISIBLE_DEVICES=1) builds a tensor_split for GPUs CUDA can't use and the
    context fails to create.
    """
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode != 0:
            return []
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []

    gpus = []
    for line in result.stdout.strip().split("\n"):
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            gpus.append({
                "name": parts[0],
                "total_mb": int(parts[1]),
                "free_mb": int(parts[2]),
            })

    # Restrict to the GPUs CUDA actually exposes, in CUDA_VISIBLE_DEVICES order.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        if visible.strip() == "":
            return []  # explicitly no GPUs
        selected = []
        for tok in visible.split(","):
            tok = tok.strip()
            if tok.isdigit() and int(tok) < len(gpus):
                selected.append(gpus[int(tok)])
            # non-integer (UUID) tokens: can't map from nvidia-smi index — skip filtering
        if selected:
            return selected
    return gpus


def build_llama_config(gpus: list[dict], min_vram_mb: int | None = None) -> dict:
    """
    Build a llama.cpp config based on available GPUs.
    Returns a dict containing n_gpu_layers, tensor_split, n_ctx, etc.
    Raises RuntimeError if there is not enough VRAM.

    min_vram_mb: VRAM floor for the chosen model/quant. Defaults to
    MIN_TOTAL_VRAM_MB (tuned for the Q6_K default ~9.11GB); override via
    settings model.min_vram_mb when you switch to a bigger/smaller model.
    """
    min_vram = min_vram_mb or MIN_TOTAL_VRAM_MB
    if not gpus:
        raise RuntimeError(
            "No NVIDIA GPU detected.\n"
            "Gemmable's default Q6_K model (~9.11GB) wants ~12GB of total VRAM.\n"
            "For 8GB cards, set model.file to a smaller quant (e.g. gemma4-coding-Q4_K_M.gguf,\n"
            "~6.87GB) in ~/.gemmable/settings.json."
        )

    total_vram = sum(g["total_mb"] for g in gpus)
    total_free = sum(g["free_mb"] for g in gpus)

    if total_vram < min_vram:
        gpu_info = ", ".join(f"{g['name']} ({g['total_mb']}MB)" for g in gpus)
        raise RuntimeError(
            f"Insufficient VRAM: {total_vram:,}MB across {len(gpus)} GPU(s).\n"
            f"  GPU: {gpu_info}\n"
            f"  Required: ~{min_vram:,}MB for Q6_K (Gemma 4 12B, ~9.11GB).\n"
            f"\n"
            f"Alternatives (set model.file in ~/.gemmable/settings.json):\n"
            f"  - gemma4-coding-Q4_K_M.gguf  (~6.87GB, sweet spot for 8GB)\n"
            f"  - gemma4-coding-Q3_K_M.gguf  (~5.7GB)\n"
            f"  - gemma4-coding-Q2_K.gguf    (~4.5GB, runs almost anywhere)\n"
            f"  - or add more GPU VRAM"
        )

    if total_free < min_vram:
        gpu_info = ", ".join(f"{g['name']} (free {g['free_mb']}MB)" for g in gpus)
        raise RuntimeError(
            f"Insufficient free VRAM: {total_free:,}MB free across {len(gpus)} GPU(s).\n"
            f"  GPU: {gpu_info}\n"
            f"  Required: ~{min_vram:,}MB free.\n"
            f"\n"
            f"Stop other GPU processes to free VRAM (check with nvidia-smi)."
        )

    # Build tensor_split proportional to each GPU's VRAM
    if len(gpus) == 1:
        tensor_split = None
    else:
        total = sum(g["total_mb"] for g in gpus)
        tensor_split = [g["total_mb"] / total for g in gpus]

    # Adjust context size based on free VRAM. Gemma 4 supports up to 256K, but the
    # KV cache grows with n_ctx, so scale it to the headroom above the model weights.
    headroom = total_free - MIN_TOTAL_VRAM_MB
    if headroom > 20000:
        n_ctx = 65536
    elif headroom > 12000:
        n_ctx = 32768
    elif headroom > 8000:
        n_ctx = 24576
    elif headroom > 4000:
        n_ctx = 16384
    else:
        n_ctx = 8192

    config = {
        "n_gpu_layers": -1,
        "n_ctx": n_ctx,
        "n_batch": 512,
        "flash_attn": True,
        "verbose": False,
    }
    if tensor_split:
        config["tensor_split"] = tensor_split

    return config


def print_gpu_summary(gpus: list[dict]):
    """Pretty-print a GPU summary."""
    for i, g in enumerate(gpus):
        print(f"  GPU {i}: {g['name']} — total {g['total_mb']:,}MB, free {g['free_mb']:,}MB")


def format_gpu_info(gpus: list[dict]) -> str:
    """Format GPU info as a single-line string."""
    if not gpus:
        return ""
    parts = []
    for g in gpus:
        parts.append(f"{g['name']} ({g['total_mb']:,}MB)")
    return "GPU: " + " + ".join(parts)
