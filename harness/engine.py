"""Local LLM engine — llama-cpp-python wrapper for the harness."""
from __future__ import annotations

import logging
from pathlib import Path

from .config import DEFAULTS
from .gpu import detect_gpus, build_llama_config, print_gpu_summary

logger = logging.getLogger(__name__)

_llm = None
_n_ctx = 8192  # Set when the model is loaded
_merge_system = True  # Set when the model loads — Gemma has no `system` role

# Defaults come from config.DEFAULTS (the single source of truth); overridable in settings.json
DEFAULT_REPO = DEFAULTS["model"]["repo"]
DEFAULT_FILE = DEFAULTS["model"]["file"]
MODEL_DIR = Path.home() / "models"


def get_llm():
    """Load the local model (singleton). Auto-detects GPU configuration."""
    global _llm
    if _llm is not None:
        return _llm

    from llama_cpp import Llama
    from huggingface_hub import hf_hub_download

    # Load model settings from settings.json
    from .config import Settings
    settings = Settings.load()
    model_repo = settings.get("model.repo", DEFAULT_REPO)
    model_file = settings.get("model.file", DEFAULT_FILE)
    global _merge_system
    _merge_system = settings.get("model.merge_system_into_user", True)

    # Detect GPUs and build config
    gpus = detect_gpus()
    print("Detecting GPUs:")
    if gpus:
        print_gpu_summary(gpus)
    config = build_llama_config(gpus, settings.get("model.min_vram_mb"))

    # KV cache dtype — q4_0/q8_0 shrink Gemma's heavy iSWA KV cache (needs flash attn).
    # ggml type ids: f16=1, q4_0=2, q8_0=8.
    kv_type = str(settings.get("model.kv_cache_type", "q4_0")).lower()
    kv_map = {"f16": 1, "q8_0": 8, "q4_0": 2}
    if kv_type in kv_map and kv_type != "f16":
        config["type_k"] = config["type_v"] = kv_map[kv_type]

    # Download model if needed
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / model_file

    if not model_path.exists():
        print(f"Downloading model: {model_file}")
        hf_hub_download(
            repo_id=model_repo,
            filename=model_file,
            local_dir=str(MODEL_DIR),
            local_dir_use_symlinks=False,
        )
        print("Download complete.")

    # Load the model
    n_gpus = len(gpus)
    split_info = f", tensor_split={config.get('tensor_split', 'auto')}" if n_gpus > 1 else ""
    print(f"Loading model (n_ctx={config['n_ctx']}, {n_gpus} GPU(s){split_info})...")

    global _n_ctx
    _n_ctx = config["n_ctx"]
    _llm = Llama(model_path=str(model_path), **config)
    print("Model loaded.\n")
    return _llm


def get_n_ctx() -> int:
    """Return the context window size (use after get_llm() has been called)."""
    return _n_ctx


def _prepare_messages(messages: list[dict]) -> list[dict]:
    """Adapt messages to the model's chat template.

    Gemma's chat template has no `system` role and rejects it. When
    `model.merge_system_into_user` is set, fold any leading system message into
    the first user turn so the Gemma template applies cleanly.
    """
    if not _merge_system:
        return messages
    sys_parts = [m["content"] for m in messages if m.get("role") == "system" and m.get("content")]
    if not sys_parts:
        return messages
    sys_text = "\n\n".join(sys_parts)
    rest = [m for m in messages if m.get("role") != "system"]
    merged: list[dict] = []
    injected = False
    for m in rest:
        if not injected and m.get("role") == "user":
            merged.append({"role": "user", "content": sys_text + "\n\n" + m["content"]})
            injected = True
        else:
            merged.append(m)
    if not injected:  # no user turn yet — seed one with the system text
        merged.insert(0, {"role": "user", "content": sys_text})
    return merged


def chat_completion(messages: list[dict], max_tokens: int = 4096, temperature: float = 0.3) -> dict:
    """Run a chat completion and return the raw response dict."""
    llm = get_llm()
    return llm.create_chat_completion(
        messages=_prepare_messages(messages),
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=0.9,
    )


def chat_completion_stream(messages: list[dict], max_tokens: int = 4096, temperature: float = 0.3):
    """Streaming chat completion. Yields tokens one at a time."""
    llm = get_llm()
    stream = llm.create_chat_completion(
        messages=_prepare_messages(messages),
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=0.9,
        stream=True,
    )
    for chunk in stream:
        delta = chunk["choices"][0].get("delta", {})
        content = delta.get("content", "")
        if content:
            yield content


def strip_thinking(text: str) -> tuple[str, str]:
    """Split out <think>...</think> reasoning, returning (thinking, answer).

    Gemma reasons "in the open" — its chain-of-thought is part of the visible
    answer rather than wrapped in <think> tags — so we ONLY special-case explicit
    <think> tags (harmless if absent) and never strip prose heuristically, which
    would wrongly hide the coder's reasoning about edge cases and approach.
    """
    import re

    # Handle <think>...</think> blocks (there may be several)
    pattern = re.compile(r"<think>(.*?)</think>", re.DOTALL)
    thinking_parts = pattern.findall(text)
    if thinking_parts:
        thinking = "\n".join(p.strip() for p in thinking_parts)
        answer = pattern.sub("", text).strip()
        return thinking, answer

    # Handle a leading </think> (the model sometimes omits the opening tag)
    if text.lstrip().startswith("</think>"):
        answer = text.split("</think>", 1)[1].strip()
        return "", answer

    return "", text
