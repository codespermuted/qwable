"""
gemma-4-12B-coder-fable5-composer2.5 v1 (Q6_K GGUF) — a Gemma 4 12B coding model
distilled on verified Python chain-of-thought + Claude Fable 5 second-attempt traces.
Standalone single-GPU inference demo (~9.11GB, fits on a 12GB+ card).

Prerequisites:
  pip install huggingface_hub llama-cpp-python --break-system-packages

  # Needs a RECENT CUDA build — the model uses the gemma4_unified architecture:
  CMAKE_ARGS="-DGGML_CUDA=on" pip install "llama-cpp-python>=0.3.10" --force-reinstall --no-cache-dir --break-system-packages
"""

import sys
import os
from pathlib import Path

# Single source of truth: read the same settings the `gemmable` agent uses, so
# changing model.* in ~/.gemmable/settings.json also drives this standalone demo.
from harness.config import Settings
_S = Settings.load()

# ──────────────────────────────────────────────
# 1. Model download (runs only on first invocation)
# ──────────────────────────────────────────────
MODEL_REPO = _S.get("model.repo")
MODEL_FILE = _S.get("model.file")
MODEL_DIR = Path.home() / "models"
_KV_MAP = {"f16": 1, "q8_0": 8, "q4_0": 2}


def download_model() -> str:
    from huggingface_hub import hf_hub_download

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    local_path = MODEL_DIR / MODEL_FILE

    if local_path.exists():
        print(f"Model already exists: {local_path}")
        return str(local_path)

    print(f"Downloading model... ({MODEL_REPO}/{MODEL_FILE})")
    print("   Q6_K ~9.11GB — this may take a while depending on your connection.")
    path = hf_hub_download(
        repo_id=MODEL_REPO,
        filename=MODEL_FILE,
        local_dir=str(MODEL_DIR),
        local_dir_use_symlinks=False,
    )
    print(f"Download complete: {path}")
    return path


# ──────────────────────────────────────────────
# 2. Load the model (single GPU — Q6_K fits in ~12GB)
# ──────────────────────────────────────────────
def load_model(model_path: str):
    from llama_cpp import Llama

    print("Loading model onto GPU...")
    kw = dict(
        model_path=model_path,
        n_gpu_layers=-1,           # Offload all layers to GPU
        n_ctx=16384,               # Gemma 4 supports up to 256K; raise if VRAM allows
        n_batch=512,               # Batch size
        flash_attn=True,           # Enable Flash Attention (also required for quantized KV)
        verbose=False,
    )
    kv = _KV_MAP.get(str(_S.get("model.kv_cache_type", "q4_0")).lower())
    if kv and kv != 1:             # q4_0 / q8_0 shrink Gemma's heavy KV cache
        kw["type_k"] = kw["type_v"] = kv
    llm = Llama(**kw)
    print("Model loaded.")
    return llm


# ──────────────────────────────────────────────
# 3. Chat helpers
# ──────────────────────────────────────────────
def _merge_system_into_user(messages: list[dict]) -> list[dict]:
    """Gemma's chat template has no `system` role — fold it into the first user turn."""
    sys_parts = [m["content"] for m in messages if m.get("role") == "system" and m.get("content")]
    if not sys_parts:
        return messages
    sys_text = "\n\n".join(sys_parts)
    rest = [m for m in messages if m.get("role") != "system"]
    out, injected = [], False
    for m in rest:
        if not injected and m.get("role") == "user":
            out.append({"role": "user", "content": sys_text + "\n\n" + m["content"]})
            injected = True
        else:
            out.append(m)
    if not injected:
        out.insert(0, {"role": "user", "content": sys_text})
    return out


def chat(llm, user_message: str, system_prompt: str = None):
    """Single-turn chat (Gemma-safe: system is merged into the user turn)."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_message})

    response = llm.create_chat_completion(
        messages=_merge_system_into_user(messages),
        max_tokens=4096,
        temperature=0.3,   # low temp for coding — deterministic, fewer mistakes
        top_p=0.9,
    )
    return response["choices"][0]["message"]["content"]


def parse_thinking(response: str) -> tuple[str, str]:
    """Split out a <think>...</think> block if present.

    Gemma reasons in the open (usually no tags), so this typically returns
    ("", response) and the reasoning stays inline with the answer.
    """
    if "<think>" in response and "</think>" in response:
        think_start = response.index("<think>") + len("<think>")
        think_end = response.index("</think>")
        return response[think_start:think_end].strip(), response[think_end + len("</think>"):].strip()
    return "", response


# ──────────────────────────────────────────────
# 4. Interactive chat loop
# ──────────────────────────────────────────────
def _fable_system_prompt() -> str:
    """Load the Claude Fable 5 identity layer shipped with the harness."""
    p = Path(__file__).resolve().parent / "harness" / "prompts" / "fable5_identity.md"
    try:
        return p.read_text(encoding="utf-8").strip()
    except OSError:
        return "You are a focused, careful coding assistant. Reason through the problem, then write correct, runnable code."


def interactive_chat(llm):
    system_prompt = _fable_system_prompt()
    history = []

    print("\n" + "=" * 60)
    print("Gemma4-12B-Coder · Composer 2.5 × Fable 5  (Q6_K)")
    print("   gemma4_unified | local GPU")
    print("=" * 60)
    print("Commands: /quit (exit) | /clear (reset chat) | /think off|on (toggle thinking)")
    print("=" * 60 + "\n")

    show_thinking = True

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not user_input:
            continue
        if user_input == "/quit":
            print("Goodbye.")
            break
        if user_input == "/clear":
            history.clear()
            print("Conversation cleared.\n")
            continue
        if user_input.startswith("/think"):
            arg = user_input.split()[-1] if len(user_input.split()) > 1 else ""
            show_thinking = arg != "off"
            print(f"Thinking display: {'ON' if show_thinking else 'OFF'}\n")
            continue

        # Build multi-turn history, then make it Gemma-safe
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(history)
        messages.append({"role": "user", "content": user_input})

        print("Generating...", end="", flush=True)

        response = llm.create_chat_completion(
            messages=_merge_system_into_user(messages),
            max_tokens=4096,
            temperature=0.3,
            top_p=0.9,
        )

        assistant_msg = response["choices"][0]["message"]["content"]
        thinking, answer = parse_thinking(assistant_msg)

        print("\r" + " " * 20 + "\r", end="")  # Clear the "Generating..." line

        if thinking and show_thinking:
            print(f"Thinking:\n{thinking}\n")
        print(f"Assistant: {answer}\n")

        # Store the full assistant message in history
        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": assistant_msg})

        # Drop old messages if the history gets too long (context management)
        if len(history) > 20:
            history = history[-16:]


# ──────────────────────────────────────────────
# 5. One-shot inference example (for scripting)
# ──────────────────────────────────────────────
def single_inference_example(llm):
    """One-shot coding example — usable directly from a script."""
    prompt = (
        "Write a Python function `merge_intervals(intervals)` that merges all "
        "overlapping intervals and returns them sorted by start. Include edge-case "
        "handling and a couple of doctest examples."
    )

    print(f"Prompt: {prompt}\n")
    response = chat(llm, prompt, system_prompt=_fable_system_prompt())
    thinking, answer = parse_thinking(response)

    if thinking:
        print(f"Thinking:\n{thinking}\n")
    print(f"Answer:\n{answer}")


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
if __name__ == "__main__":
    model_path = download_model()
    llm = load_model(model_path)

    if len(sys.argv) > 1 and sys.argv[1] == "--demo":
        single_inference_example(llm)
    else:
        interactive_chat(llm)
