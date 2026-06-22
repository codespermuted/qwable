# 📖 Qwable

**Local AI coding agent** — the Fable-5 upgrade of [Qwopus](https://github.com/codespermuted/qwopus).

Qwable runs **[Qwable-9B-Claude-Fable-5](https://huggingface.co/empero-ai/Qwable-9B-Claude-Fable-5)** — a Qwen3.5-9B model knowledge-distilled from **Claude Fable 5** — and layers the **Claude Fable 5 system prompt** on top so the small local student behaves like its teacher. Like Claude Code, but runs entirely on your own GPU.

> **What changed from Qwopus (v0.1 → v0.2)**
> - **Model:** `Qwen3.5-27B-Claude-4.6-Opus-Reasoning-Distilled` (~19.4 GB) → `Qwable-9B-Claude-Fable-5` (~6.2 GB Q5_K_M). Smaller, newer teacher, runs on a single 8 GB+ card.
> - **System prompt:** the harness now combines the **Claude Fable 5 system prompt** (identity + behavior) with the local agent operating layer (tools, project index, JSON tool protocol). See [System Prompt](#system-prompt).

---

## Installation

```bash
# 1. Install Qwable
pip install git+https://github.com/codespermuted/qwable.git

# 2. Build llama-cpp-python with CUDA (required for GPU acceleration)
CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python --force-reinstall --no-cache-dir
```

The model (~6.2 GB) is downloaded automatically on first run.

## System Requirements

- **GPU**: NVIDIA, **8 GB+ VRAM** (e.g. RTX 3060/4060, 3090, 4090 — single GPU is enough)
- **CUDA**: 12.0+
- **Python**: 3.10+
- **OS**: Linux

GPUs are auto-detected, and you'll see a clear message if VRAM is insufficient. For tighter VRAM, point `model.file` in `~/.qwable/settings.json` at a smaller quant (`Q4_K_M` ~5.4 GB, `IQ4_XS`, `Q3_K_M`).

---

## Usage

```bash
# Run inside any project folder
cd your-project/
qwable

# One-shot mode
qwable "Explain the structure of this project"

# Specify a working directory
qwable --cwd /path/to/project
```

### Commands

Run `/help` to see the full list.

| Command | Description |
|---------|-------------|
| `/help` | Show help |
| `/status` | Session info |
| `/clear` | Reset the conversation |
| `/save` | Save the session |
| `/resume <id>` | Resume a session |
| `/quit` | Exit |
| `!command` | Run a shell command directly |

### Tools

Tools Qwable uses autonomously:

**Bash** · **FileRead** · **FileWrite** · **FileEdit** · **Glob** · **Grep**

---

## System Prompt

Qwable's distinguishing feature is *combining* two layers into the system prompt:

1. **Identity layer** — the [Claude Fable 5 system prompt](https://github.com/elder-plinius/CL4R1T4S/blob/main/ANTHROPIC/CLAUDE-FABLE-5.md). Since the model is *distilled from* Fable 5, giving it Fable 5's own prompt re-aligns the student with the teacher's persona, tone, and safety behavior.
2. **Operating layer** — re-grounds the model as a **local CLI coding agent**: the tools that actually exist here (Bash/FileRead/…), the JSON tool-call protocol, the project index, and accuracy/focus/safety rules. It explicitly tells the model to *ignore* the chat-product tools the Fable 5 prompt assumes (web_search, artifacts, computer use, MCP apps, …) because they don't exist in this environment.

The two prompt files ship in [`harness/prompts/`](harness/prompts/): the full verbatim prompt (`fable5_system.md`) and a compact behavioral core (`fable5_identity.md`, the identity/behavior sections only).

Set the mode in `~/.qwable/settings.json` under `model.system_prompt_mode`:

| Mode | What it sends | When |
|------|---------------|------|
| `fable` *(default)* | Fable 5 behavioral core + operating layer | Balanced. Fits comfortably in context. |
| `fable-full` | **Entire** verbatim Fable 5 prompt + operating layer | Maximum fidelity. ~30k tokens — needs a large context window (much of the chat-product tool block is irrelevant to a CLI agent). |
| `lite` | Operating layer only | Original Qwopus behavior, no Fable 5 identity. |

> **Honest note:** the full Fable 5 prompt is ~1,600 lines / ~120 KB. Most of it describes chat-product tools that don't exist in a local CLI. On a 9 B model with an 8–32 K context window, stuffing all of it crowds out the conversation and can *degrade* quality, which is why `fable` (the curated behavioral core) is the default. Use `fable-full` only if you have the context budget and want literal fidelity.

---

## How It Works

```
User input → LLM reasoning → Tool call → Feed result back → Re-reason → Answer
```

- Local GPU inference via llama.cpp
- Automatic multi-GPU sharding (when more than one GPU is present)
- Dangerous commands require user confirmation
- Repeated identical tool calls are auto-stopped (hallucination guard)

---

## Credits

### Model
- **[Qwable-9B-Claude-Fable-5](https://huggingface.co/empero-ai/Qwable-9B-Claude-Fable-5)** — empero-ai · full fine-tune / distillation of [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) on the `Glint-Research/Fable-5-traces` and `Roman1111111/gpt5.5-terminal` datasets · Apache 2.0
- **[GGUF quantization](https://huggingface.co/mradermacher/Qwable-9B-Claude-Fable-5-GGUF)** — mradermacher

### System Prompt
- **[CL4R1T4S — CLAUDE-FABLE-5](https://github.com/elder-plinius/CL4R1T4S/blob/main/ANTHROPIC/CLAUDE-FABLE-5.md)** — published Claude Fable 5 system prompt, used as the identity layer.

### Inference Engine
- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** — Georgi Gerganov · MIT
- **[llama-cpp-python](https://github.com/abetlen/llama-cpp-python)** — Andrei Betlen · MIT

### Architectural References
- **[Claude Code](https://docs.anthropic.com/en/docs/claude-code)** — Anthropic
- **[Claw Code](https://github.com/instructkr/claw-code)** — instructkr
- **[Qwopus](https://github.com/codespermuted/qwopus)** — the Opus-distilled predecessor this is forked from

### Other
- **[Rich](https://github.com/Textualize/rich)** · **[prompt_toolkit](https://github.com/prompt-toolkit/python-prompt-toolkit)** · **[Hugging Face Hub](https://github.com/huggingface/huggingface_hub)**

---

## Disclaimer

- This is a **personal project** unaffiliated with Anthropic or Alibaba/Qwen.
- The Claude Fable 5 system prompt is sourced from the public CL4R1T4S repository and used here as a behavioral prompt for a *distilled* open model. The model is **not** Claude and is not produced or endorsed by Anthropic.
- No Claude Code source code was copied; the architecture was independently implemented based on publicly documented patterns.
- Model output always requires verification. Production use is at the user's own risk.

## License

MIT — [LICENSE](LICENSE)
