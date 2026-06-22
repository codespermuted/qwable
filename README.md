# 🐤 Gemmable

**Local AI coding agent** — the Gemma-4 coder edition, evolved from [Qwable](https://github.com/codespermuted/qwable) ← [Qwopus](https://github.com/codespermuted/qwopus).

Gemmable runs **[gemma-4-12B-coder-fable5-composer2.5](https://huggingface.co/yuxinlu1/gemma-4-12B-coder-fable5-composer2.5-v1-GGUF)** — a Gemma 4 12B model fine-tuned on **verified Python chain-of-thought** plus **Claude Fable 5** second-attempt traces — and (per the project's premise) layers the **Claude Fable 5 system prompt** on top. Like Claude Code, but runs entirely on your own GPU.

> **What changed (v0.2 Qwable → v0.3 Gemmable)**
> - **Model:** `Qwable-9B-Claude-Fable-5` (Qwen, ~6.2 GB) → `gemma-4-12B-coder-fable5-composer2.5` **Q6_K** (~9.11 GB). A coding-focused Gemma 4 12B — by far the most-adopted Fable-5 distillation, and a *real* coding distill (verified-test CoT) rather than a style copy.
> - **Adapted for Gemma** (see [Gemma notes](#adapted-for-gemma)): system-prompt folding, open-reasoning live streaming, `gemma4_unified` build requirement, 256 K context.

---

## Installation

```bash
# 1. Install Gemmable
pip install git+https://github.com/codespermuted/gemmable.git

# 2. Build llama-cpp-python with CUDA — must be a RECENT build (gemma4_unified arch)
CMAKE_ARGS="-DGGML_CUDA=on" pip install "llama-cpp-python>=0.3.10" --force-reinstall --no-cache-dir
```

The model (~9.11 GB) is downloaded automatically on first run.

## System Requirements

- **GPU**: NVIDIA, **12 GB+ VRAM** for the default Q6_K (e.g. RTX 3060 12 GB, 4070, 3090, 4090)
- **CUDA**: 12.0+ · **Python**: 3.10+ · **OS**: Linux
- **8 GB card?** Set `model.file` to `gemma4-coding-Q4_K_M.gguf` (~6.87 GB) in `~/.gemmable/settings.json`.

---

## Usage

```bash
cd your-project/
gemmable                                  # interactive agent
gemmable "Explain the structure of this project"   # one-shot
gemmable --cwd /path/to/project
```

### Commands
`/help` `/status` `/clear` `/save` `/resume <id>` `/quit` · `!command` runs a shell command directly.

### Tools
**Bash** · **FileRead** · **FileWrite** · **FileEdit** · **Glob** · **Grep**

---

## The model

`gemma-4-12B-coder-fable5-composer2.5` (yuxinlu1) — a focused fine-tune of `google/gemma-4-12B-it`:

- **Main set:** *real* Composer 2.5 chain-of-thought, kept **only where the generated code passed the task's tests**.
- **Aux set:** the cases Composer 2.5 got wrong, **re-solved by Claude Fable 5** and again gated on passing tests.
- **256 K context**, Apache-2.0, `gemma4_unified` architecture.

**Pick your size** (set `model.file` in `~/.gemmable/settings.json`):

| Quant | Size | Note |
|------|------|------|
| Q2_K | 4.5 GB | tiniest |
| Q3_K_M | 5.7 GB | good for 8 GB |
| Q4_K_M | 6.87 GB | sweet spot |
| **Q6_K** | **9.11 GB** | **near-lossless (default)** |
| Q8_0 | 11.8 GB | basically full quality |

> **Benchmark (author-reported, v2 line):** on tau2-bench `telecom` (agentic tool-use), base `gemma-4-12B-it` scored ~15 % vs ~55 % for the **agentic v2** variant. That's the maintainer's number on their own harness — treat it as a claim, not an independent result. The default here is the **v1 coder**; for an agentic CLI you may prefer the [agentic v2](https://huggingface.co/yuxinlu1/gemma-4-12B-agentic-fable5-composer2.5-v2-3.5x-tau2-GGUF) (`gemma4-v2-Q6_K.gguf`).

---

## Adapted for Gemma

Gemma is not Qwen, so the harness was adjusted (not just re-pointed):

- **No `system` role.** Gemma's chat template rejects a system role, so the combined system prompt is **folded into the first user turn** (`model.merge_system_into_user`, default `true`). Without this, inference errors out.
- **Open reasoning, not `<think>` tags.** This model reasons in the open and then writes code. So streaming prints **every token live** (`ui.buffer_thinking: false`) and `strip_thinking` no longer applies the Qwen-style heuristic that would wrongly hide reasoning.
- **`gemma4_unified` architecture.** Requires a recent `llama-cpp-python` (≥ 0.3.10); older builds won't load the GGUF.
- **VRAM / context.** Gate raised to ~12 GB for Q6_K; context auto-scales with free VRAM (up to 64 K here; the model itself supports 256 K).
- **Low temperature** (0.3) by default — better for code.

---

## System Prompt

Per the project premise, the system prompt **combines** two layers:

1. **Identity layer** — the [Claude Fable 5 system prompt](https://github.com/elder-plinius/CL4R1T4S/blob/main/ANTHROPIC/CLAUDE-FABLE-5.md) (this model is partly distilled from Fable 5).
2. **Operating layer** — re-grounds the model as a **local CLI coding agent**: the real tools, the JSON tool protocol, the project index, and accuracy/focus/safety rules. It tells the model to ignore chat-product tools (web_search, artifacts, MCP apps…) that don't exist here.

Set `model.system_prompt_mode` in `~/.gemmable/settings.json`:

| Mode | What it sends | Notes |
|------|---------------|-------|
| `fable` *(default)* | Fable 5 behavioral core + operating layer | the project's premise — Claude persona over a local coder |
| `fable-full` | **entire** verbatim Fable 5 prompt + operating layer | ~30 k tokens; fine given 256 K context but mostly chat-product tooling |
| `lite` | operating layer only | clean coding instructions, no persona overlay |

> **Trade-off to know:** this is a *coder* distill (verified Python CoT), not a general Claude-persona distill. Layering the chat-product Fable 5 prompt adds persona/tone but little coding capability — `lite` keeps the model maximally focused. `fable` is the default to honor the project's design; switch freely.

---

## Credits

**Model** — [yuxinlu1/gemma-4-12B-coder-fable5-composer2.5](https://huggingface.co/yuxinlu1/gemma-4-12B-coder-fable5-composer2.5-v1-GGUF) · fine-tune of [google/gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it) · Apache-2.0
**System prompt** — [CL4R1T4S / CLAUDE-FABLE-5](https://github.com/elder-plinius/CL4R1T4S/blob/main/ANTHROPIC/CLAUDE-FABLE-5.md)
**Inference** — [llama.cpp](https://github.com/ggml-org/llama.cpp) · [llama-cpp-python](https://github.com/abetlen/llama-cpp-python)
**Lineage** — [Qwable](https://github.com/codespermuted/qwable) (Qwen/Fable-5) · [Qwopus](https://github.com/codespermuted/qwopus) (Qwen/Opus-4.6)
**Refs** — [Claude Code](https://docs.anthropic.com/en/docs/claude-code) · [Claw Code](https://github.com/instructkr/claw-code) · [Rich](https://github.com/Textualize/rich) · [prompt_toolkit](https://github.com/prompt-toolkit/python-prompt-toolkit)

---

## Disclaimer

- Personal project, unaffiliated with Anthropic or Google/Gemma.
- The Claude Fable 5 system prompt is from the public CL4R1T4S repo and used here as a behavioral prompt for an open model. The model is **not** Claude and is not endorsed by Anthropic.
- No Claude Code source was copied; the architecture is an independent implementation of publicly documented patterns.
- Model output always requires verification. Production use is at your own risk.

## License

MIT — [LICENSE](LICENSE)
