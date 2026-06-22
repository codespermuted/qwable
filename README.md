# 🐤 Gemmable

A **local AI coding agent** — like Claude Code, but runs entirely on your own GPU.

It drives **[gemma-4-12B-coder-fable5-composer2.5](https://huggingface.co/yuxinlu1/gemma-4-12B-coder-fable5-composer2.5-v1-GGUF)** (a Gemma 4 12B model distilled on verified Python reasoning + Claude Fable 5 traces) and layers the **Claude Fable 5 system prompt** on top. Lineage: [Qwopus](https://github.com/codespermuted/qwopus) (Opus distill) → [Qwable](https://github.com/codespermuted/qwable) (Fable distill) → **Gemmable** (Gemma coder).

---

## Quick start

```bash
# one-time: build + install (CUDA, recent build — the model is gemma4_unified arch)
cd gemmable
uv venv .venv
CMAKE_ARGS="-DGGML_CUDA=on" .venv/bin/pip install "llama-cpp-python>=0.3.10"
.venv/bin/pip install -e .

# run — inside the project you want to work on (NOT your home dir)
source .venv/bin/activate
cd ~/my-project
gemmable                       # interactive
gemmable "explain this repo"   # one-shot
```

The model (~9 GB) downloads automatically on first run. Pin to one GPU with
`CUDA_VISIBLE_DEVICES=0 gemmable`.

> ⚠️ **Run it inside a project folder.** In `$HOME` it tries to index your whole home
> directory and search gets noisy.

---

## Requirements

- **NVIDIA GPU, 12 GB+** for the default Q6_K (≈9 GB weights). 8 GB? use a smaller quant (below).
- CUDA 12.x · Python 3.10+ · Linux

## Measured VRAM (Q6_K, RTX 5060 Ti)

| Setup | Context | VRAM |
|---|---|---|
| 1 GPU | 16K | ~11.5 GB |
| 2 GPUs (split) | 64K | ~9 GB **per GPU** |
| 2 GPUs (split) | 128K | ~13 GB per GPU |

KV cache defaults to **q4_0** (≈4× lighter than f16, near-lossless) — without it the
default context nearly fills a 16 GB card.

---

## Commands & tools

In the REPL: `/help` `/status` `/clear` `/save` `/resume <id>` `/quit`, and `!cmd` to run a shell command.

Tools the agent uses: **Bash · FileRead · FileWrite · FileEdit · Glob · Grep**.

## Settings — `~/.gemmable/settings.json`

| Key | Default | Notes |
|---|---|---|
| `model.file` | `gemma4-coding-Q6_K.gguf` | `…Q4_K_M.gguf` (~6.9 GB) for 8 GB cards |
| `model.kv_cache_type` | `q4_0` | `q8_0` / `f16` for more fidelity (more VRAM) |
| `model.system_prompt_mode` | `fable` | `fable-full` (whole prompt) · `lite` (no persona) |
| `model.temperature` | `0.3` | low = better for code |
| `model.min_vram_mb` | (auto) | override the VRAM floor if you change models |

---

## Gemma specifics

The harness is adapted for Gemma, not just re-pointed:

- **No `system` role** → the system prompt is folded into the first user turn (`merge_system_into_user`). Required, or inference errors.
- **Reasons in the open** (no `<think>` tags) → tokens stream live.
- **`gemma4_unified` arch** → needs `llama-cpp-python ≥ 0.3.10`.

## System prompt

`fable` (default) = the [Claude Fable 5 system prompt](https://github.com/elder-plinius/CL4R1T4S/blob/main/ANTHROPIC/CLAUDE-FABLE-5.md) (identity/behavior) **+** a local-CLI operating layer (tools, JSON protocol, project index). The Fable 5 prompt files ship in [`harness/prompts/`](harness/prompts/). `lite` drops the persona for a focused coder.

---

## References

- Model — [yuxinlu1/gemma-4-12B-coder-fable5-composer2.5](https://huggingface.co/yuxinlu1/gemma-4-12B-coder-fable5-composer2.5-v1-GGUF) (fine-tune of [google/gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it), Apache-2.0)
- System prompt — [CL4R1T4S / CLAUDE-FABLE-5](https://github.com/elder-plinius/CL4R1T4S/blob/main/ANTHROPIC/CLAUDE-FABLE-5.md)
- Inference — [llama.cpp](https://github.com/ggml-org/llama.cpp) · [llama-cpp-python](https://github.com/abetlen/llama-cpp-python)
- Refs — [Claude Code](https://docs.anthropic.com/en/docs/claude-code) · [Claw Code](https://github.com/instructkr/claw-code)

## Disclaimer

Personal project, unaffiliated with Anthropic or Google. The model is **not** Claude;
the Fable 5 prompt is used from the public CL4R1T4S repo as a behavioral prompt for an
open model. Always verify model output. MIT — [LICENSE](LICENSE).
