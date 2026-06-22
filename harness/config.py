"""Settings management — loads ~/.gemmable/settings.json with defaults."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

CONFIG_DIR = Path.home() / ".gemmable"
SETTINGS_PATH = CONFIG_DIR / "settings.json"

# Default settings
DEFAULTS: dict[str, Any] = {
    # Model settings
    "model": {
        # gemma-4-12B-coder-fable5-composer2.5 v1 (Gemma 4 12B coder distilled on
        # verified Python CoT + Fable 5 second-attempt traces). Q6_K ≈ 9.11 GB.
        "repo": "yuxinlu1/gemma-4-12B-coder-fable5-composer2.5-v1-GGUF",
        "file": "gemma4-coding-Q6_K.gguf",
        "temperature": 0.3,
        "max_tokens": 4096,
        # System prompt identity layer (the project's premise — distill + Fable 5 prompt):
        #   "fable"      Fable 5 behavioral core + operating layer (default)
        #   "fable-full" entire verbatim Fable 5 prompt + operating layer (large)
        #   "lite"       operating layer only (clean coding instructions, no persona)
        "system_prompt_mode": "fable",
        # Gemma's chat template has no `system` role — fold the system prompt into
        # the first user turn before inference. Keep True for any Gemma model.
        "merge_system_into_user": True,
        # KV cache dtype. Gemma's interleaved-SWA KV cache is heavy in f16, so the
        # default n_ctx nearly fills a 16GB card (and f16 @ high n_ctx OOMs on a
        # 2-GPU split). q4_0 is ~4x lighter and near-lossless — measured 16384 ctx:
        # 15.4GB (f16) -> 11.5GB (q4_0) on one GPU. Use "f16" for max fidelity, or
        # "q8_0" for a middle ground. Quantized KV requires flash attention (on).
        "kv_cache_type": "q4_0",
        # After a final answer, run one extra pass that flags claims not backed by a
        # tool result this turn (catches confident-but-unverified statements). Costs
        # one short LLM call per substantive turn; set False for max speed.
        "self_check": True,
    },
    # Tool settings
    "tools": {
        "max_tool_rounds": 8,
        # Per-tool-result char budget fed back to the model. 1500 was too small —
        # it cut Grep/Glob/FileRead to ~25 lines, so the model saw a partial listing
        # and wrongly concluded "not found". 4000 keeps results usable in context.
        "tool_output_limit": 4000,
        "bash_timeout": 120,
    },
    # Session settings
    "session": {
        "auto_save_interval": 10,
        "max_history_messages": 60,
    },
    # Permission settings
    "permissions": {
        "auto_allow": [],          # Tools auto-allowed without confirmation (e.g. ["Glob", "Grep"])
        "deny": [],                # Tools to block
        "confirm_dangerous": True,  # Whether to confirm dangerous commands
    },
    # Hook settings
    "hooks": {
        "pre_tool": [],   # Shell commands run before a tool (e.g. ["echo 'running {tool}'"])
        "post_tool": [],  # Shell commands run after a tool
        "pre_turn": [],   # Before a turn starts
        "post_turn": [],  # After a turn finishes
    },
    # UI settings
    "ui": {
        "show_thinking": True,
        "show_token_usage": True,
        "streaming": True,
        # Gemma reasons "in the open" (no <think>...</think> tags), so stream every
        # token live. Set True only for models that wrap reasoning in <think> tags.
        "buffer_thinking": False,
    },
}


@dataclass
class Settings:
    """Manages user settings."""
    data: dict[str, Any] = field(default_factory=dict)

    def get(self, dotpath: str, default=None):
        """Get a setting using a dot-delimited path, e.g. 'model.temperature'."""
        keys = dotpath.split(".")
        obj = self.data
        for key in keys:
            if isinstance(obj, dict) and key in obj:
                obj = obj[key]
            else:
                return default
        return obj

    def set(self, dotpath: str, value):
        """Set a setting using a dot-delimited path."""
        keys = dotpath.split(".")
        obj = self.data
        for key in keys[:-1]:
            if key not in obj or not isinstance(obj[key], dict):
                obj[key] = {}
            obj = obj[key]
        obj[keys[-1]] = value

    def save(self):
        """Save settings to file."""
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        SETTINGS_PATH.write_text(json.dumps(self.data, ensure_ascii=False, indent=2))

    @classmethod
    def load(cls) -> Settings:
        """Load the settings file. Creates defaults if none exists."""
        data = _deep_copy(DEFAULTS)

        if SETTINGS_PATH.exists():
            try:
                user_data = json.loads(SETTINGS_PATH.read_text())
                _deep_merge(data, user_data)
            except (json.JSONDecodeError, OSError) as e:
                logger.warning("Failed to load settings file: %s — using defaults", e)
        else:
            # Create default settings file
            CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            SETTINGS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2))

        return cls(data=data)


def _deep_merge(base: dict, override: dict):
    """Deep-merge the values of override into base."""
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value


def _deep_copy(d: dict) -> dict:
    return json.loads(json.dumps(d))
