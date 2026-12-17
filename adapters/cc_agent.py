"""Claude Code on GDPEVO (`cc_agent:ClaudeCodeGDP`), driven headless against DeepSeek's
Anthropic-compatible endpoint (https://api.deepseek.com/anthropic) with `--effort max`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gdp_common as gc
from gdp_base import GDPHarnessAgent


class ClaudeCodeGDP(GDPHarnessAgent):
    HARNESS = "claude-code"
    BIN = "claude"

    @staticmethod
    def name() -> str:
        return "claude-code-gdp"

    def harness_config(self) -> dict[str, Any]:
        config = super().harness_config()
        # The `[1m]` suffix makes Claude Code use the model's 1M context window (stripped on the wire),
        # and auto-compaction at 768K tokens.
        config["cc_model_alias"] = f"{config['model_id']}[1m]"
        if config.get("protocol") == "google":
            config["use_gemini_bridge"] = True
            config["anthropic_base_url"] = None  # populated dynamically by driver.py from local bridge
        else:
            config["use_gemini_bridge"] = False
            config["anthropic_base_url"] = self.options.api_base_url or "https://go.penguin.ooo/api/anthropic"
        config["extra_env"] = {"CLAUDE_CODE_AUTO_COMPACT_WINDOW": "786432"}
        return config

    def parse_usage(self, root: Path) -> tuple[gc.Usage, dict[str, Any]]:
        """Sum assistant-message usage from every Claude Code session JSONL under ``root``
        (main thread and subagent sidechains), one count per API message id."""
        usage = gc.Usage()
        seen: set[str] = set()
        models: dict[str, int] = {}
        n_files = 0
        for path in sorted(root.rglob("*.jsonl")):
            if "projects" not in path.parts:
                continue
            n_files += 1
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("type") != "assistant":
                    continue
                msg = ev.get("message") or {}
                u = msg.get("usage")
                if not isinstance(u, dict):
                    continue
                key = msg.get("id") or ev.get("requestId") or ev.get("uuid")
                if key in seen:
                    continue
                seen.add(key)
                cache_read = int(u.get("cache_read_input_tokens") or 0)
                cache_write = int(u.get("cache_creation_input_tokens") or 0)
                if not (int(u.get("input_tokens") or 0) or cache_read or cache_write or int(u.get("output_tokens") or 0)):
                    continue  # synthetic error message (e.g. an API failure), nothing consumed
                usage.n_requests += 1
                usage.n_input_tokens += int(u.get("input_tokens") or 0) + cache_read + cache_write
                usage.n_cache_tokens += cache_read
                usage.n_output_tokens += int(u.get("output_tokens") or 0)
                model = msg.get("model") or "?"
                models[model] = models.get(model, 0) + 1
        meta: dict[str, Any] = {"session_files": n_files, "models_seen": models}
        if usage.n_requests == 0:
            # Fallback: the stream-json result event of the main run.
            for stream in sorted(root.rglob("stdout.jsonl")):
                for line in stream.read_text(encoding="utf-8", errors="replace").splitlines():
                    try:
                        ev = json.loads(line)
                    except ValueError:
                        continue
                    if ev.get("type") == "result" and isinstance(ev.get("usage"), dict):
                        u = ev["usage"]
                        cache_read = int(u.get("cache_read_input_tokens") or 0)
                        cache_write = int(u.get("cache_creation_input_tokens") or 0)
                        usage.n_requests += int(ev.get("num_turns") or 0)
                        usage.n_input_tokens += int(u.get("input_tokens") or 0) + cache_read + cache_write
                        usage.n_cache_tokens += cache_read
                        usage.n_output_tokens += int(u.get("output_tokens") or 0)
                        meta["usage_source"] = "stream-json result"
        return usage, meta
