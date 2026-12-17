"""Pi on GDPEVO (`pi_gdp_agent:PiGDP`): `pi -p --mode json` with the native `deepseek` provider
and `--thinking max` (Pi maps it to DeepSeek's reasoning_effort=max)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gdp_common as gc
from gdp_base import GDPHarnessAgent


class PiGDP(GDPHarnessAgent):
    HARNESS = "pi"
    BIN = "pi"

    @staticmethod
    def name() -> str:
        return "pi-gdp"

    def harness_config(self) -> dict[str, Any]:
        config = super().harness_config()
        proto = config.get("protocol", "deepseek")
        if proto == "google":
            config["pi_provider"] = "google"
            config["pi_base_url"] = self.options.api_base_url or config.get("google_base_url", "https://go.penguin.ooo/api/google/v1beta")
        elif proto == "openai":
            config["pi_provider"] = "openai"
            config["pi_base_url"] = self.options.api_base_url or config.get("openai_base_url", "https://api.openai.com/v1")
        else:
            config["pi_provider"] = "deepseek"
            config["pi_base_url"] = self.options.api_base_url or "https://go.penguin.ooo/api/openai"
        config["openai_base_url"] = config["pi_base_url"]
        return config

    def parse_usage(self, root: Path) -> tuple[gc.Usage, dict[str, Any]]:
        """Sum assistant-message, usage and compaction entries from Pi session files under ``root``."""
        usage = gc.Usage()
        seen: set[str] = set()
        models: dict[str, int] = {}
        n_files = 0

        def add(u: dict, key: str, model: str | None) -> None:
            if key in seen:
                return
            seen.add(key)
            cache_read = int(u.get("cacheRead") or 0)
            cache_write = int(u.get("cacheWrite") or 0)
            if not (int(u.get("input") or 0) or cache_read or cache_write or int(u.get("output") or 0)):
                return  # a failed request (e.g. HTTP error) that consumed nothing
            usage.n_requests += 1
            usage.n_input_tokens += int(u.get("input") or 0) + cache_read + cache_write
            usage.n_cache_tokens += cache_read
            usage.n_output_tokens += int(u.get("output") or 0)
            models[model or "?"] = models.get(model or "?", 0) + 1

        for path in sorted(root.rglob("*.jsonl")):
            if "sessions" not in path.parts:
                continue
            n_files += 1
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                kind = ev.get("type")
                key = f"{path.name}:{ev.get('id')}"
                if kind == "message":
                    msg = ev.get("message") or {}
                    if msg.get("role") == "assistant" and isinstance(msg.get("usage"), dict):
                        add(msg["usage"], key, msg.get("model"))
                elif kind in ("usage", "compaction", "branch_summary") and isinstance(ev.get("usage"), dict):
                    add(ev["usage"], key, ev.get("model"))
        meta: dict[str, Any] = {"session_files": n_files, "models_seen": models}
        if usage.n_requests == 0:
            for stream in sorted(root.rglob("stdout.jsonl")):
                for line in stream.read_text(encoding="utf-8", errors="replace").splitlines():
                    try:
                        ev = json.loads(line)
                    except ValueError:
                        continue
                    if ev.get("type") == "message_end":
                        msg = ev.get("message") or {}
                        if msg.get("role") == "assistant" and isinstance(msg.get("usage"), dict):
                            add(msg["usage"], f"{stream}:{len(seen)}", msg.get("model"))
                            meta["usage_source"] = "json stream"
        return usage, meta
