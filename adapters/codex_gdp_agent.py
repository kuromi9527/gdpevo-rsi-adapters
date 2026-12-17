"""OpenAI Codex CLI (`@openai/codex@0.174.0`) on GDPEVO (`codex_gdp_agent:CodexGDP`).

Drives `codex exec --dangerously-bypass-approvals-and-sandbox --skip-git-repo-check --json`
headless over HTTP SSE Responses API (`wire_api = "responses"`, `supports_websockets = false`):
- `deepseek-flash`: directly against `https://go.penguin.ooo/api/openai` (`model_reasoning_effort = max`).
- `gemini-4-hydrogen`: via the in-container `gemini_bridge.py` translating OpenAI Responses API
  to Google `v1beta/models/gemini-4-hydrogen:streamGenerateContent?alt=sse` (`XHIGH` + `thoughtSignature`).
- `gpt-6.2-sol`: directly against OpenAI Responses API (`OPENAI_BASE_URL` / `https://api.openai.com/v1`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gdp_common as gc
from gdp_base import GDPHarnessAgent


class CodexGDP(GDPHarnessAgent):
    HARNESS = "codex"
    BIN = "codex"

    @staticmethod
    def name() -> str:
        return "codex-gdp"

    def parse_version(self, stdout: str) -> str:
        text = (stdout.strip().splitlines() or [""])[-1].strip()
        return text.removeprefix("codex-cli").strip()

    def harness_config(self) -> dict[str, Any]:
        config = super().harness_config()
        proto = config.get("protocol", "deepseek")
        if proto == "google":
            config["use_gemini_bridge"] = True
            config["codex_base_url"] = None  # filled dynamically by driver.py from local bridge
        elif proto == "openai":
            config["use_gemini_bridge"] = False
            config["codex_base_url"] = self.options.api_base_url or config.get("openai_base_url", "https://api.openai.com/v1")
        else:
            config["use_gemini_bridge"] = False
            config["codex_base_url"] = self.options.api_base_url or "https://go.penguin.ooo/api/openai"
        return config

    def parse_usage(self, root: Path) -> tuple[gc.Usage, dict[str, Any]]:
        """Sum per-request `token_usage_record` entries from Codex session JSONL files under `root`."""
        usage = gc.Usage()
        seen: set[str] = set()
        models: dict[str, int] = {}
        n_files = 0
        if root.exists():
            for path in sorted(root.rglob("*.jsonl")):
                if "sessions" not in path.parts:
                    continue
                n_files += 1
                for idx, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines()):
                    try:
                        ev = json.loads(line)
                    except ValueError:
                        continue
                    if ev.get("type") != "token_usage_record":
                        continue
                    payload = ev.get("payload") or {}
                    u = payload.get("usage")
                    if not isinstance(u, dict):
                        continue
                    rid = str(payload.get("response_id") or f"{path.name}:{idx}")
                    if rid in seen:
                        continue
                    seen.add(rid)
                    inp = int(u.get("input_tokens") or 0)
                    cached = int(u.get("cached_input_tokens") or 0)
                    out = int(u.get("output_tokens") or 0)
                    if not (inp or cached or out):
                        continue
                    usage.n_requests += 1
                    # Codex `input_tokens` already includes `cached_input_tokens`; `output_tokens` includes reasoning.
                    usage.n_input_tokens += max(inp, cached)
                    usage.n_cache_tokens += cached
                    usage.n_output_tokens += out
                    model = str(payload.get("model") or "?")
                    models[model] = models.get(model, 0) + 1
        meta: dict[str, Any] = {"session_files": n_files, "models_seen": models}
        if usage.n_requests == 0 and root.exists():
            # Fallback: `turn.completed` events in stdout.jsonl
            for stream in sorted(root.rglob("stdout.jsonl")):
                for line in stream.read_text(encoding="utf-8", errors="replace").splitlines():
                    try:
                        ev = json.loads(line)
                    except ValueError:
                        continue
                    if ev.get("type") == "turn.completed" and isinstance(ev.get("usage"), dict):
                        u = ev["usage"]
                        inp = int(u.get("input_tokens") or 0)
                        cached = int(u.get("cached_input_tokens") or 0)
                        out = int(u.get("output_tokens") or 0)
                        if inp or cached or out:
                            usage.n_requests += 1
                            usage.n_input_tokens += max(inp, cached)
                            usage.n_cache_tokens += cached
                            usage.n_output_tokens += out
                            meta["usage_source"] = "stdout turn.completed"
        return usage, meta
