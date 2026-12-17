"""DeepSeek Harness (DSH) on GDPEVO (`dsh_agent:DSHAgent`), driven headless via
`dsh --profile headless --json -` against the Anthropic Messages endpoint with
`reasoningEffort: max` and plain-text JSONL session persistence."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import gdp_common as gc
from gdp_base import GDPHarnessAgent

GEN_RE = re.compile(r"^session(?:\.v([1-9][0-9]*))?\.jsonl$")


def _select_generation_files(root: Path) -> list[Path]:
    chosen: list[Path] = []
    if not root.exists():
        return chosen
    for dirpath, _dirnames, filenames in os.walk(root):
        best: tuple[int, Path] | None = None
        for name in filenames:
            m = GEN_RE.match(name)
            if not m:
                continue
            ver = int(m.group(1) or 0)
            p = Path(dirpath) / name
            if best is None or ver > best[0]:
                best = (ver, p)
        if best is not None:
            chosen.append(best[1])
    return sorted(chosen)


def _pos_int(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


def _usage_from_stream(stream: Any) -> dict | None:
    usage = None
    if isinstance(stream, list):
        for rec in stream:
            if isinstance(rec, dict) and rec.get("type") == "chunk":
                chunk = rec.get("chunk") or {}
                if isinstance(chunk, dict) and chunk.get("type") == "usage" and isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
    return usage


def parse_dsh_session_usage(
    root: Path,
    start_ms: int | None = None,
    end_ms: int | None = None,
) -> tuple[gc.Usage, dict[str, Any]]:
    """Sum token usage across all DSH session.vN.jsonl files under ``root`` (root + subagents).

    DSH TokenUsage counts are disjoint: inputTokens is uncached input only, so
    n_input_tokens = inputTokens + cacheReadTokens + cacheWriteTokens.
    Forked/seeded sessions skip inherited events up to the last `session/end-seed` with
    `data.inherited == true`.
    """
    usage = gc.Usage()
    files = _select_generation_files(root)
    models: dict[str, int] = {}
    failed_attempts = 0
    compactions = 0

    def add(u: dict | None, model: str | None = None) -> None:
        if not isinstance(u, dict):
            return
        inp = _pos_int(u.get("inputTokens"))
        cr = _pos_int(u.get("cacheReadTokens"))
        cw = _pos_int(u.get("cacheWriteTokens"))
        out = _pos_int(u.get("outputTokens"))
        if not (inp or cr or cw or out):
            return
        usage.n_requests += 1
        usage.n_input_tokens += inp + cr + cw
        usage.n_cache_tokens += cr
        usage.n_output_tokens += out
        if model:
            models[model] = models.get(model, 0) + 1

    for path in files:
        header: dict[str, Any] = {}
        events: list[dict[str, Any]] = []
        for idx, raw in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines()):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if idx == 0 and obj.get("type") == "session" and "seq" not in obj:
                header = obj
                continue
            events.append(obj)
        start = 0
        if header.get("isSeeded"):
            for idx, ev in enumerate(events):
                if ev.get("type") == "session/end-seed" and isinstance(ev.get("data"), dict) and ev["data"].get("inherited"):
                    start = idx + 1
        current_model: str | None = None
        for ev in events[start:]:
            typ = ev.get("type")
            data = ev.get("data") if isinstance(ev.get("data"), dict) else {}
            if typ == "request/context" and isinstance(data.get("model"), str):
                current_model = data["model"]
            elif typ == "request/header":
                cfg_model = ((data.get("header") or {}).get("config") or {}).get("model")
                if isinstance(cfg_model, str):
                    current_model = cfg_model
            ev_time = ev.get("time")
            if start_ms is not None and isinstance(ev_time, (int, float)) and ev_time < start_ms:
                continue
            if end_ms is not None and isinstance(ev_time, (int, float)) and ev_time > end_ms:
                continue
            if typ == "assistant/message":
                add(data.get("usage"), data.get("model") or current_model)
            elif typ == "assistant/attempt":
                failed_attempts += 1
                add(_usage_from_stream(data.get("stream")), data.get("model") or current_model)
            elif typ == "compaction/summary":
                if data.get("usage") is not None or data.get("llmStreamCall"):
                    compactions += 1
                    add(data.get("usage"), data.get("model") or current_model)

    meta: dict[str, Any] = {
        "session_files": len(files),
        "models_seen": models,
        "failed_attempts": failed_attempts,
        "compaction_calls": compactions,
    }
    if usage.n_requests == 0 and start_ms is None and end_ms is None:
        for stream in sorted(root.rglob("stdout.jsonl")):
            for line in stream.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("type") == "status" and ev.get("phase") == "step_end" and isinstance(ev.get("usage"), dict):
                    add(ev["usage"])
                    meta["usage_source"] = "json stream"
    return usage, meta


class DSHAgent(GDPHarnessAgent):
    HARNESS = "dsh"
    BIN = "dsh"

    @staticmethod
    def name() -> str:
        return "dsh-gdp"

    def harness_config(self) -> dict[str, Any]:
        config = super().harness_config()
        proto = config.get("protocol", "deepseek")
        if proto == "google":
            config["google_base_url"] = self.options.api_base_url or config.get("google_base_url", "https://go.penguin.ooo/api/google/v1beta")
        elif proto == "openai":
            config["openai_base_url"] = self.options.api_base_url or config.get("openai_base_url", "https://api.openai.com/v1")
        else:
            config["deepseek_base_url"] = self.options.api_base_url or "https://go.penguin.ooo/api/anthropic"
        return config

    def parse_usage(self, root: Path) -> tuple[gc.Usage, dict[str, Any]]:
        return parse_dsh_session_usage(root)
