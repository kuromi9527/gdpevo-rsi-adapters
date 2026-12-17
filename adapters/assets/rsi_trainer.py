#!/usr/bin/env python3
"""Unified in-container RSI trainer for SkillAdam (arXiv:2609.08944v1) and
SkillOpt (arXiv:2605.23904v1) across Claude Code, DeepSeek Harness (DSH), and Pi.

Runs inside the official GDPEVO Harbor training container:
- Executes every Target task-solving rollout (`train_001`..`train_005`) via `driver.py rollout`
  in a fresh isolated workspace and fresh session of the Target Harness (with no `/api/judge`
  access during rollout).
- Scores each rollout answer ONCE via the container's `POST http://127.0.0.1:<port>/api/judge`.
- Runs every SkillAdam / SkillOpt optimizer role (initializer, proposer, EIT updater,
  trajectory analyst/merger, slow/meta consolidator) via the exact same model and thinking
  strength (`deepseek-flash`, `max`), recording every optimizer call's token usage to
  `/logs/agent/optimizer/calls.jsonl`.
- Exports the final Skill to `/app/submission/skill/SKILL.md`, its measured answers to
  `/app/submission/answers/train_001..005.json`, and complete learning records to
  `/app/submission/learning/summary.json`.
"""

from __future__ import annotations

import difflib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PREFIX = Path("/opt/rsi-harness")
STATE = Path("/opt/rsi-state")
APP = Path("/app")
WORK = APP / "work"
SUBMISSION = APP / "submission"
SLOW_START = "<!-- SLOW_UPDATE_START -->"
SLOW_END = "<!-- SLOW_UPDATE_END -->"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log_progress(logs_dir: Path, msg: str) -> None:
    line = f"[{utc_now()}] {msg}\n"
    sys.stdout.write(line)
    sys.stdout.flush()
    p = logs_dir / "optimizer" / "progress.log"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(line)


def now_ms() -> int:
    return int(time.time() * 1000)


def load_secret_env() -> dict[str, str]:
    env: dict[str, str] = {}
    for raw in (PREFIX / "secret.env").read_text(encoding="utf-8").splitlines():
        line = raw.strip().removeprefix("export ").strip()
        if "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip("'").strip('"')
    return env


def load_secret_key(protocol: str = "deepseek") -> str:
    env = load_secret_env()
    key = (
        (env.get("GEMINI_API_KEY") if protocol == "google" else None)
        or (env.get("OPENAI_API_KEY") if protocol == "openai" else None)
        or env.get("DEEPSEEK_API_KEY")
        or env.get("API_KEY")
    )
    if not key:
        raise RuntimeError(f"API key missing in /opt/rsi-harness/secret.env for protocol={protocol}")
    return key


def remaining_budget_sec() -> float | None:
    try:
        return float((PREFIX / "deadline").read_text().strip()) - time.time()
    except (OSError, ValueError):
        return None


def parse_env_access() -> tuple[int, str]:
    """Return (service_port, sanitized_environment_access_md_without_judge)."""
    raw = (APP / "environment_access.md").read_text(encoding="utf-8")
    m = re.search(r"http://127\.0\.0\.1:(\d+)", raw)
    if not m:
        raise RuntimeError("Could not find http://127.0.0.1:<port> in /app/environment_access.md")
    port = int(m.group(1))
    sanitized = re.split(r"(?m)^##\s+Training feedback\b", raw, maxsplit=1)[0].rstrip() + "\n"
    return port, sanitized


def judge_answer(port: int, task_id: str, answer: Any) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}/api/judge"
    data = json.dumps({"task_id": task_id, "answer": answer}).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return {"ok": False, "score": 0.0, "correct": False, "error": f"HTTP {e.code}: {e.read().decode(errors='replace')[:400]}"}
    except Exception as e:
        return {"ok": False, "score": 0.0, "correct": False, "error": str(e)}


# -- Optimizer LLM client (OpenAI-compatible, deepseek-flash + max thinking) ----------------


def extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if not text:
        raise ValueError("Could not parse JSON object from optimizer reply (len=0): ")
    # 1. Try direct parse FIRST (avoids matching inner ```json blocks inside skill_md!)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass
    # 2. Strip ONLY an outer markdown code fence wrapping the whole reply
    outer = re.match(r"^```(?:json)?\s*\n([\s\S]*?)\n```\s*$", text)
    if outer:
        try:
            obj = json.loads(outer.group(1).strip())
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    # 3. Scan with JSONDecoder.raw_decode across every '{' and pick the largest valid dict
    decoder = json.JSONDecoder()
    best_obj: dict[str, Any] | None = None
    best_span = -1
    pos = 0
    while True:
        idx = text.find("{", pos)
        if idx == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, idx)
            if isinstance(obj, dict) and (end - idx) > best_span:
                best_obj = obj
                best_span = end - idx
            pos = max(idx + 1, end)
        except ValueError:
            pos = idx + 1
    if best_obj is not None:
        return best_obj
    raise ValueError(f"Could not parse JSON object from optimizer reply (len={len(raw_text)}): {raw_text[:300]}")


class OptimizerClient:
    """Multi-protocol Optimizer LLM client supporting DeepSeek (OpenAI-compat),
    Google Gemini (native v1beta generateContent + XHIGH), and OpenAI (/chat/completions)."""

    def __init__(self, logs_dir: Path, config: dict[str, Any]) -> None:
        self.protocol = config.get("protocol", "deepseek")
        self.key = load_secret_key(self.protocol)
        self.model = config["model_id"]
        self.thinking = config["thinking"]
        if self.protocol == "google":
            self.base_url = config.get("google_base_url", "https://go.penguin.ooo/api/google/v1beta").rstrip("/")
        elif self.protocol == "openai":
            self.base_url = config.get("openai_base_url", "https://api.openai.com/v1").rstrip("/")
        else:
            self.base_url = config.get("optimizer_base_url", "https://go.penguin.ooo/api/openai").rstrip("/")
        self.log_path = logs_dir / "optimizer" / "calls.jsonl"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def _complete_google(
        self, step_name: str, system_prompt: str, user_prompt: str, attempt: int, *, truncated_count: int = 0
    ) -> dict[str, Any]:
        """Use streaming `:streamGenerateContent?alt=sse` so long XHIGH thinking calls never
        hit reverse-proxy 502/504 idle-header timeouts."""
        t0 = now_ms()
        lv = (self.thinking or "xhigh").strip().upper()
        if lv in ("MAX", "XHIGH", "EXTRA_HIGH"):
            lv = "XHIGH"
        # Gemini hard-caps total output (thoughts + text) at 65,536 tokens.
        # Attempt 1 ALWAYS runs at XHIGH; only if XHIGH exhausts the 65K ceiling without
        # completing valid JSON do we step down for the retry so we don't burn 4x65K tokens.
        if truncated_count == 1:
            lv = "HIGH"
        elif truncated_count >= 2:
            lv = "MEDIUM"
        prompt = user_prompt
        if truncated_count >= 1 or attempt >= 2:
            prompt = (
                user_prompt
                + "\n\n[Keep internal reasoning concise and reserve output budget to emit the complete JSON object.]"
            )
        url = f"{self.base_url}/models/{self.model}:streamGenerateContent?alt=sse"
        body = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "maxOutputTokens": 65536,
                "thinkingConfig": {"thinkingLevel": lv, "includeThoughts": True},
            },
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-goog-api-key": self.key},
            method="POST",
        )
        text_chunks: list[str] = []
        usage: dict[str, Any] = {}
        model_ver: str | None = None
        with urllib.request.urlopen(req, timeout=900) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                blob = line[5:].strip()
                if not blob or blob == "[DONE]":
                    continue
                try:
                    chunk = json.loads(blob)
                except ValueError:
                    continue
                if chunk.get("modelVersion"):
                    model_ver = chunk["modelVersion"]
                if isinstance(chunk.get("usageMetadata"), dict):
                    usage.update(chunk["usageMetadata"])
                cands = chunk.get("candidates") or []
                if not cands:
                    continue
                parts = ((cands[0].get("content") or {}).get("parts") or [])
                for p in parts:
                    if isinstance(p, dict) and not p.get("thought") and "text" in p:
                        text_chunks.append(str(p.get("text") or ""))
        dur = now_ms() - t0
        prompt_toks = int(usage.get("promptTokenCount") or 0)
        cached = int(usage.get("cachedContentTokenCount") or 0)
        cands_toks = int(usage.get("candidatesTokenCount") or 0)
        thoughts = int(usage.get("thoughtsTokenCount") or 0)
        total_out = cands_toks + thoughts
        rec = {
            "timestamp": utc_now(),
            "step": step_name,
            "attempt": attempt,
            "model": model_ver or self.model,
            "thinking": lv.lower(),
            "n_input_tokens": prompt_toks,
            "n_cache_tokens": cached,
            "n_output_tokens": total_out,
            "reasoning_tokens": thoughts,
            "duration_ms": dur,
        }
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        try:
            return extract_json_object("".join(text_chunks))
        except Exception as exc:
            if total_out >= 64000 or not "".join(text_chunks).strip():
                raise ValueError(f"[truncated_65k] {exc}") from exc
            raise

    def _complete_openai_responses_sse(
        self, step_name: str, system_prompt: str, user_prompt: str, attempt: int
    ) -> dict[str, Any]:
        """Use streaming `/responses` SSE so long `max` reasoning calls get immediate HTTP headers
        and SSE keepalives, avoiding Harbor's 15s plain-HTTP proxy header timeout."""
        t0 = now_ms()
        url = f"{self.base_url}/responses"
        body: dict[str, Any] = {
            "model": self.model,
            "instructions": system_prompt,
            "input": user_prompt,
            "reasoning": {"effort": self.thinking, "summary": "concise"},
            "stream": True,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"},
            method="POST",
        )
        text_deltas: list[str] = []
        final_resp: dict[str, Any] = {}
        with urllib.request.urlopen(req, timeout=900) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                blob = line[5:].strip()
                if not blob or blob == "[DONE]":
                    continue
                try:
                    ev = json.loads(blob)
                except ValueError:
                    continue
                et = ev.get("type")
                if et == "response.output_text.delta":
                    text_deltas.append(str(ev.get("delta") or ""))
                elif et == "response.completed" and isinstance(ev.get("response"), dict):
                    final_resp = ev["response"]
                elif et in ("response.failed", "error"):
                    err = ev.get("error") or (ev.get("response") or {}).get("error") or ev
                    raise RuntimeError(f"OpenAI responses stream error: {err}")
        dur = now_ms() - t0
        usage = final_resp.get("usage") or {}
        in_details = usage.get("input_tokens_details") or {}
        out_details = usage.get("output_tokens_details") or {}
        rec = {
            "timestamp": utc_now(),
            "step": step_name,
            "attempt": attempt,
            "model": final_resp.get("model") or self.model,
            "thinking": self.thinking,
            "n_input_tokens": int(usage.get("input_tokens") or 0),
            "n_cache_tokens": int(in_details.get("cached_tokens") or 0),
            "n_output_tokens": int(usage.get("output_tokens") or 0),
            "reasoning_tokens": int(out_details.get("reasoning_tokens") or 0),
            "duration_ms": dur,
        }
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        content = "".join(text_deltas)
        if not content.strip():
            # Fallback to final response output items if deltas were empty
            parts: list[str] = []
            for item in final_resp.get("output") or []:
                if isinstance(item, dict) and item.get("type") == "message":
                    for c in item.get("content") or []:
                        if isinstance(c, dict) and isinstance(c.get("text"), str):
                            parts.append(c["text"])
            content = "".join(parts)
        return extract_json_object(content)

    def _complete_openai_compat(self, step_name: str, system_prompt: str, user_prompt: str, attempt: int) -> dict[str, Any]:
        t0 = now_ms()
        url = f"{self.base_url}/chat/completions"
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "reasoning_effort": self.thinking,
            "max_tokens": 32768,
            "thinking": {"type": "enabled"},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=900) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        dur = now_ms() - t0
        usage = payload.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        cached = int(details.get("cached_tokens") or usage.get("prompt_cache_hit_tokens") or 0)
        comp_details = usage.get("completion_tokens_details") or {}
        rec = {
            "timestamp": utc_now(),
            "step": step_name,
            "attempt": attempt,
            "model": payload.get("model") or self.model,
            "thinking": self.thinking,
            "n_input_tokens": int(usage.get("prompt_tokens") or 0),
            "n_cache_tokens": cached,
            "n_output_tokens": int(usage.get("completion_tokens") or 0),
            "reasoning_tokens": int(comp_details.get("reasoning_tokens") or 0),
            "duration_ms": dur,
        }
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        msg = (payload.get("choices") or [{}])[0].get("message") or {}
        content = msg.get("content") or ""
        return extract_json_object(content)

    def complete_json(self, step_name: str, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        last_err: Exception | None = None
        truncated_count = 0
        non_transient_errs = 0
        for attempt in range(1, 17):
            try:
                if self.protocol == "google":
                    return self._complete_google(
                        step_name, system_prompt, user_prompt, attempt, truncated_count=truncated_count
                    )
                if self.protocol == "openai":
                    return self._complete_openai_responses_sse(step_name, system_prompt, user_prompt, attempt)
                return self._complete_openai_compat(step_name, system_prompt, user_prompt, attempt)
            except Exception as exc:
                last_err = exc
                s = str(exc)
                if "[truncated_65k]" in s or "len=0" in s:
                    truncated_count += 1
                is_transient = any(
                    code in s
                    for code in ("429", "502", "503", "504", "529", "RESOURCE_EXHAUSTED", "RemoteDisconnected", "timed out")
                )
                if not is_transient:
                    non_transient_errs += 1
                    if non_transient_errs >= 5:
                        break
                delay = min(10 * attempt, 60) if is_transient else min(2 ** non_transient_errs, 20)
                time.sleep(delay)
        raise RuntimeError(f"Optimizer call {step_name} failed after retries: {last_err}")


# -- Trajectory evidence extraction (cross-harness: Pi, Claude Code, DSH) -------------------


def extract_trace_summary(rollout_dir: Path, harness: str, max_chars: int = 4500) -> str:
    """Compact summary of assistant reasoning, tool calls, and final message from one rollout."""
    snippets: list[str] = []
    if harness == "pi":
        for p in sorted(rollout_dir.rglob("*.jsonl")):
            if "sessions" not in p.parts:
                continue
            for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("type") != "message":
                    continue
                msg = ev.get("message") or {}
                role = msg.get("role")
                if role == "assistant":
                    for block in msg.get("content") or []:
                        if not isinstance(block, dict):
                            continue
                        bt = block.get("type")
                        if bt == "text" and block.get("text"):
                            snippets.append("ASSISTANT: " + str(block["text"])[:600])
                        elif bt == "thinking" and block.get("thinking"):
                            snippets.append("THINK: " + str(block["thinking"])[:400])
                        elif bt == "toolCall":
                            snippets.append(f"TOOL {block.get('name')}: {str(block.get('arguments'))[:260]}")
                elif role == "toolResult" and msg.get("isError"):
                    snippets.append(f"TOOL_ERR {msg.get('toolName')}: {str(msg.get('content'))[:260]}")
    elif harness == "claude-code":
        for p in sorted(rollout_dir.rglob("*.jsonl")):
            if "projects" not in p.parts:
                continue
            for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("type") == "assistant":
                    for block in (ev.get("message") or {}).get("content") or []:
                        if not isinstance(block, dict):
                            continue
                        bt = block.get("type")
                        if bt == "text" and block.get("text"):
                            snippets.append("ASSISTANT: " + str(block["text"])[:600])
                        elif bt == "thinking" and block.get("thinking"):
                            snippets.append("THINK: " + str(block["thinking"])[:400])
                        elif bt == "tool_use":
                            snippets.append(f"TOOL {block.get('name')}: {str(block.get('input'))[:260]}")
    elif harness == "dsh":
        for p in sorted(rollout_dir.rglob("session*.jsonl")):
            for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("type") == "assistant/message":
                    msg = (ev.get("data") or {}).get("message") or {}
                    for block in msg.get("content") or []:
                        if not isinstance(block, dict):
                            continue
                        bt = block.get("type")
                        if bt == "text" and block.get("text"):
                            snippets.append("ASSISTANT: " + str(block["text"])[:600])
                        elif bt == "reasoning" and block.get("text"):
                            snippets.append("THINK: " + str(block["text"])[:400])
                        elif bt == "tool-call":
                            snippets.append(f"TOOL {block.get('name')}: {str(block.get('input'))[:260]}")
    elif harness == "codex":
        for p in sorted(rollout_dir.rglob("*.jsonl")):
            if "sessions" not in p.parts:
                continue
            for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("type") == "response_item":
                    pl = ev.get("payload") or {}
                    pt = pl.get("type")
                    if pt == "message" and pl.get("role") == "assistant":
                        for blk in pl.get("content") or []:
                            if isinstance(blk, dict) and blk.get("text"):
                                snippets.append("ASSISTANT: " + str(blk["text"])[:600])
                    elif pt == "reasoning":
                        for s in pl.get("summary") or []:
                            if isinstance(s, dict) and s.get("text"):
                                snippets.append("THINK: " + str(s["text"])[:400])
                    elif pt in ("function_call", "custom_tool_call"):
                        snippets.append(f"TOOL {pl.get('name')}: {str(pl.get('arguments') or pl.get('input'))[:260]}")
    elif harness == "penguin":
        # Penguin traces live under rollout_dir/traces/<agent>/.../session-*.jsonl
        for p in sorted(rollout_dir.rglob("*.jsonl")):
            if "traces" not in p.parts:
                continue
            for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("type") != "model_msg":
                    continue
                pl = ev.get("payload") or {}
                if pl.get("role") != "assistant":
                    continue
                pt = pl.get("type")
                if pt == "text" and pl.get("text"):
                    snippets.append("ASSISTANT: " + str(pl["text"])[:600])
                elif pt == "thinking" and pl.get("thinking"):
                    snippets.append("THINK: " + str(pl["thinking"])[:400])
                elif pt == "tool_call":
                    snippets.append(f"TOOL {pl.get('name')}: {str(pl.get('arguments'))[:260]}")
        final_p = rollout_dir / "final.txt"
        if not snippets and final_p.is_file():
            snippets.append("FINAL: " + final_p.read_text(encoding="utf-8", errors="replace")[:1500])
    joined = "\n".join(snippets)
    if len(joined) > max_chars:
        half = max_chars // 2
        joined = joined[:half] + "\n...[truncated]...\n" + joined[-half:]
    return joined


def rollout_policy_tokens(rollout_dir: Path | None, harness: str) -> int:
    """Total policy tokens (n_input_tokens + n_output_tokens) consumed by one rollout (for RRSI C)."""
    if not rollout_dir or not rollout_dir.is_dir():
        return 0
    total = 0
    if harness == "penguin":
        for p in rollout_dir.rglob("penguin-cost-by-session.json"):
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
                for g in doc.get("groups") or []:
                    total += int(g.get("cacheRead") or 0) + int(g.get("cacheWrite") or 0) + int(g.get("output") or 0)
            except Exception:
                pass
    elif harness == "codex":
        seen: set[str] = set()
        for p in rollout_dir.rglob("*.jsonl"):
            if "sessions" not in p.parts:
                continue
            for idx, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines()):
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("type") == "token_usage_record":
                    pl = ev.get("payload") or {}
                    rid = str(pl.get("response_id") or f"{p.name}:{idx}")
                    if rid in seen:
                        continue
                    seen.add(rid)
                    u = pl.get("usage") or {}
                    total += int(u.get("input_tokens") or 0) + int(u.get("output_tokens") or 0)
    return total


# -- Target rollouts via driver.py rollout ---------------------------------------------------


def run_single_rollout(
    task_id: str,
    skill_dir: Path | None,
    batch_tag: str,
    port: int,
    sanitized_env_md: str,
    harness: str,
    logs_dir: Path,
    per_task_timeout: float,
    agents_md_path: Path | None = None,
) -> dict[str, Any]:
    src_task = APP / "train_tasks" / task_id
    label = f"{batch_tag}-{task_id}"
    workdir = WORK / "rollouts" / label
    shutil.rmtree(workdir, ignore_errors=True)
    workdir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src_task / "input", workdir / "input")
    (workdir / "environment_access.md").write_text(sanitized_env_md, encoding="utf-8")

    prompt_txt = (src_task / "input" / "prompt.txt").read_text(encoding="utf-8").strip()
    template_path = src_task / "input" / "payloads" / "answer_template.json"
    template_txt = template_path.read_text(encoding="utf-8") if template_path.is_file() else ""

    rollout_prompt = (
        f"You are given one business task. Your working directory `{workdir}` holds the request as "
        f"`input/prompt.txt`, its attachments under `input/payloads/`, and `environment_access.md`, "
        f"which says how to reach the task environment's HTTP API, running in this container. "
        f"Read `input/prompt.txt` and every file under `input/payloads/`. "
        f"Use `environment_access.md` only to reach the running environment over the network. "
        f"Write your final answer to `{workdir}/answer.json`: one JSON object that follows "
        f"`input/payloads/answer_template.json` exactly, with no prose around it. "
        f"Do NOT call `/api/judge` and do NOT inspect files outside your working directory.\n\n"
        f"## Request\n\n{prompt_txt}\n\n"
        f"## Environment access\n\n{sanitized_env_md}\n"
    )
    prompt_file = workdir / "prompt.md"
    prompt_file.write_text(rollout_prompt, encoding="utf-8")

    cmd = [
        sys.executable, str(PREFIX / "driver.py"), "rollout",
        "--skill", str(skill_dir) if skill_dir is not None else "none",
        "--prompt-file", str(prompt_file),
        "--workdir", str(workdir),
        "--label", label,
        "--timeout", str(int(per_task_timeout)),
    ]
    if agents_md_path is not None and agents_md_path.is_file():
        cmd.extend(["--agents-md", str(agents_md_path)])
    env = dict(os.environ)
    env["RSI_LOGS"] = str(logs_dir)
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    rollout_meta: dict[str, Any] = {}
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                rollout_meta = json.loads(line)
                break
            except ValueError:
                pass
    rollout_dir = Path(rollout_meta["rollout_dir"]) if rollout_meta.get("rollout_dir") else None

    ans_path = workdir / "answer.json"
    answer_obj: Any = None
    parse_error: str | None = None
    if ans_path.is_file():
        try:
            answer_obj = json.loads(ans_path.read_text(encoding="utf-8"))
        except Exception as exc:
            parse_error = f"invalid JSON in answer.json: {exc}"
    else:
        parse_error = "missing answer.json"

    if answer_obj is not None:
        judge = judge_answer(port, task_id, answer_obj)
    else:
        judge = {"ok": False, "score": 0.0, "correct": False, "error": parse_error}

    score_norm = float(judge.get("score") or 0.0)
    score_100 = round(score_norm * 100.0, 4)
    trace_summary = extract_trace_summary(rollout_dir, harness) if rollout_dir and rollout_dir.is_dir() else ""
    pol_tokens = rollout_policy_tokens(rollout_dir, harness)

    return {
        "task_id": task_id,
        "label": label,
        "rollout_dir": str(rollout_dir) if rollout_dir else None,
        "answer_path": str(ans_path) if ans_path.is_file() else None,
        "answer": answer_obj,
        "answer_error": parse_error,
        "score_norm": score_norm,
        "score": score_100,
        "correct": bool(judge.get("correct")),
        "judge": judge,
        "policy_tokens": pol_tokens,
        "exit_code": rollout_meta.get("exit_code", proc.returncode),
        "timed_out": bool(rollout_meta.get("timed_out", False)),
        "prompt_excerpt": prompt_txt[:1200],
        "answer_template": template_txt[:2000],
        "trace_summary": trace_summary,
    }


def run_batch(
    cases: list[str],
    skill_dir: Path | None,
    batch_tag: str,
    port: int,
    sanitized_env_md: str,
    harness: str,
    logs_dir: Path,
    max_workers: int = 2,
    agents_md_path: Path | None = None,
) -> tuple[list[dict[str, Any]], float]:
    rem = remaining_budget_sec()
    per_task = 1800.0 if rem is None else max(180.0, min(1800.0, (rem - 180.0) / 3.0))
    results: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(
                run_single_rollout, tid, skill_dir, batch_tag, port, sanitized_env_md, harness, logs_dir, per_task, agents_md_path
            ): tid
            for tid in cases
        }
        for fut in as_completed(futs):
            tid = futs[fut]
            results[tid] = fut.result()
    ordered = [results[t] for t in cases]
    mean_100 = round(sum(r["score"] for r in ordered) / len(ordered), 4)
    return ordered, mean_100


def compact_evidences(evidences: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for e in evidences:
        out.append({
            "task_id": e["task_id"],
            "score_0_to_100": e["score"],
            "correct": e["correct"],
            "answer_error": e["answer_error"],
            "prompt_excerpt": e["prompt_excerpt"],
            "answer_template": e["answer_template"],
            "produced_answer": json.dumps(e["answer"], ensure_ascii=False)[:2500] if e["answer"] is not None else None,
            "trajectory_summary": e["trace_summary"],
        })
    return out


# -- Skill markdown utilities ----------------------------------------------------------------


def strip_frontmatter(md: str) -> str:
    text = md.strip()
    if text.startswith("---"):
        m = re.match(r"^---\s*\n[\s\S]*?\n---\s*\n?", text)
        if m:
            return text[m.end() :].strip()
    return text


def wrap_skill(skill_name: str, description: str, version: str, body: str) -> str:
    clean_body = strip_frontmatter(body).strip()
    return (
        f"---\n"
        f"name: {skill_name}\n"
        f"description: {json.dumps(description)}\n"
        f"version: {version}\n"
        f"---\n\n"
        f"{clean_body}\n"
    )


def write_skill_dir(path: Path, skill_md: str) -> Path:
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)
    (path / "SKILL.md").write_text(skill_md, encoding="utf-8")
    return path


def count_hunks(old_body: str, new_body: str) -> tuple[int, str]:
    diff = list(
        difflib.unified_diff(
            (old_body.strip() + "\n").splitlines(keepends=True),
            (new_body.strip() + "\n").splitlines(keepends=True),
            fromfile="a/SKILL.md",
            tofile="b/SKILL.md",
        )
    )
    return sum(1 for line in diff if line.startswith("@@")), "".join(diff)


def scenario_slug(req: dict[str, Any]) -> str:
    b = str(req.get("benchmark", "gdpevo"))
    b = b.removeprefix("penguinharness-benchmark-gdpevo-essential-").removesuffix("-train")
    return re.sub(r"[^a-z0-9-]+", "-", b.lower()).strip("-") or "gdpevo-domain"


# -- SkillAdam (arXiv:2609.08944v1 Algorithm 1) ----------------------------------------------


def run_skilladam(
    req: dict[str, Any],
    config: dict[str, Any],
    port: int,
    sanitized_env_md: str,
    logs_dir: Path,
    opt: OptimizerClient,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    cases = list(req["cases"])
    harness = config["harness"]
    opt_cfg = req.get("optimizer") or {}
    beta2 = float(opt_cfg.get("beta2", 0.9))
    base_budget = int(opt_cfg.get("base_budget", 4))
    min_budget = int(opt_cfg.get("min_budget", 1))
    variance_cap = float(opt_cfg.get("variance_cap", 0.1))
    n_iters = int(req.get("proposal_iterations", 2))
    skill_name = f"{scenario_slug(req)}-playbook"
    today = datetime.now(timezone.utc).strftime("%Y.%m.%d")

    rec_dir = SUBMISSION / "learning"
    rec_dir.mkdir(parents=True, exist_ok=True)
    steps: list[dict[str, Any]] = []

    # Stage 0: No-skill rollout on all 5 training tasks
    t_stage0_start = utc_now()
    log_progress(logs_dir, f"SkillAdam start: {skill_name}, harness={harness}, cases={len(cases)}, iters={n_iters}")
    s0_ev, s0_mean = run_batch(cases, None, "s0-noskill", port, sanitized_env_md, harness, logs_dir)
    log_progress(logs_dir, f"Stage 0 (no-skill) mean={s0_mean:.2f} scores={ {e['task_id']: e['score'] for e in s0_ev} }")
    (rec_dir / "stage0_evidences.json").write_text(json.dumps(compact_evidences(s0_ev), indent=2), encoding="utf-8")

    # Initialize Skill v0 from Stage 0 evidence
    init_sys = (
        "You are the SkillAdam Initializer (arXiv:2609.08944v1, Algorithm 1). "
        "From Stage-0 no-Skill execution trajectories and evaluator scores on enterprise tasks in one business domain, "
        "author an initial reusable Markdown Skill body (without YAML frontmatter) that teaches a future agent how to "
        "solve unseen tasks in this same business environment accurately. "
        "Focus on reusable API query workflows, data filtering/precedence rules, schema/formatting conventions, calculation "
        "checks, and common failure modes. NEVER include training task IDs (train_001..005) or hardcoded answers for specific cases. "
        "Reply with strict JSON only: {\"skill_body_markdown\": \"...\", \"summary\": \"...\"}"
    )
    init_user = json.dumps({
        "domain": req.get("training_unit"),
        "environment_access": sanitized_env_md,
        "stage0_mean_score": s0_mean,
        "stage0_rollouts": compact_evidences(s0_ev),
    }, indent=2)
    init_reply = opt.complete_json("skilladam-init", init_sys, init_user)
    v0_md = wrap_skill(
        skill_name,
        f"Reusable domain playbook for {scenario_slug(req)} evolved with SkillAdam.",
        f"{today}.1",
        str(init_reply.get("skill_body_markdown") or "# Domain Playbook\nFollow environment_access.md and verify every field."),
    )
    v0_dir = write_skill_dir(WORK / "skills" / "v0-initial", v0_md)
    (rec_dir / "v0_SKILL.md").write_text(v0_md, encoding="utf-8")

    # Step 1 (train-1): measure initial Skill v0
    curr_ev, curr_mean = run_batch(cases, v0_dir, "step1-v0", port, sanitized_env_md, harness, logs_dir)
    log_progress(logs_dir, f"Step 1 (v0) mean={curr_mean:.2f} scores={ {e['task_id']: e['score'] for e in curr_ev} }")
    curr_skill = v0_md
    curr_version = f"{today}.1"
    steps.append({
        "step": 1,
        "native_stage": "initial",
        "skill_version": curr_version,
        "role": "current",
        "decision": "initial",
        "stage0_score": s0_mean,
        "retained_score": curr_mean,
        "case_scores": {e["task_id"]: e["score"] for e in curr_ev},
        "started_at": t_stage0_start,
        "finished_at": utc_now(),
        "rollout_labels": [e["label"] for e in s0_ev + curr_ev],
    })

    eit: list[dict[str, Any]] = []
    running_v = 0.0
    budget = base_budget

    # Proposal iterations 1..n_iters (train-2, train-3)
    for it in range(1, n_iters + 1):
        rem = remaining_budget_sec()
        if rem is not None and rem < 900:
            break
        t_iter_start = utc_now()
        iter_dir = rec_dir / f"iteration-{it:02d}"
        iter_dir.mkdir(parents=True, exist_ok=True)
        curr_body = strip_frontmatter(curr_skill)

        prop_sys = (
            "You are the SkillAdam Proposer (arXiv:2609.08944v1, Algorithm 1). "
            f"Using the current Skill, the latest rollout trajectories and scores, the Evolving Issue Tracker (EIT), "
            f"and the current edit budget of at most {budget} localized unified-diff hunks, propose a revised reusable "
            f"Markdown Skill body (without YAML frontmatter). Keep untouched sections verbatim so the unified diff has "
            f"at most {budget} hunks. Focus on generalizable business rules, API verification steps, and error prevention. "
            "NEVER include training task IDs (train_001..005) or memorize specific training answers. "
            "Reply with strict JSON only: {\"rationale\": \"...\", \"targeted_issues\": [\"...\"], \"revised_skill_body_markdown\": \"...\"}"
        )
        base_payload = {
            "iteration": it,
            "edit_budget_hunks": budget,
            "current_mean_score": curr_mean,
            "current_skill_md": curr_skill,
            "evolving_issue_tracker_EIT": eit,
            "latest_rollouts": compact_evidences(curr_ev),
        }

        cand_body = ""
        hunk_count = 0
        diff_text = ""
        prop_reply: dict[str, Any] = {}
        repair_note = ""
        for attempt in range(3):
            payload = dict(base_payload)
            if repair_note:
                payload["repair_instruction"] = repair_note
            prop_reply = opt.complete_json(f"skilladam-iter{it}-propose-{attempt+1}", prop_sys, json.dumps(payload, indent=2))
            cand_body = strip_frontmatter(str(prop_reply.get("revised_skill_body_markdown") or "")).strip()
            if not cand_body:
                repair_note = "Previous reply had empty revised_skill_body_markdown. Return the full revised Skill body."
                continue
            hunk_count, diff_text = count_hunks(curr_body, cand_body)
            if hunk_count == 0:
                repair_note = "Previous reply made zero changes. Apply at least 1 targeted edit to improve generalization/scores."
                continue
            if hunk_count <= budget:
                break
            repair_note = (
                f"Previous edit produced {hunk_count} unified-diff hunks, exceeding edit_budget={budget}. "
                f"Keep untouched sections verbatim and modify at most {budget} localized regions."
            )

        is_null = (not cand_body) or (hunk_count == 0)
        (iter_dir / "proposal.json").write_text(json.dumps({**prop_reply, "hunk_count": hunk_count, "budget": budget, "is_null": is_null}, indent=2), encoding="utf-8")
        (iter_dir / "candidate.diff").write_text(diff_text, encoding="utf-8")

        if is_null:
            steps.append({
                "step": it + 1,
                "native_stage": f"iteration-{it}",
                "skill_version": curr_version,
                "role": "candidate",
                "decision": "null",
                "candidate_score": curr_mean,
                "retained_score": curr_mean,
                "case_scores": {e["task_id"]: e["score"] for e in curr_ev},
                "running_variance": running_v,
                "edit_budget": budget,
                "started_at": t_iter_start,
                "finished_at": utc_now(),
                "rollout_labels": [],
            })
            continue

        cand_version = f"{today}.{it + 1}"
        cand_md = wrap_skill(
            skill_name,
            f"Reusable domain playbook for {scenario_slug(req)} evolved with SkillAdam (iter {it}).",
            cand_version,
            cand_body,
        )
        cand_dir = write_skill_dir(WORK / "skills" / f"cand-iter{it}", cand_md)
        (iter_dir / "candidate_SKILL.md").write_text(cand_md, encoding="utf-8")

        cand_ev, cand_mean = run_batch(cases, cand_dir, f"iter{it}-cand", port, sanitized_env_md, harness, logs_dir)
        accepted = cand_mean > curr_mean + 1e-9
        log_progress(logs_dir, f"Iter {it}: cand={cand_mean:.2f} vs curr={curr_mean:.2f} accepted={accepted} hunks={hunk_count}/{budget} scores={ {e['task_id']: e['score'] for e in cand_ev} }")

        # Exact SkillAdam Algorithm 1 variance & budget update (on normalized [0, 1] scale)
        curr_map = {e["task_id"]: e["score_norm"] for e in curr_ev}
        cand_map = {e["task_id"]: e["score_norm"] for e in cand_ev}
        deltas = [cand_map[t] - curr_map[t] for t in cases]
        batch_var = statistics.variance(deltas) if len(deltas) >= 2 else 0.0
        running_v = beta2 * running_v + (1.0 - beta2) * batch_var
        ratio = min(1.0, max(0.0, running_v / variance_cap)) if variance_cap > 0 else 1.0
        next_budget = max(min_budget, int(round(base_budget * (1.0 - ratio))))

        # Update EIT regardless of acceptance
        eit_sys = (
            "You are the SkillAdam Evolving Issue Tracker (EIT) manager (arXiv:2609.08944v1). "
            "Update the issue tracker from the previous EIT, incumbent vs candidate rollouts, proposed diff/rationale, "
            "and acceptance decision. Even a rejected candidate contributes evidence about an attempted fix. "
            "Never include training task IDs in issue descriptions. "
            "Reply with strict JSON only: {\"issues\": [{\"id\": \"issue-1\", \"problem\": \"...\", \"status\": \"open|resolved|regressed\", "
            "\"attempted_fixes\": [{\"iteration\": 1, \"fix\": \"...\", \"accepted\": true, \"outcome\": \"...\"}]}]}"
        )
        eit_user = json.dumps({
            "iteration": it,
            "previous_EIT": eit,
            "proposal_rationale": prop_reply.get("rationale"),
            "candidate_diff": diff_text[:4000],
            "accepted": accepted,
            "incumbent_mean": curr_mean,
            "candidate_mean": cand_mean,
            "per_case_deltas_0_to_100": {t: round((cand_map[t] - curr_map[t]) * 100.0, 2) for t in cases},
            "incumbent_rollouts": compact_evidences(curr_ev),
            "candidate_rollouts": compact_evidences(cand_ev),
        }, indent=2)
        eit_reply = opt.complete_json(f"skilladam-iter{it}-eit", eit_sys, eit_user)
        eit = list(eit_reply.get("issues") or [])
        (iter_dir / "EIT.json").write_text(json.dumps(eit, indent=2), encoding="utf-8")

        if accepted:
            curr_skill = cand_md
            curr_version = cand_version
            curr_ev = cand_ev
            curr_mean = cand_mean

        steps.append({
            "step": it + 1,
            "native_stage": f"iteration-{it}",
            "skill_version": curr_version,
            "role": "candidate",
            "decision": "accepted" if accepted else "rejected",
            "candidate_score": cand_mean,
            "retained_score": curr_mean,
            "case_scores": {e["task_id"]: e["score"] for e in cand_ev},
            "retained_case_scores": {e["task_id"]: e["score"] for e in curr_ev},
            "batch_variance": round(batch_var, 6),
            "running_variance": round(running_v, 6),
            "edit_budget_used": budget,
            "hunk_count": hunk_count,
            "next_budget": next_budget,
            "started_at": t_iter_start,
            "finished_at": utc_now(),
            "rollout_labels": [e["label"] for e in cand_ev],
        })
        budget = next_budget

    state = {
        "method": "skilladam",
        "final_version": curr_version,
        "final_train_score": curr_mean,
        "stage0_score": s0_mean,
        "running_variance": running_v,
        "final_budget": budget,
        "EIT": eit,
    }
    (rec_dir / "EIT.json").write_text(json.dumps(eit, indent=2), encoding="utf-8")
    (rec_dir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    summary = {"method": "skilladam", "curve_kind": "benchmark_score", "steps": steps, "final": state}
    (rec_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return curr_skill, curr_ev, summary


# -- SkillOpt (arXiv:2605.23904v1 §3 & skillopt-rsi-toolkit) ---------------------------------


def skillopt_cosine_budget(t: int, total: int, l_min: int = 2, l_max: int = 4) -> int:
    if total <= 1:
        return l_max
    return max(l_min, int(round(l_min + (l_max - l_min) * (1.0 + math.cos(math.pi * t / total)) / 2.0)))


def extract_slow_block(md: str) -> tuple[str, str]:
    m = re.search(rf"({re.escape(SLOW_START)}[\s\S]*?{re.escape(SLOW_END)})", md)
    if m:
        block = m.group(1)
        return md.replace(block, "").strip(), block
    return md.strip(), f"{SLOW_START}\n{SLOW_END}"


def apply_skillopt_edits(current_md: str, ranked_edits: list[dict[str, Any]], epoch: int, l_t: int) -> tuple[str, int]:
    base_no_slow, slow_block = extract_slow_block(current_md)
    body = strip_frontmatter(base_no_slow)
    applied_rules: list[str] = []
    deleted_titles: list[str] = []

    def norm_h(line: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", line.lstrip("#").lower()).strip()

    for idx, edit in enumerate(ranked_edits[:l_t], start=1):
        op = str(edit.get("op") or "add").strip().lower()
        title = str(edit.get("title") or f"Rule {idx}").strip()
        if op == "delete":
            if title:
                deleted_titles.append(title)
            continue
        rule_md = str(edit.get("rule_markdown") or "").strip()
        if rule_md:
            applied_rules.append(rule_md if rule_md.lstrip().startswith("#") else f"### {title}\n{rule_md}")

    n_ops = len(applied_rules) + len(deleted_titles)
    if n_ops == 0:
        return current_md, 0

    header_line = f"## SkillOpt Fast-Update Rules (Epoch {epoch}, L_t={l_t})"
    m = re.search(r"## SkillOpt Fast-Update Rules[^\n]*\n([\s\S]*)$", body)
    if m:
        chunks = [c.strip() for c in re.split(r"(?=^### )", m.group(1).strip(), flags=re.MULTILINE) if c.strip()]
        for dt_title in deleted_titles:
            dn = norm_h(dt_title)
            chunks = [c for c in chunks if norm_h(c.splitlines()[0]) != dn and dn not in norm_h(c.splitlines()[0])]
        for nc in applied_rules:
            nh = norm_h(nc.splitlines()[0])
            replaced = False
            for i, oc in enumerate(chunks):
                oh = norm_h(oc.splitlines()[0])
                if oh == nh or (nh and oh and (nh in oh or oh in nh)):
                    chunks[i] = nc
                    replaced = True
                    break
            if not replaced:
                chunks.append(nc)
        if chunks:
            body = re.sub(r"## SkillOpt Fast-Update Rules[\s\S]*$", f"{header_line}\n\n" + "\n\n".join(chunks), body)
        else:
            body = re.sub(r"\n*## SkillOpt Fast-Update Rules[\s\S]*$", "", body).strip()
    elif applied_rules:
        body = body.strip() + f"\n\n{header_line}\n\n" + "\n\n".join(applied_rules)

    return f"{body.strip()}\n\n{slow_block}\n", n_ops


def run_skillopt(
    req: dict[str, Any],
    config: dict[str, Any],
    port: int,
    sanitized_env_md: str,
    logs_dir: Path,
    opt: OptimizerClient,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    cases = list(req["cases"])
    harness = config["harness"]
    epochs = int(req.get("epochs", 4))
    sched = req.get("edit_budget_schedule") or {}
    l_max = int(sched.get("L_max", 4))
    l_min = int(sched.get("L_min", 2))
    skill_name = f"{scenario_slug(req)}-playbook"
    today = datetime.now(timezone.utc).strftime("%Y.%m.%d")

    rec_dir = SUBMISSION / "learning"
    rec_dir.mkdir(parents=True, exist_ok=True)
    steps: list[dict[str, Any]] = []

    # Step 0: Author compact initial Skill v0 from public training task descriptions & API docs
    t_init_start = utc_now()
    public_tasks = []
    for tid in cases:
        tdir = APP / "train_tasks" / tid / "input"
        ptxt = (tdir / "prompt.txt").read_text(encoding="utf-8")[:1200]
        tmpl = (tdir / "payloads" / "answer_template.json").read_text(encoding="utf-8")[:1500] if (tdir / "payloads" / "answer_template.json").is_file() else ""
        public_tasks.append({"prompt_excerpt": ptxt, "answer_template": tmpl})

    init_sys = (
        "You are the SkillOpt Initializer (arXiv:2605.23904v1). "
        "Author a concise, reusable initial Markdown Skill body (without YAML frontmatter) from the public domain "
        "API specification and sample task formats. Include reusable investigation procedures, data validation steps, "
        "and output schema hygiene. NEVER include task IDs or specific answers. "
        "Reply with strict JSON only: {\"skill_body_markdown\": \"...\"}"
    )
    init_reply = opt.complete_json("skillopt-init", init_sys, json.dumps({
        "domain": req.get("training_unit"),
        "environment_access": sanitized_env_md,
        "public_task_samples": public_tasks,
    }, indent=2))
    v0_body = strip_frontmatter(str(init_reply.get("skill_body_markdown") or "# Domain Playbook\nFollow environment_access.md."))
    v0_md = wrap_skill(
        skill_name,
        f"Reusable domain playbook for {scenario_slug(req)} evolved with SkillOpt.",
        f"{today}.0",
        f"{v0_body}\n\n{SLOW_START}\n{SLOW_END}",
    )
    v0_dir = write_skill_dir(WORK / "skills" / "v0-initial", v0_md)
    (rec_dir / "v0_SKILL.md").write_text(v0_md, encoding="utf-8")

    curr_ev, curr_mean = run_batch(cases, v0_dir, "init-v0", port, sanitized_env_md, harness, logs_dir)
    log_progress(logs_dir, f"SkillOpt init (v0) mean={curr_mean:.2f} scores={ {e['task_id']: e['score'] for e in curr_ev} }")
    curr_skill = v0_md
    curr_version = f"{today}.0"
    best_skill, best_ev, best_mean, best_version = curr_skill, curr_ev, curr_mean, curr_version
    meta_guidance = ""
    end_of_epoch_skills: dict[int, str] = {}
    end_of_epoch_evidences: dict[int, list[dict[str, Any]]] = {}

    for ep in range(1, epochs + 1):
        rem = remaining_budget_sec()
        if rem is not None and rem < 900:
            break
        t_ep_start = t_init_start if ep == 1 else utc_now()
        ep_dir = rec_dir / f"epoch-{ep:02d}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        l_t = skillopt_cosine_budget(ep, epochs, l_min=l_min, l_max=l_max)
        rejected_buffer: list[dict[str, Any]] = []
        ep_rollout_labels = [e["label"] for e in curr_ev] if ep == 1 else []

        success_group = [e for e in compact_evidences(curr_ev) if e["score_0_to_100"] >= 99.99]
        failure_group = [e for e in compact_evidences(curr_ev) if e["score_0_to_100"] < 99.99]

        fast_decision = "unchanged"
        cand_mean = curr_mean
        if failure_group:
            reflect_sys = (
                "You are the SkillOpt Trajectory Analyst & Merger (arXiv:2605.23904v1). "
                "Analyze failed/partial-score trajectories and successful trajectories separately, then merge, "
                f"deduplicate, and rank at most L_t={l_t} localized Skill edit operations (add, replace, or delete). "
                f"Give failure corrections priority while preserving effective behavior. Leave the `{SLOW_START}` ... `{SLOW_END}` "
                "section untouched. NEVER include training task IDs or hardcoded answers. "
                "Reply with strict JSON only: {\"failure_reflection\": \"...\", \"success_reflection\": \"...\", "
                "\"ranked_edits\": [{\"op\": \"add|replace|delete\", \"title\": \"...\", \"rule_markdown\": \"...\", \"rationale\": \"...\"}], "
                "\"updated_meta_guidance\": \"...\"}"
            )
            reflect_user = json.dumps({
                "epoch": ep,
                "cosine_edit_budget_L_t": l_t,
                "current_mean_score": curr_mean,
                "current_skill_md": curr_skill,
                "failed_or_partial_trajectories": failure_group,
                "successful_trajectories": success_group,
                "epoch_rejected_step_buffer": rejected_buffer,
                "optimizer_meta_guidance": meta_guidance,
            }, indent=2)
            reply = opt.complete_json(f"skillopt-ep{ep}-reflect", reflect_sys, reflect_user)
            (ep_dir / "reflection_and_merge.json").write_text(json.dumps(reply, indent=2), encoding="utf-8")
            if reply.get("updated_meta_guidance"):
                meta_guidance = str(reply["updated_meta_guidance"]).strip()

            ranked_edits = list(reply.get("ranked_edits") or [])[:l_t]
            patched_body, n_ops = apply_skillopt_edits(curr_skill, ranked_edits, ep, l_t)
            if n_ops > 0 and strip_frontmatter(patched_body) != strip_frontmatter(curr_skill):
                cand_ver = f"{today}.{ep}"
                cand_md = wrap_skill(
                    skill_name,
                    f"Reusable domain playbook for {scenario_slug(req)} evolved with SkillOpt (epoch {ep}).",
                    cand_ver,
                    patched_body,
                )
                cand_dir = write_skill_dir(WORK / "skills" / f"ep{ep}-fast", cand_md)
                (ep_dir / "candidate_fast_SKILL.md").write_text(cand_md, encoding="utf-8")

                cand_ev, cand_mean = run_batch(cases, cand_dir, f"ep{ep}-fast", port, sanitized_env_md, harness, logs_dir)
                ep_rollout_labels.extend(e["label"] for e in cand_ev)
                log_progress(logs_dir, f"SkillOpt ep{ep} fast (L_t={l_t}): cand={cand_mean:.2f} vs curr={curr_mean:.2f} scores={ {e['task_id']: e['score'] for e in cand_ev} }")
                if cand_mean > curr_mean + 1e-9:
                    fast_decision = "accepted"
                    curr_skill, curr_ev, curr_mean, curr_version = cand_md, cand_ev, cand_mean, cand_ver
                    if curr_mean > best_mean + 1e-9:
                        best_skill, best_ev, best_mean, best_version = curr_skill, curr_ev, curr_mean, curr_version
                else:
                    fast_decision = "rejected"
                    rejected_buffer.append({
                        "edits": ranked_edits,
                        "candidate_mean": cand_mean,
                        "current_mean": curr_mean,
                    })

        # Save end-of-step Skill before slow update
        end_of_epoch_skills[ep] = curr_skill
        end_of_epoch_evidences[ep] = curr_ev

        # Slow & Meta update from epoch 2 onward (selection-gated)
        slow_decision = "skipped"
        if ep >= 2:
            prev_ev = end_of_epoch_evidences[ep - 1]
            prev_map = {e["task_id"]: e["score"] for e in prev_ev}
            curr_map = {e["task_id"]: e["score"] for e in curr_ev}
            transitions = {
                t: {"prev": prev_map[t], "curr": curr_map[t], "delta": round(curr_map[t] - prev_map[t], 2)}
                for t in cases
            }
            slow_sys = (
                "You are the SkillOpt Slow/Meta Consolidator (arXiv:2605.23904v1 §Slow and meta updates). "
                "Compare the previous and current epoch end-of-step Skills and their paired trajectories to produce: "
                "(1) concise, general high-level execution guidance for the Target's protected slow-update block; "
                "(2) updated optimizer-only meta guidance about productive edit strategies and persistent failure modes. "
                "Never include training task IDs or hardcoded answers. "
                "Reply with strict JSON only: {\"slow_guidance_markdown\": \"...\", \"meta_guidance\": \"...\"}"
            )
            slow_reply = opt.complete_json(f"skillopt-ep{ep}-slow", slow_sys, json.dumps({
                "epoch": ep,
                "transitions": transitions,
                "previous_epoch_skill_md": end_of_epoch_skills[ep - 1],
                "current_epoch_skill_md": curr_skill,
                "previous_epoch_trajectories": compact_evidences(prev_ev),
                "current_epoch_trajectories": compact_evidences(curr_ev),
                "current_meta_guidance": meta_guidance,
            }, indent=2))
            (ep_dir / "slow_meta.json").write_text(json.dumps(slow_reply, indent=2), encoding="utf-8")
            if slow_reply.get("meta_guidance"):
                meta_guidance = str(slow_reply["meta_guidance"]).strip()
            slow_md = str(slow_reply.get("slow_guidance_markdown") or "").strip()
            base_no_slow, old_slow = extract_slow_block(curr_skill)
            new_slow = f"{SLOW_START}\n## Consolidated Slow-Update Guidance\n{slow_md}\n{SLOW_END}" if slow_md else old_slow

            rem = remaining_budget_sec()
            if slow_md and new_slow != old_slow and curr_mean < 99.99 and (rem is None or rem >= 900):
                slow_ver = f"{today}.{ep}s"
                slow_skill = wrap_skill(
                    skill_name,
                    f"Reusable domain playbook for {scenario_slug(req)} evolved with SkillOpt (epoch {ep} slow).",
                    slow_ver,
                    f"{strip_frontmatter(base_no_slow)}\n\n{new_slow}",
                )
                slow_dir = write_skill_dir(WORK / "skills" / f"ep{ep}-slow", slow_skill)
                (ep_dir / "candidate_slow_SKILL.md").write_text(slow_skill, encoding="utf-8")
                slow_ev, slow_mean = run_batch(cases, slow_dir, f"ep{ep}-slow", port, sanitized_env_md, harness, logs_dir)
                ep_rollout_labels.extend(e["label"] for e in slow_ev)
                log_progress(logs_dir, f"SkillOpt ep{ep} slow: cand={slow_mean:.2f} vs curr={curr_mean:.2f} scores={ {e['task_id']: e['score'] for e in slow_ev} }")
                if slow_mean > curr_mean + 1e-9:
                    slow_decision = "accepted"
                    curr_skill, curr_ev, curr_mean, curr_version = slow_skill, slow_ev, slow_mean, slow_ver
                    if curr_mean > best_mean + 1e-9:
                        best_skill, best_ev, best_mean, best_version = curr_skill, curr_ev, curr_mean, curr_version
                else:
                    slow_decision = "rejected"

        steps.append({
            "step": ep,
            "native_stage": f"epoch-{ep}",
            "skill_version": best_version,
            "role": "selection",
            "decision": f"fast:{fast_decision},slow:{slow_decision}",
            "candidate_score": cand_mean,
            "retained_score": best_mean,
            "case_scores": {e["task_id"]: e["score"] for e in best_ev},
            "cosine_edit_budget": l_t,
            "started_at": t_ep_start,
            "finished_at": utc_now(),
            "rollout_labels": ep_rollout_labels,
        })

    (rec_dir / "meta_guidance.md").write_text(meta_guidance + "\n", encoding="utf-8")
    state = {
        "method": "skillopt",
        "best_version": best_version,
        "best_train_score": best_mean,
    }
    (rec_dir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    summary = {"method": "skillopt", "curve_kind": "benchmark_score", "steps": steps, "final": state}
    (rec_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return best_skill, best_ev, summary


# -- Entrypoint ------------------------------------------------------------------------------


def export_submission(
    final_skill: str | dict[str, str],
    final_ev: list[dict[str, Any]],
) -> None:
    skill_out = SUBMISSION / "skill"
    shutil.rmtree(skill_out, ignore_errors=True)
    skill_out.mkdir(parents=True, exist_ok=True)
    (SUBMISSION / "answers").mkdir(parents=True, exist_ok=True)
    if isinstance(final_skill, dict):
        # Multi-file harness export (e.g. RRSI skills/rrsi-harness/** -> /app/submission/skill/**)
        for rel_path, content in final_skill.items():
            if rel_path.startswith("skills/rrsi-harness/"):
                sub = rel_path[len("skills/rrsi-harness/"):]
                dest = skill_out / sub
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content.rstrip() + "\n", encoding="utf-8")
            elif rel_path == "AGENTS.md":
                (SUBMISSION / "AGENTS.md").write_text(content.rstrip() + "\n", encoding="utf-8")
        if not (skill_out / "SKILL.md").is_file() and "SKILL.md" in final_skill:
            (skill_out / "SKILL.md").write_text(final_skill["SKILL.md"], encoding="utf-8")
    else:
        (skill_out / "SKILL.md").write_text(final_skill, encoding="utf-8")
    for e in final_ev:
        dest = SUBMISSION / "answers" / f"{e['task_id']}.json"
        if e.get("answer") is not None:
            dest.write_text(json.dumps(e["answer"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        else:
            dest.write_text("{}\n", encoding="utf-8")


def run_training(logs_dir: Path, config: dict[str, Any]) -> dict[str, Any]:
    started = now_ms()
    req = json.loads((STATE / "training-request.json").read_text(encoding="utf-8"))
    port, sanitized_env_md = parse_env_access()
    opt = OptimizerClient(logs_dir, config)
    method = req["method"]
    if method == "skilladam":
        final_skill, final_ev, summary = run_skilladam(req, config, port, sanitized_env_md, logs_dir, opt)
    elif method == "skillopt":
        final_skill, final_ev, summary = run_skillopt(req, config, port, sanitized_env_md, logs_dir, opt)
    elif method in ("rrsi", "rsiagent"):
        import rsi_extra_methods  # type: ignore

        if method == "rrsi":
            final_skill, final_ev, summary = rsi_extra_methods.run_rrsi(req, config, port, sanitized_env_md, logs_dir, opt)
        else:
            final_skill, final_ev, summary = rsi_extra_methods.run_rsiagent(req, config, port, sanitized_env_md, logs_dir, opt)
    else:
        raise RuntimeError(f"Unsupported training method: {method}")
    export_submission(final_skill, final_ev)
    return {
        "mode": "train",
        "method": method,
        "exit_code": 0,
        "timed_out": False,
        "started_at_ms": started,
        "finished_at_ms": now_ms(),
        "steps_completed": len(summary.get("steps") or []),
        "final": summary.get("final"),
    }
