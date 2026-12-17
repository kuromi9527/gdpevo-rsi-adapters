#!/usr/bin/env python3
"""In-container local HTTP bridge translating Anthropic Messages (/v1/messages)
and OpenAI Responses (/responses, /v1/responses) to Google Gemini v1beta
generateContent / streamGenerateContent (specifically for gemini-4-hydrogen on
Penguin Go, which only exposes Google native REST and MMSP).

Key guarantees:
- Preserves Gemini `thoughtSignature` across multi-turn tool calls (stored by
  tool call id in memory + optional JSON file so every echoed functionCall carries
  its exact signature).
- Passes `thinkingConfig: {thinkingLevel: <XHIGH>, includeThoughts: true}`.
- Maps exact token usage:
    input_tokens (uncached) = promptTokenCount - cachedContentTokenCount
    cache_read_input_tokens / cached_tokens = cachedContentTokenCount
    output_tokens = candidatesTokenCount + thoughtsTokenCount
- Emits spec-compliant SSE streams for both Claude Code (Anthropic Messages)
  and Codex (OpenAI Responses) with keepalive events during long thinking.
- Never logs API keys; reads key directly from /opt/rsi-harness/secret.env.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


def _load_key(secret_path: Path) -> str:
    env: dict[str, str] = {}
    for raw in secret_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip().removeprefix("export ").strip()
        if "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip("'").strip('"')
    key = env.get("GEMINI_API_KEY") or env.get("API_KEY") or env.get("DEEPSEEK_API_KEY") or ""
    if not key:
        raise RuntimeError(f"No API key found in {secret_path}")
    return key


def _clean_json_schema(schema: Any) -> Any:
    """Clean JSON Schema for Gemini parametersJsonSchema (mostly pass-through, strip $schema)."""
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for k, v in schema.items():
        if k in ("$schema", "$id", "examples", "title"):
            continue
        if k == "properties" and isinstance(v, dict):
            out[k] = {pk: _clean_json_schema(pv) for pk, pv in v.items()}
        elif k in ("items", "additionalProperties") and isinstance(v, dict):
            out[k] = _clean_json_schema(v)
        elif k in ("anyOf", "oneOf", "allOf") and isinstance(v, list):
            out[k] = [_clean_json_schema(x) for x in v]
        elif k in ("$defs", "definitions") and isinstance(v, dict):
            out[k] = {dk: _clean_json_schema(dv) for dk, dv in v.items()}
        else:
            out[k] = v
    if out.get("type") == "object" and "properties" not in out:
        out["properties"] = {}
    return out


def _thinking_level_str(level: str) -> str:
    lv = (level or "xhigh").strip().upper()
    if lv in ("MAX", "XHIGH", "EXTRA_HIGH"):
        return "XHIGH"
    if lv in ("HIGH", "MEDIUM", "LOW", "MINIMAL"):
        return lv
    return "XHIGH"


class SignatureStore:
    """Thread-safe store mapping tool call ids and turn keys to Gemini thoughtSignature."""

    def __init__(self, cache_path: Path | None = None) -> None:
        self._lock = threading.Lock()
        self._path = cache_path
        self._data: dict[str, str] = {}
        self._call_names: dict[str, str] = {}
        if cache_path and cache_path.is_file():
            try:
                loaded = json.loads(cache_path.read_text(encoding="utf-8"))
                self._data = dict(loaded.get("sigs") or {})
                self._call_names = dict(loaded.get("names") or {})
            except Exception:
                pass

    def put_sig(self, key: str, sig: str) -> None:
        if not key or not sig:
            return
        with self._lock:
            self._data[key] = sig
            self._flush()

    def get_sig(self, key: str) -> str | None:
        with self._lock:
            return self._data.get(key)

    def put_name(self, call_id: str, name: str) -> None:
        if not call_id or not name:
            return
        with self._lock:
            self._call_names[call_id] = name
            self._flush()

    def get_name(self, call_id: str) -> str | None:
        with self._lock:
            return self._call_names.get(call_id)

    def _flush(self) -> None:
        if not self._path:
            return
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"sigs": self._data, "names": self._call_names}), encoding="utf-8")
            os.replace(tmp, self._path)
        except Exception:
            pass


def _call_gemini(
    *,
    base_url: str,
    model: str,
    api_key: str,
    payload: dict[str, Any],
    keepalive_cb=None,
) -> dict[str, Any]:
    """Call Gemini streamGenerateContent?alt=sse and assemble final merged parts, finishReason, usage."""
    url = f"{base_url.rstrip('/')}/models/{model}:streamGenerateContent?alt=sse"
    data = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }
    last_err: Exception | None = None
    for attempt in range(1, 6):
        stop_ka = threading.Event()
        ka_thread = None
        if keepalive_cb is not None:
            def _ka() -> None:
                while not stop_ka.wait(15.0):
                    try:
                        keepalive_cb()
                    except Exception:
                        break
            ka_thread = threading.Thread(target=_ka, daemon=True)
            ka_thread.start()
        try:
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            parts_out: list[dict[str, Any]] = []
            finish_reason: str | None = None
            usage: dict[str, Any] = {}
            response_id: str | None = None
            model_version: str | None = None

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
                    if chunk.get("responseId"):
                        response_id = chunk["responseId"]
                    if chunk.get("modelVersion"):
                        model_version = chunk["modelVersion"]
                    if isinstance(chunk.get("usageMetadata"), dict):
                        usage.update(chunk["usageMetadata"])
                    cands = chunk.get("candidates") or []
                    if not cands:
                        continue
                    cand = cands[0]
                    if cand.get("finishReason"):
                        finish_reason = cand["finishReason"]
                    c_parts = (cand.get("content") or {}).get("parts") or []
                    for p in c_parts:
                        if not isinstance(p, dict):
                            continue
                        # Merge contiguous text or thought chunks cleanly while preserving signatures & functionCalls.
                        if "functionCall" in p:
                            parts_out.append(p)
                        elif p.get("thought") is True and "text" in p:
                            if parts_out and parts_out[-1].get("thought") is True and "text" in parts_out[-1] and not parts_out[-1].get("thoughtSignature"):
                                parts_out[-1]["text"] += p.get("text") or ""
                                if p.get("thoughtSignature"):
                                    parts_out[-1]["thoughtSignature"] = p["thoughtSignature"]
                            else:
                                parts_out.append(dict(p))
                        elif "text" in p and not p.get("thought"):
                            if parts_out and "text" in parts_out[-1] and not parts_out[-1].get("thought") and "functionCall" not in parts_out[-1] and not p.get("thoughtSignature") and not parts_out[-1].get("thoughtSignature"):
                                parts_out[-1]["text"] += p.get("text") or ""
                            else:
                                parts_out.append(dict(p))
                        elif p.get("thoughtSignature"):
                            # Signature-only part: attach to previous part if compatible, else keep.
                            if parts_out and not parts_out[-1].get("thoughtSignature"):
                                parts_out[-1]["thoughtSignature"] = p["thoughtSignature"]
                            else:
                                parts_out.append(dict(p))
            return {
                "parts": parts_out,
                "finish_reason": finish_reason or "STOP",
                "usage": usage,
                "response_id": response_id or f"resp_{uuid.uuid4().hex[:20]}",
                "model_version": model_version or model,
            }
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            last_err = RuntimeError(f"Gemini HTTP {exc.code}: {err_body[:1000]}")
            if exc.code in (429, 500, 502, 503, 504) and attempt < 5:
                time.sleep(min(2 ** attempt, 20))
                continue
            raise last_err from None
        except Exception as exc:
            last_err = exc
            if attempt < 5:
                time.sleep(min(2 ** attempt, 20))
                continue
            raise
        finally:
            stop_ka.set()
            if ka_thread is not None:
                ka_thread.join(timeout=1.0)
    raise RuntimeError(f"Gemini request failed: {last_err}")


def _extract_usage(usage: dict[str, Any]) -> tuple[int, int, int, int, int]:
    """Return (prompt_total, cached, uncached_input, candidates, thoughts)."""
    prompt = int(usage.get("promptTokenCount") or 0)
    cached = int(usage.get("cachedContentTokenCount") or 0)
    uncached = max(0, prompt - cached)
    candidates = int(usage.get("candidatesTokenCount") or 0)
    thoughts = int(usage.get("thoughtsTokenCount") or 0)
    return prompt, cached, uncached, candidates, thoughts


# ============================================================================================
# Anthropic Messages (/v1/messages) <-> Gemini
# ============================================================================================


def _sanitize_gemini_contents(contents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Enforce Gemini v1beta turn invariants on `contents`:
    1. Non-empty and starts with a `user` turn.
    2. Never ends with a `model` turn (fold assistant prefill or append Continue).
    3. A `user` turn containing `functionResponse` parts MUST NOT also contain bare `text`
       parts — Gemini rejects `[functionResponse, ..., text]` with a misleading HTTP 400
       ("Requests ending with a model turn are not supported"). Fold any extra `text`
       (e.g. Claude Code Skill injection or Codex developer reminders) into a
       `functionResponse.response["additional_context"]` field instead.
    """
    if not contents:
        contents = [{"role": "user", "parts": [{"text": "Continue."}]}]
    if contents[0]["role"] != "user":
        contents.insert(0, {"role": "user", "parts": [{"text": "Continue."}]})
    if contents[-1]["role"] == "model":
        last_parts = contents[-1].get("parts") or []
        has_fc = any("functionCall" in p for p in last_parts)
        if not has_fc:
            prefill = "".join(str(p.get("text") or "") for p in last_parts if not p.get("thought")).strip()
            contents.pop()
            if prefill:
                contents.append({"role": "user", "parts": [{"text": f"Continue and begin your response with:\n{prefill}"}]})
            else:
                contents.append({"role": "user", "parts": [{"text": "Continue."}]})
        else:
            contents.append({"role": "user", "parts": [{"text": "Continue."}]})

    # Re-merge any adjacent same-role turns that could appear after popping a model prefill.
    merged: list[dict[str, Any]] = []
    for turn in contents:
        if merged and merged[-1]["role"] == turn["role"]:
            merged[-1]["parts"].extend(turn["parts"])
        else:
            merged.append({"role": turn["role"], "parts": list(turn["parts"])})

    # Enforce rule 3: never mix `functionResponse` and bare `text` in the same `user` turn.
    for turn in merged:
        if turn["role"] != "user":
            continue
        parts = turn["parts"]
        fr_parts = [p for p in parts if "functionResponse" in p]
        if not fr_parts:
            continue
        extra_texts = [str(p.get("text") or "") for p in parts if "text" in p and "functionResponse" not in p and str(p.get("text") or "").strip()]
        other_parts = [p for p in parts if "functionResponse" not in p and "text" not in p]
        if extra_texts:
            # Prefer attaching Skill-body text to the `Skill` functionResponse if present, else last functionResponse.
            target_fr = next(
                (p for p in fr_parts if str((p.get("functionResponse") or {}).get("name") or "").lower() == "skill"),
                fr_parts[-1],
            )
            resp_dict = target_fr["functionResponse"].setdefault("response", {})
            if not isinstance(resp_dict, dict):
                resp_dict = {"result": resp_dict}
                target_fr["functionResponse"]["response"] = resp_dict
            joined_extra = "\n\n".join(extra_texts)
            if "additional_context" in resp_dict:
                resp_dict["additional_context"] = f"{resp_dict['additional_context']}\n\n{joined_extra}"
            else:
                resp_dict["additional_context"] = joined_extra
        turn["parts"] = fr_parts + other_parts
    return merged


def _anthropic_to_gemini(body: dict[str, Any], default_thinking: str, sigs: SignatureStore) -> dict[str, Any]:
    sys_parts: list[dict[str, Any]] = []
    sys_val = body.get("system")
    if isinstance(sys_val, str) and sys_val:
        sys_parts.append({"text": sys_val})
    elif isinstance(sys_val, list):
        for blk in sys_val:
            if isinstance(blk, dict) and blk.get("type") == "text" and blk.get("text"):
                sys_parts.append({"text": blk["text"]})
            elif isinstance(blk, str) and blk:
                sys_parts.append({"text": blk})

    # First pass: collect tool_use id -> name mapping from messages
    id_to_name: dict[str, str] = {}
    for msg in body.get("messages") or []:
        content = msg.get("content")
        if isinstance(content, list):
            for blk in content:
                if isinstance(blk, dict) and blk.get("type") == "tool_use":
                    tid = str(blk.get("id") or "")
                    tname = str(blk.get("name") or "")
                    if tid and tname:
                        id_to_name[tid] = tname

    contents: list[dict[str, Any]] = []
    for msg in body.get("messages") or []:
        role = "model" if msg.get("role") == "assistant" else "user"
        raw_content = msg.get("content")
        parts: list[dict[str, Any]] = []
        if isinstance(raw_content, str):
            if raw_content:
                parts.append({"text": raw_content})
        elif isinstance(raw_content, list):
            pending_sig: str | None = None
            for blk in raw_content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "thinking":
                    txt = blk.get("thinking") or ""
                    sig = blk.get("signature") or ""
                    p: dict[str, Any] = {"text": txt, "thought": True}
                    if sig:
                        p["thoughtSignature"] = sig
                        pending_sig = sig
                    if txt or sig:
                        parts.append(p)
                elif btype == "text":
                    txt = blk.get("text") or ""
                    if txt:
                        parts.append({"text": txt})
                elif btype == "image":
                    src = blk.get("source") or {}
                    if src.get("type") == "base64" and src.get("data"):
                        parts.append({
                            "inlineData": {
                                "mimeType": src.get("media_type") or "image/png",
                                "data": src["data"],
                            }
                        })
                elif btype == "tool_use":
                    tid = str(blk.get("id") or "")
                    tname = str(blk.get("name") or "tool")
                    tinput = blk.get("input")
                    if not isinstance(tinput, dict):
                        tinput = {"value": tinput}
                    p = {"functionCall": {"name": tname, "args": tinput}}
                    sig = sigs.get_sig(tid) or pending_sig
                    if sig:
                        p["thoughtSignature"] = sig
                        pending_sig = None
                    parts.append(p)
                elif btype == "tool_result":
                    tid = str(blk.get("tool_use_id") or "")
                    tname = id_to_name.get(tid) or sigs.get_name(tid) or "tool"
                    rc = blk.get("content")
                    is_err = bool(blk.get("is_error"))
                    if isinstance(rc, str):
                        res_text = rc
                    elif isinstance(rc, list):
                        chunks = []
                        for item in rc:
                            if isinstance(item, dict) and item.get("type") == "text":
                                chunks.append(str(item.get("text") or ""))
                            else:
                                chunks.append(json.dumps(item, ensure_ascii=False))
                        res_text = "\n".join(chunks)
                    else:
                        res_text = json.dumps(rc, ensure_ascii=False) if rc is not None else ""
                    resp_obj: dict[str, Any] = {"error": res_text} if is_err else {"result": res_text}
                    parts.append({"functionResponse": {"name": tname, "response": resp_obj}})
        if not parts:
            parts.append({"text": " "})
        # Merge adjacent turns with the same role (Gemini prefers alternating user/model)
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"].extend(parts)
        else:
            contents.append({"role": role, "parts": parts})

    contents = _sanitize_gemini_contents(contents)

    payload: dict[str, Any] = {"contents": contents}
    if sys_parts:
        payload["systemInstruction"] = {"parts": sys_parts}

    # Tools
    tools_in = body.get("tools") or []
    f_decls: list[dict[str, Any]] = []
    for t in tools_in:
        if not isinstance(t, dict) or not t.get("name"):
            continue
        decl: dict[str, Any] = {
            "name": t["name"],
            "description": t.get("description") or "",
        }
        schema = t.get("input_schema")
        if isinstance(schema, dict):
            decl["parametersJsonSchema"] = _clean_json_schema(schema)
        f_decls.append(decl)
    if f_decls:
        payload["tools"] = [{"functionDeclarations": f_decls}]
        tc = body.get("tool_choice")
        if isinstance(tc, dict):
            tt = tc.get("type")
            if tt == "any":
                payload["toolConfig"] = {"functionCallingConfig": {"mode": "ANY"}}
            elif tt == "tool" and tc.get("name"):
                payload["toolConfig"] = {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": [tc["name"]]}}
            elif tt == "none":
                payload["toolConfig"] = {"functionCallingConfig": {"mode": "NONE"}}

    max_tokens = int(body.get("max_tokens") or 65536)
    max_tokens = max(1024, min(max_tokens, 65536))
    gen_cfg: dict[str, Any] = {
        "maxOutputTokens": max_tokens,
        "thinkingConfig": {
            "thinkingLevel": _thinking_level_str(default_thinking),
            "includeThoughts": True,
        },
    }
    if body.get("temperature") is not None:
        gen_cfg["temperature"] = float(body["temperature"])
    if body.get("stop_sequences"):
        gen_cfg["stopSequences"] = list(body["stop_sequences"])
    payload["generationConfig"] = gen_cfg
    return payload


def _gemini_to_anthropic_blocks(result: dict[str, Any], sigs: SignatureStore) -> tuple[list[dict[str, Any]], str]:
    blocks: list[dict[str, Any]] = []
    has_tool_use = False
    for p in result["parts"]:
        if p.get("thought") is True:
            txt = p.get("text") or ""
            sig = p.get("thoughtSignature") or ""
            if txt or sig:
                blk: dict[str, Any] = {"type": "thinking", "thinking": txt}
                if sig:
                    blk["signature"] = sig
                blocks.append(blk)
        elif "functionCall" in p:
            fc = p["functionCall"] or {}
            tname = str(fc.get("name") or "tool")
            targs = fc.get("args")
            if not isinstance(targs, dict):
                targs = {}
            tid = f"toolu_{uuid.uuid4().hex[:24]}"
            sigs.put_name(tid, tname)
            if p.get("thoughtSignature"):
                sigs.put_sig(tid, p["thoughtSignature"])
            blocks.append({"type": "tool_use", "id": tid, "name": tname, "input": targs})
            has_tool_use = True
        elif "text" in p:
            txt = p.get("text") or ""
            if txt:
                blocks.append({"type": "text", "text": txt})
    if not blocks:
        blocks.append({"type": "text", "text": ""})
    if has_tool_use:
        stop_reason = "tool_use"
    elif result.get("finish_reason") == "MAX_TOKENS":
        stop_reason = "max_tokens"
    else:
        stop_reason = "end_turn"
    return blocks, stop_reason


# ============================================================================================
# OpenAI Responses (/responses, /v1/responses) <-> Gemini
# ============================================================================================


def _responses_to_gemini(body: dict[str, Any], default_thinking: str, sigs: SignatureStore) -> dict[str, Any]:
    sys_parts: list[dict[str, Any]] = []
    instructions = body.get("instructions")
    if isinstance(instructions, str) and instructions:
        sys_parts.append({"text": instructions})

    inp = body.get("input")
    items: list[Any]
    if isinstance(inp, str):
        items = [{"type": "message", "role": "user", "content": inp}]
    elif isinstance(inp, list):
        items = inp
    else:
        items = []

    # Collect call_id -> function name
    call_names: dict[str, str] = {}
    for it in items:
        if isinstance(it, dict) and it.get("type") == "function_call":
            cid = str(it.get("call_id") or it.get("id") or "")
            cname = str(it.get("name") or "")
            if cid and cname:
                call_names[cid] = cname

    contents: list[dict[str, Any]] = []

    def append_part(role: str, part: dict[str, Any]) -> None:
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"].append(part)
        else:
            contents.append({"role": role, "parts": [part]})

    for it in items:
        if not isinstance(it, dict):
            continue
        itype = it.get("type")
        role = it.get("role")
        if itype == "message" or (itype is None and role):
            if role in ("system", "developer"):
                rc = it.get("content")
                chunks: list[str] = []
                if isinstance(rc, str) and rc:
                    chunks.append(rc)
                elif isinstance(rc, list):
                    for c in rc:
                        if isinstance(c, dict) and c.get("text"):
                            chunks.append(str(c["text"]))
                if chunks:
                    joined = "\n".join(chunks)
                    if not contents:
                        sys_parts.append({"text": joined})
                    else:
                        # Mid-conversation or trailing developer/system message (e.g. Codex reminders)
                        # MUST stay in chronological order as a user turn so contents never ends on a model turn.
                        append_part("user", {"text": joined})
                continue
            g_role = "model" if role == "assistant" else "user"
            rc = it.get("content")
            if isinstance(rc, str):
                if rc:
                    append_part(g_role, {"text": rc})
            elif isinstance(rc, list):
                for c in rc:
                    if not isinstance(c, dict):
                        continue
                    ct = c.get("type")
                    if ct in ("input_text", "output_text", "text") and c.get("text"):
                        append_part(g_role, {"text": str(c["text"])})
                    elif ct == "input_image" and c.get("image_url"):
                        iu = str(c["image_url"])
                        m = re.match(r"^data:([^;]+);base64,(.+)$", iu, re.S)
                        if m:
                            append_part(g_role, {"inlineData": {"mimeType": m.group(1), "data": m.group(2)}})
        elif itype == "reasoning":
            enc = it.get("encrypted_content")
            summaries = it.get("summary") or []
            stext = "\n".join(s.get("text", "") for s in summaries if isinstance(s, dict) and s.get("text"))
            if stext or enc:
                p: dict[str, Any] = {"text": stext, "thought": True}
                if isinstance(enc, str) and enc:
                    p["thoughtSignature"] = enc
                append_part("model", p)
        elif itype == "function_call":
            cid = str(it.get("call_id") or it.get("id") or "")
            cname = str(it.get("name") or "tool")
            raw_args = it.get("arguments")
            if isinstance(raw_args, str):
                try:
                    parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                except ValueError:
                    parsed_args = {"raw": raw_args}
            elif isinstance(raw_args, dict):
                parsed_args = raw_args
            else:
                parsed_args = {}
            if not isinstance(parsed_args, dict):
                parsed_args = {"value": parsed_args}
            p = {"functionCall": {"name": cname, "args": parsed_args}}
            sig = sigs.get_sig(cid)
            if sig:
                p["thoughtSignature"] = sig
            append_part("model", p)
        elif itype == "function_call_output":
            cid = str(it.get("call_id") or "")
            cname = call_names.get(cid) or sigs.get_name(cid) or "tool"
            out_val = it.get("output")
            if isinstance(out_val, str):
                out_str = out_val
            elif isinstance(out_val, list):
                out_str = "\n".join(
                    str(x.get("text") or x) if isinstance(x, dict) else str(x)
                    for x in out_val
                )
            else:
                out_str = json.dumps(out_val, ensure_ascii=False) if out_val is not None else ""
            append_part("user", {"functionResponse": {"name": cname, "response": {"output": out_str}}})
        elif itype == "custom_tool_call":
            cid = str(it.get("call_id") or it.get("id") or "")
            cname = str(it.get("name") or "custom_tool")
            raw_inp = it.get("input") or ""
            p = {"functionCall": {"name": cname, "args": {"input": raw_inp}}}
            sig = sigs.get_sig(cid)
            if sig:
                p["thoughtSignature"] = sig
            append_part("model", p)
        elif itype == "custom_tool_call_output":
            cid = str(it.get("call_id") or "")
            cname = call_names.get(cid) or sigs.get_name(cid) or "custom_tool"
            out_str = str(it.get("output") or "")
            append_part("user", {"functionResponse": {"name": cname, "response": {"output": out_str}}})

    contents = _sanitize_gemini_contents(contents)

    payload: dict[str, Any] = {"contents": contents}
    if sys_parts:
        payload["systemInstruction"] = {"parts": sys_parts}

    # Tools (Codex sends function tools and sometimes custom tools like apply_patch!)
    f_decls: list[dict[str, Any]] = []
    custom_tool_names: set[str] = set()
    for t in body.get("tools") or []:
        if not isinstance(t, dict):
            continue
        tt = t.get("type")
        if tt == "function" and t.get("name"):
            decl: dict[str, Any] = {
                "name": t["name"],
                "description": t.get("description") or "",
            }
            params = t.get("parameters")
            if isinstance(params, dict):
                decl["parametersJsonSchema"] = _clean_json_schema(params)
            f_decls.append(decl)
        elif tt == "custom" and t.get("name"):
            # Represent Codex freeform custom tool (e.g., apply_patch) as a single-string function.
            custom_tool_names.add(t["name"])
            f_decls.append({
                "name": t["name"],
                "description": (t.get("description") or "") + "\nPass the raw tool payload in the `input` string parameter.",
                "parametersJsonSchema": {
                    "type": "object",
                    "properties": {"input": {"type": "string", "description": "Raw input text for this tool."}},
                    "required": ["input"],
                },
            })
    if f_decls:
        payload["tools"] = [{"functionDeclarations": f_decls}]
    payload["_custom_tool_names"] = list(custom_tool_names)

    max_out = int(body.get("max_output_tokens") or 65536)
    max_out = max(1024, min(max_out, 65536))
    payload["generationConfig"] = {
        "maxOutputTokens": max_out,
        "thinkingConfig": {
            "thinkingLevel": _thinking_level_str(default_thinking),
            "includeThoughts": True,
        },
    }
    return payload


def _gemini_to_responses_items(
    result: dict[str, Any],
    sigs: SignatureStore,
    custom_tool_names: set[str],
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for p in result["parts"]:
        if p.get("thought") is True:
            txt = p.get("text") or ""
            sig = p.get("thoughtSignature") or ""
            if txt or sig:
                item: dict[str, Any] = {
                    "id": f"rs_{uuid.uuid4().hex[:24]}",
                    "type": "reasoning",
                    "status": "completed",
                    "summary": [{"type": "summary_text", "text": txt}] if txt else [],
                }
                if sig:
                    item["encrypted_content"] = sig
                items.append(item)
        elif "functionCall" in p:
            fc = p["functionCall"] or {}
            tname = str(fc.get("name") or "tool")
            targs = fc.get("args")
            if not isinstance(targs, dict):
                targs = {}
            cid = f"call_{uuid.uuid4().hex[:24]}"
            sigs.put_name(cid, tname)
            if p.get("thoughtSignature"):
                sigs.put_sig(cid, p["thoughtSignature"])
            if tname in custom_tool_names:
                raw_inp = targs.get("input") if isinstance(targs.get("input"), str) else json.dumps(targs, ensure_ascii=False)
                items.append({
                    "id": f"ctc_{uuid.uuid4().hex[:24]}",
                    "type": "custom_tool_call",
                    "status": "completed",
                    "call_id": cid,
                    "name": tname,
                    "input": raw_inp,
                })
            else:
                items.append({
                    "id": f"fc_{uuid.uuid4().hex[:24]}",
                    "type": "function_call",
                    "status": "completed",
                    "call_id": cid,
                    "name": tname,
                    "arguments": json.dumps(targs, ensure_ascii=False),
                })
        elif "text" in p:
            txt = p.get("text") or ""
            if txt:
                items.append({
                    "id": f"msg_{uuid.uuid4().hex[:24]}",
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": txt, "annotations": []}],
                })
    if not items:
        items.append({
            "id": f"msg_{uuid.uuid4().hex[:24]}",
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "", "annotations": []}],
        })
    return items


# ============================================================================================
# HTTP Server
# ============================================================================================


def make_handler(
    *,
    base_url: str,
    model: str,
    thinking: str,
    api_key: str,
    sigs: SignatureStore,
    usage_log: Path | None,
):
    log_lock = threading.Lock()

    def record_usage(endpoint: str, prompt: int, cached: int, candidates: int, thoughts: int, dur_ms: int) -> None:
        if not usage_log:
            return
        rec = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "endpoint": endpoint,
            "model": model,
            "thinking": thinking,
            "n_input_tokens": prompt,
            "n_cache_tokens": cached,
            "n_output_tokens": candidates + thoughts,
            "candidates_tokens": candidates,
            "thoughts_tokens": thoughts,
            "duration_ms": dur_ms,
        }
        with log_lock:
            usage_log.parent.mkdir(parents=True, exist_ok=True)
            with usage_log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

    class BridgeHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return  # quiet by default

        def _send_json(self, status: int, obj: Any) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _start_sse(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

        def _sse_event(self, event: str, data: dict[str, Any]) -> None:
            chunk = f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")
            self.wfile.write(chunk)
            self.wfile.flush()

        def _sse_comment(self, text: str = "keepalive") -> None:
            self.wfile.write(f": {text}\n\n".encode("utf-8"))
            self.wfile.flush()

        def do_GET(self) -> None:
            if self.path in ("/health", "/healthz"):
                self._send_json(200, {"ok": True, "model": model, "thinking": thinking})
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": {"type": "invalid_request_error", "message": str(exc)}})
                return

            path = self.path.split("?", 1)[0]
            if path.endswith("/messages"):
                self._handle_anthropic(body)
            elif path.endswith("/messages/count_tokens"):
                self._send_json(200, {"input_tokens": max(1, len(raw_body) // 4)})
            elif path.endswith("/responses"):
                self._handle_responses(body)
            else:
                self._send_json(404, {"error": {"type": "not_found", "message": f"Unknown path {path}"}})

        def _handle_anthropic(self, body: dict[str, Any]) -> None:
            t0 = int(time.time() * 1000)
            stream = bool(body.get("stream"))
            req_model = str(body.get("model") or model)
            g_payload = _anthropic_to_gemini(body, thinking, sigs)
            if stream:
                self._start_sse()
                try:
                    result = _call_gemini(
                        base_url=base_url,
                        model=model,
                        api_key=api_key,
                        payload=g_payload,
                        keepalive_cb=lambda: self._sse_comment("ping"),
                    )
                except Exception as exc:
                    self._sse_event("error", {"type": "error", "error": {"type": "api_error", "message": str(exc)}})
                    return
                prompt, cached, uncached, cands, thoughts = _extract_usage(result["usage"])
                out_toks = cands + thoughts
                record_usage("anthropic", prompt, cached, cands, thoughts, int(time.time() * 1000) - t0)
                blocks, stop_reason = _gemini_to_anthropic_blocks(result, sigs)
                msg_id = f"msg_{uuid.uuid4().hex[:24]}"
                self._sse_event("message_start", {
                    "type": "message_start",
                    "message": {
                        "id": msg_id,
                        "type": "message",
                        "role": "assistant",
                        "model": req_model,
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {
                            "input_tokens": uncached,
                            "cache_creation_input_tokens": 0,
                            "cache_read_input_tokens": cached,
                            "output_tokens": 0,
                        },
                    },
                })
                for idx, blk in enumerate(blocks):
                    bt = blk["type"]
                    if bt == "thinking":
                        self._sse_event("content_block_start", {
                            "type": "content_block_start",
                            "index": idx,
                            "content_block": {"type": "thinking", "thinking": ""},
                        })
                        if blk.get("thinking"):
                            self._sse_event("content_block_delta", {
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": {"type": "thinking_delta", "thinking": blk["thinking"]},
                            })
                        if blk.get("signature"):
                            self._sse_event("content_block_delta", {
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": {"type": "signature_delta", "signature": blk["signature"]},
                            })
                        self._sse_event("content_block_stop", {"type": "content_block_stop", "index": idx})
                    elif bt == "text":
                        self._sse_event("content_block_start", {
                            "type": "content_block_start",
                            "index": idx,
                            "content_block": {"type": "text", "text": ""},
                        })
                        if blk.get("text"):
                            self._sse_event("content_block_delta", {
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": {"type": "text_delta", "text": blk["text"]},
                            })
                        self._sse_event("content_block_stop", {"type": "content_block_stop", "index": idx})
                    elif bt == "tool_use":
                        self._sse_event("content_block_start", {
                            "type": "content_block_start",
                            "index": idx,
                            "content_block": {"type": "tool_use", "id": blk["id"], "name": blk["name"], "input": {}},
                        })
                        self._sse_event("content_block_delta", {
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {"type": "input_json_delta", "partial_json": json.dumps(blk["input"], ensure_ascii=False)},
                        })
                        self._sse_event("content_block_stop", {"type": "content_block_stop", "index": idx})
                self._sse_event("message_delta", {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                    "usage": {
                        "input_tokens": uncached,
                        "cache_creation_input_tokens": 0,
                        "cache_read_input_tokens": cached,
                        "output_tokens": out_toks,
                    },
                })
                self._sse_event("message_stop", {"type": "message_stop"})
                return

            # Non-streaming Anthropic response
            try:
                result = _call_gemini(base_url=base_url, model=model, api_key=api_key, payload=g_payload)
            except Exception as exc:
                self._send_json(502, {"type": "error", "error": {"type": "api_error", "message": str(exc)}})
                return
            prompt, cached, uncached, cands, thoughts = _extract_usage(result["usage"])
            out_toks = cands + thoughts
            record_usage("anthropic", prompt, cached, cands, thoughts, int(time.time() * 1000) - t0)
            blocks, stop_reason = _gemini_to_anthropic_blocks(result, sigs)
            self._send_json(200, {
                "id": f"msg_{uuid.uuid4().hex[:24]}",
                "type": "message",
                "role": "assistant",
                "model": req_model,
                "content": blocks,
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "usage": {
                    "input_tokens": uncached,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": cached,
                    "output_tokens": out_toks,
                },
            })

        def _handle_responses(self, body: dict[str, Any]) -> None:
            t0 = int(time.time() * 1000)
            stream = bool(body.get("stream"))
            req_model = str(body.get("model") or model)
            g_payload = _responses_to_gemini(body, thinking, sigs)
            custom_tool_names = set(g_payload.pop("_custom_tool_names", []))
            resp_id = f"resp_{uuid.uuid4().hex[:24]}"
            created_at = int(time.time())

            def base_response(status: str, output: list[dict[str, Any]], usage_obj: dict[str, Any] | None = None) -> dict[str, Any]:
                r: dict[str, Any] = {
                    "id": resp_id,
                    "object": "response",
                    "created_at": created_at,
                    "status": status,
                    "model": req_model,
                    "output": output,
                }
                if usage_obj is not None:
                    r["usage"] = usage_obj
                return r

            if stream:
                self._start_sse()
                seq = 0

                def emit(ev_type: str, obj: dict[str, Any]) -> None:
                    nonlocal seq
                    obj = {"type": ev_type, "sequence_number": seq, **obj}
                    seq += 1
                    self._sse_event(ev_type, obj)

                emit("response.created", {"response": base_response("in_progress", [])})
                emit("response.in_progress", {"response": base_response("in_progress", [])})
                try:
                    result = _call_gemini(
                        base_url=base_url,
                        model=model,
                        api_key=api_key,
                        payload=g_payload,
                        keepalive_cb=lambda: self._sse_comment("ping"),
                    )
                except Exception as exc:
                    emit("response.failed", {
                        "response": {
                            **base_response("failed", []),
                            "error": {"code": "server_error", "message": str(exc)},
                        }
                    })
                    return

                prompt, cached, _uncached, cands, thoughts = _extract_usage(result["usage"])
                out_toks = cands + thoughts
                record_usage("responses", prompt, cached, cands, thoughts, int(time.time() * 1000) - t0)
                items = _gemini_to_responses_items(result, sigs, custom_tool_names)
                for idx, item in enumerate(items):
                    it_type = item["type"]
                    if it_type == "message":
                        txt = item["content"][0]["text"]
                        added = {**item, "status": "in_progress", "content": []}
                        emit("response.output_item.added", {"output_index": idx, "item": added})
                        emit("response.content_part.added", {
                            "item_id": item["id"], "output_index": idx, "content_index": 0,
                            "part": {"type": "output_text", "text": "", "annotations": []},
                        })
                        if txt:
                            emit("response.output_text.delta", {
                                "item_id": item["id"], "output_index": idx, "content_index": 0, "delta": txt,
                            })
                        emit("response.output_text.done", {
                            "item_id": item["id"], "output_index": idx, "content_index": 0, "text": txt,
                        })
                        emit("response.content_part.done", {
                            "item_id": item["id"], "output_index": idx, "content_index": 0,
                            "part": {"type": "output_text", "text": txt, "annotations": []},
                        })
                        emit("response.output_item.done", {"output_index": idx, "item": item})
                    elif it_type == "function_call":
                        added = {**item, "status": "in_progress", "arguments": ""}
                        emit("response.output_item.added", {"output_index": idx, "item": added})
                        if item["arguments"]:
                            emit("response.function_call_arguments.delta", {
                                "item_id": item["id"], "output_index": idx, "delta": item["arguments"],
                            })
                        emit("response.function_call_arguments.done", {
                            "item_id": item["id"], "output_index": idx, "arguments": item["arguments"],
                        })
                        emit("response.output_item.done", {"output_index": idx, "item": item})
                    elif it_type == "custom_tool_call":
                        added = {**item, "status": "in_progress", "input": ""}
                        emit("response.output_item.added", {"output_index": idx, "item": added})
                        if item["input"]:
                            emit("response.custom_tool_call_input.delta", {
                                "item_id": item["id"], "output_index": idx, "delta": item["input"],
                            })
                        emit("response.custom_tool_call_input.done", {
                            "item_id": item["id"], "output_index": idx, "input": item["input"],
                        })
                        emit("response.output_item.done", {"output_index": idx, "item": item})
                    elif it_type == "reasoning":
                        emit("response.output_item.added", {"output_index": idx, "item": {**item, "status": "in_progress"}})
                        emit("response.output_item.done", {"output_index": idx, "item": item})

                usage_obj = {
                    "input_tokens": prompt,
                    "input_tokens_details": {"cached_tokens": cached},
                    "output_tokens": out_toks,
                    "output_tokens_details": {"reasoning_tokens": thoughts},
                    "total_tokens": prompt + out_toks,
                }
                emit("response.completed", {"response": base_response("completed", items, usage_obj)})
                return

            # Non-streaming Responses API
            try:
                result = _call_gemini(base_url=base_url, model=model, api_key=api_key, payload=g_payload)
            except Exception as exc:
                self._send_json(502, {"error": {"code": "server_error", "message": str(exc)}})
                return
            prompt, cached, _uncached, cands, thoughts = _extract_usage(result["usage"])
            out_toks = cands + thoughts
            record_usage("responses", prompt, cached, cands, thoughts, int(time.time() * 1000) - t0)
            items = _gemini_to_responses_items(result, sigs, custom_tool_names)
            usage_obj = {
                "input_tokens": prompt,
                "input_tokens_details": {"cached_tokens": cached},
                "output_tokens": out_toks,
                "output_tokens_details": {"reasoning_tokens": thoughts},
                "total_tokens": prompt + out_toks,
            }
            self._send_json(200, base_response("completed", items, usage_obj))

    return BridgeHandler


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--port-file", type=Path, required=True)
    p.add_argument("--base-url", default="https://go.penguin.ooo/api/google/v1beta")
    p.add_argument("--model", default="gemini-4-hydrogen")
    p.add_argument("--thinking", default="xhigh")
    p.add_argument("--secret-env", type=Path, default=Path("/opt/rsi-harness/secret.env"))
    p.add_argument("--sig-cache", type=Path, default=None)
    p.add_argument("--usage-log", type=Path, default=None)
    args = p.parse_args()

    api_key = _load_key(args.secret_env)
    sigs = SignatureStore(args.sig_cache)
    handler = make_handler(
        base_url=args.base_url,
        model=args.model,
        thinking=args.thinking,
        api_key=api_key,
        sigs=sigs,
        usage_log=args.usage_log,
    )
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    actual_port = server.server_address[1]
    args.port_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.port_file.with_suffix(".tmp")
    tmp.write_text(str(actual_port), encoding="utf-8")
    os.replace(tmp, args.port_file)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
