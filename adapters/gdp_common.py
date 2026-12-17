"""Shared pieces of the GDPEVO cross-harness Harbor adapters (Claude Code, Pi, DSH).

Contract shared by every adapter in this directory
--------------------------------------------------
* ``--ak install_bundle=<host .tar.gz>`` from ``scripts/make_bundle.sh``: Node.js + the harness CLI,
  unpacked at ``/opt/rsi-harness`` (no network or package manager used in the container).
* ``--ak state_dir=<host dir>``: an *Agent State* for a non-Penguin harness::

      AGENTS.md                 global instruction file (reader instruction)
      skills/<name>/SKILL.md    native skills (+ supporting files)
      training-request.json     only for a training state

  It is copied read-only to ``/opt/rsi-state`` and then into the harness's native locations.
  ``state_dir`` omitted = stock harness with no instruction file and no skills.
* ``--ak thinking=max`` (default) and ``--ak run_timeout=task`` (default: the task's Harbor agent
  timeout minus ``RESERVE_SEC``; GDPevo gives 4 h per test question and 6 h for a training group).
* The provider key is read on the host from ``$RSI_SECRETS_DIR/<provider>.env`` (``KEY=value`` lines,
  default dir ``/data/plugin-harness/rsi-exp/secrets``). It never appears on a command line, in
  ``--ae`` or in Harbor's config: it is written to a 0600 file in the container outside ``/logs``,
  and every file under the trial directory is scrubbed of it afterwards.
* Inside the container ``/opt/rsi-harness/bin/rollout`` launches a *fresh* headless run of the same
  harness, model and thinking level with a chosen Skill (or none) and without the training State.
  All sessions (main run and rollouts) are written under ``/logs/agent`` and counted in the usage.
"""

from __future__ import annotations

import atexit
import json
import math
import os
import shlex
import tarfile
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SECRETS_DIR = Path(os.environ.get("RSI_SECRETS_DIR", "/data/plugin-harness/rsi-exp/secrets"))
PREFIX = "/opt/rsi-harness"
STATE_DIR_REMOTE = "/opt/rsi-state"
RESERVE_SEC = 210  # GDPevo reserves 210 s of the Harbor agent timeout for abort and cleanup.
KILL_GRACE_SEC = 60

# Model pricing (USD per 1M tokens) and connection specifications.
# - DeepSeek-V4.1-Flash-1017: MMSP / OpenRouter list price (matches published GDPEVO Essential).
# - Gemini-4-Hydrogen: Pi / Google native catalog price ($1.5 in, $0.075 cacheRead, $7.5 out).
# - GPT-6.2-Sol: placeholder list price; update if official pricing differs once API is connected.
PRICES_USD_PER_M = {
    "deepseek-flash": {"uncached_input": 0.15, "cached_input": 0.003, "output": 0.6},
    "gemini-4-hydrogen": {"uncached_input": 1.5, "cached_input": 0.075, "output": 7.5},
    "gpt-6.2-sol": {"uncached_input": 2.5, "cached_input": 0.25, "output": 15.0},
    "gpt6.2-sol": {"uncached_input": 2.5, "cached_input": 0.25, "output": 15.0},
}

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "deepseek-flash": {
        "display_name": "DeepSeek-V4.1-Flash-1017",
        "provider": "deepseek",
        "default_thinking": "max",
        "secrets_provider": "deepseek",
        "api_host": "go.penguin.ooo",
        "protocol": "deepseek",
        "openai_base_url": "https://go.penguin.ooo/api/openai",
        "anthropic_base_url": "https://go.penguin.ooo/api/anthropic",
        "mmsp_base_url": "https://go.penguin.ooo/api/v1",
        "cost_basis": "MMSP/OpenRouter list price for DeepSeek-V4.1-Flash-1017 (USD per 1M tokens)",
    },
    "gemini-4-hydrogen": {
        "display_name": "Gemini-4-Hydrogen",
        "provider": "google",
        "default_thinking": "xhigh",
        "secrets_provider": "google",  # falls back to deepseek.env (Penguin Go unified key)
        "api_host": "go.penguin.ooo",
        "protocol": "google",
        "google_base_url": "https://go.penguin.ooo/api/google/v1beta",
        "google_root_url": "https://go.penguin.ooo/api/google",
        "mmsp_base_url": "https://go.penguin.ooo/api/v1",
        "cost_basis": "Google/Pi list price for Gemini-4-Hydrogen (USD per 1M tokens)",
    },
    "gpt-6.2-sol": {
        "display_name": "GPT-6.2-Sol",
        "provider": "openai",
        "default_thinking": "max",
        "secrets_provider": "openai",
        "api_host": "api.openai.com",
        "protocol": "openai",
        "openai_base_url": "https://api.openai.com/v1",
        "cost_basis": "Estimated OpenAI list price for GPT-6.2-Sol (USD per 1M tokens)",
    },
}


def model_spec(model_id: str) -> dict[str, Any]:
    return MODEL_SPECS.get(model_id, MODEL_SPECS["deepseek-flash"])


@dataclass
class Usage:
    n_requests: int = 0
    n_input_tokens: int = 0  # includes cache hits
    n_cache_tokens: int = 0
    n_output_tokens: int = 0

    def add(self, other: "Usage") -> None:
        self.n_requests += other.n_requests
        self.n_input_tokens += other.n_input_tokens
        self.n_cache_tokens += other.n_cache_tokens
        self.n_output_tokens += other.n_output_tokens

    def cost_usd(self, model_id: str) -> float | None:
        price = PRICES_USD_PER_M.get(model_id)
        if price is None:
            return None
        uncached = max(0, self.n_input_tokens - self.n_cache_tokens)
        return (
            uncached * price["uncached_input"]
            + self.n_cache_tokens * price["cached_input"]
            + self.n_output_tokens * price["output"]
        ) / 1e6

    def as_dict(self) -> dict[str, int]:
        return {
            "n_requests": self.n_requests,
            "n_input_tokens": self.n_input_tokens,
            "n_cache_tokens": self.n_cache_tokens,
            "n_output_tokens": self.n_output_tokens,
        }


# -- credentials ---------------------------------------------------------------------------


def read_secret_env(provider: str) -> dict[str, str]:
    """``KEY=value`` pairs from ``$RSI_SECRETS_DIR/<provider>.env``; errors never print values.

    For ``google`` (Penguin Go unified account), falls back to ``deepseek.env`` when
    ``google.env`` does not exist, and normalizes the active key into ``API_KEY``,
    ``GEMINI_API_KEY``, ``DEEPSEEK_API_KEY``, or ``OPENAI_API_KEY`` as needed.
    """
    path = SECRETS_DIR / f"{provider}.env"
    if not path.is_file() and provider in ("google", "penguin-go", "penguin"):
        alt = SECRETS_DIR / "deepseek.env"
        if alt.is_file():
            path = alt
    if not path.is_file():
        raise ValueError(f"No credentials file {path}; create it with mode 0600 (KEY=value lines).")
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        if value:
            values[key.strip().removeprefix("export ").strip()] = value
    primary = (
        values.get("API_KEY")
        or values.get(f"{provider.upper()}_API_KEY")
        or (values.get("GEMINI_API_KEY") if provider == "google" else None)
        or values.get("OPENAI_API_KEY")
        or values.get("DEEPSEEK_API_KEY")
    )
    if primary:
        values.setdefault("API_KEY", primary)
        if provider == "google":
            values.setdefault("GEMINI_API_KEY", primary)
        elif provider == "openai":
            values.setdefault("OPENAI_API_KEY", primary)
        elif provider == "deepseek":
            values.setdefault("DEEPSEEK_API_KEY", primary)
    return values


def secret_values(env: dict[str, str]) -> tuple[str, ...]:
    return tuple(v for k, v in env.items() if ("KEY" in k or "TOKEN" in k) and len(v) >= 8)


def render_env_file(env: dict[str, str]) -> str:
    return "".join(f"export {k}={shlex.quote(v)}\n" for k, v in env.items())


def scrub_tree(root: Path, secrets: tuple[str, ...]) -> int:
    """Replace every secret value in files under ``root``; returns the number of files changed."""
    if not secrets or not root.exists():
        return 0
    changed = 0
    needles = [s.encode() for s in secrets if s]
    for path in root.rglob("*"):
        try:
            if not path.is_file() or path.is_symlink():
                continue
            data = path.read_bytes()
        except OSError:
            continue
        new = data
        for needle in needles:
            if needle in new:
                new = new.replace(needle, b"<redacted>")
        if new != data:
            try:
                path.write_bytes(new)
                changed += 1
            except OSError:
                pass
    return changed


def register_late_scrub(trial_dir: Path, secrets: tuple[str, ...]) -> None:
    if secrets:
        atexit.register(scrub_tree, trial_dir, secrets)


# -- Harbor trial configuration --------------------------------------------------------------


def trial_config(logs_dir: Path) -> dict[str, Any] | None:
    try:
        return json.loads((logs_dir.parent / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def harbor_agent_timeout_sec(logs_dir: Path) -> float | None:
    """Same rule as harbor 0.23.0 Trial._compute_agent_timeout_sec (see penguin_agent)."""
    config = trial_config(logs_dir)
    if config is None:
        return None
    agent_cfg = config.get("agent") or {}
    base = agent_cfg.get("override_timeout_sec")
    if not base:
        task_path = (config.get("task") or {}).get("path")
        try:
            task = tomllib.loads((Path(task_path) / "task.toml").read_text(encoding="utf-8"))
        except (TypeError, OSError, ValueError):
            return None
        base = (task.get("agent") or {}).get("timeout_sec")
    if not base:
        return None
    capped = min(float(base), float(agent_cfg.get("max_timeout_sec") or math.inf))
    multiplier = config.get("agent_timeout_multiplier")
    if multiplier is None:
        multiplier = config.get("timeout_multiplier", 1.0)
    return capped * float(multiplier)


def run_timeout_sec(logs_dir: Path, mode: str | None) -> int | None:
    """Soft solving budget for the CLI: ``task`` = Harbor agent timeout - reserve; ``unlimited``;
    or an explicit number of seconds / ``<n>s|m|h``."""
    if mode in (None, "", "task"):
        effective = harbor_agent_timeout_sec(logs_dir)
        if effective is None:
            return None
        return max(60, int(effective) - RESERVE_SEC)
    if mode == "unlimited":
        return None
    units = {"s": 1, "m": 60, "h": 3600}
    if mode[-1] in units:
        return int(float(mode[:-1]) * units[mode[-1]])
    return int(mode)


# -- bundle and state ------------------------------------------------------------------------


def bundle_manifest(bundle: Path) -> dict[str, Any]:
    with tarfile.open(bundle) as tar:
        member = tar.extractfile("opt/rsi-harness/bundle.json")
        return json.loads(member.read()) if member else {}


def state_manifest(state_dir: Path | None) -> dict[str, Any]:
    if state_dir is None:
        return {"state": "stock", "files": []}
    files = sorted(str(p.relative_to(state_dir)) for p in state_dir.rglob("*") if p.is_file())
    skills = sorted({f.split("/")[1] for f in files if f.startswith("skills/") and f.count("/") >= 2})
    return {
        "state": str(state_dir),
        "files": files,
        "skills": skills,
        "has_agents_md": "AGENTS.md" in files,
        "training": "training-request.json" in files,
    }


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
