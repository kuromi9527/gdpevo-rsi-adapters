"""DSH (`@deepseek-ai/dsh@0.2.2-rc.5`) headless configuration and launch helper for driver.py.

Supports:
- DeepSeek (`deepseek-official` via `llm-deepseek` Anthropic endpoint, `reasoningEffort: max`)
- Google Gemini (`google` via built-in `@deepseek-ai/dsh-llm-pi-ai`, `reasoning: xhigh`)
- OpenAI (`openai` via built-in `@deepseek-ai/dsh-llm-pi-ai`)
"""

from __future__ import annotations

from pathlib import Path

COMMON_PATCH = """\
- id: sandbox-policy
  config:
    mode: danger-full-access
    workspaceRoot: !!js process.cwd()
    additionalWritableRoots: !!js ctx.headlessStartup.additionalWritableRoots

- id: approval
  config:
    policy: never

- id: session-persistence-jsonl
  config:
    root: !!js dshHomePath('sessions')
    compression: none

# Network hygiene: disable telemetry, session upload, plugin inventory, title LLM, web tools, plugin manager.
- id: session-telemetry-otel
  disabled: true
- id: session-log-deepseek
  config:
    enabled: false
- id: plugin-package-inventory-deepseek
  config:
    enabled: false
- id: session-title-llm
  disabled: true
- id: tool-web
  disabled: true
- id: web
  disabled: true
- id: web-search-deepseek
  disabled: true
- id: web-deepseek-api
  disabled: true
- id: web-fetch-http
  disabled: true
- id: plugin-manager
  disabled: true
"""

DEEPSEEK_HEADER = """\
# Home-level patch for GDPEVO/Harbor headless DSH runs ($DSH_HOME/cordis.patch.yml).

- id: agent-default-model
  config:
    provider: deepseek-official
    model: {model_id}
    reasoningEffort: {thinking}

- id: llm-deepseek
  config:
    apiKeyEnv: DEEPSEEK_API_KEY
    baseURL: {base_url}
    reasoningEffort: {thinking}
    thinking: enabled

"""

GOOGLE_HEADER = """\
# Home-level patch for GDPEVO/Harbor headless DSH runs ($DSH_HOME/cordis.patch.yml) — Google via llm-pi-ai.

- id: agent-default-model
  config:
    provider: google
    model: {model_id}
    reasoningEffort: {thinking}

- id: llm-pi-ai
  config:
    providers:
      google:
        apiKeyEnv: GEMINI_API_KEY
        baseURL: {base_url}
        reasoning: {thinking}

"""

OPENAI_HEADER = """\
# Home-level patch for GDPEVO/Harbor headless DSH runs ($DSH_HOME/cordis.patch.yml) — OpenAI via llm-pi-ai.

- id: agent-default-model
  config:
    provider: openai
    model: {model_id}
    reasoningEffort: {thinking}

- id: llm-pi-ai
  config:
    providers:
      openai:
        apiKeyEnv: OPENAI_API_KEY
        baseURL: {base_url}
        reasoning: {thinking}

"""


def prepare_config(cfg: Path, agents_md: str | None, skills_src: Path | None, copy_skills, config: dict) -> dict:
    """Populate a fresh DSH_HOME with cordis.patch.yml, AGENTS.md and skills/."""
    skills = copy_skills(skills_src, cfg / "skills")
    if agents_md:
        (cfg / "AGENTS.md").write_text(agents_md, encoding="utf-8")
    proto = config.get("protocol", "deepseek")
    if proto == "google":
        header = GOOGLE_HEADER.format(
            model_id=config["model_id"],
            thinking=config["thinking"],
            base_url=config.get("google_base_url", "https://go.penguin.ooo/api/google/v1beta"),
        )
    elif proto == "openai":
        header = OPENAI_HEADER.format(
            model_id=config["model_id"],
            thinking=config["thinking"],
            base_url=config.get("openai_base_url", "https://api.openai.com/v1"),
        )
    else:
        header = DEEPSEEK_HEADER.format(
            model_id=config["model_id"],
            thinking=config["thinking"],
            base_url=config.get("deepseek_base_url", "https://go.penguin.ooo/api/anthropic"),
        )
    (cfg / "cordis.patch.yml").write_text(header + COMMON_PATCH, encoding="utf-8")
    return {"skills": skills}


def command_for(cfg: Path, prompt_file: Path, out_dir: Path, env: dict[str, str], secret: dict[str, str], config: dict, bin_path: str):
    proto = config.get("protocol", "deepseek")
    key = secret.get("API_KEY") or secret.get("DEEPSEEK_API_KEY") or secret.get("GEMINI_API_KEY") or secret.get("OPENAI_API_KEY") or ""
    env.update({
        "DSH_HOME": str(cfg),
        "DSH_PERMISSION_MODE": "danger-full-access",
    })
    if proto == "google":
        env["GEMINI_API_KEY"] = secret.get("GEMINI_API_KEY") or key
    elif proto == "openai":
        env["OPENAI_API_KEY"] = secret.get("OPENAI_API_KEY") or key
    else:
        env["DEEPSEEK_API_KEY"] = secret.get("DEEPSEEK_API_KEY") or key
        env["DEEPSEEK_BASE_URL"] = config.get("deepseek_base_url", "https://go.penguin.ooo/api/anthropic")
    env.update(config.get("extra_env", {}))
    argv = [
        bin_path, "--profile", "headless",
        "--permission-mode", "danger-full-access",
        "--approval-policy", "never",
        "--json", "-",
    ]
    return argv, env, prompt_file


def final_text_from_event(ev: dict) -> str:
    if ev.get("type") == "final" and isinstance(ev.get("text"), str):
        return ev["text"]
    return ""
