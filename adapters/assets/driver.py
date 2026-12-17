#!/usr/bin/env python3
"""In-container driver for the GDPEVO cross-harness adapters
(Claude Code, Pi, DSH, Codex, PenguinHarness) across DeepSeek, Gemini, and OpenAI models.

    driver.py main                      run the task instruction with the installed State
    driver.py rollout --skill DIR|none --prompt-file F [--workdir D] [--label L] [--timeout S]

Configuration comes from /opt/rsi-harness/harness.json (written by the Harbor adapter) and the
credential from /opt/rsi-harness/secret.env (0600, outside /logs). Every session the harness
writes lands under /logs/agent so the adapter can count usage of the main run and all rollouts.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

PREFIX = Path("/opt/rsi-harness")
STATE = Path("/opt/rsi-state")
LOGS = Path(os.environ.get("RSI_LOGS", "/logs/agent"))
CONFIG = json.loads((PREFIX / "harness.json").read_text(encoding="utf-8"))
HARNESS = CONFIG["harness"]
MODEL = CONFIG["model_id"]
THINKING = CONFIG["thinking"]
PROTOCOL = CONFIG.get("protocol", "deepseek")
BIN = str(PREFIX / "bin" / CONFIG["bin"])
DEADLINE_FILE = PREFIX / "deadline"
TEST_READER = (
    "Complete the supplied benchmark task. If a learned task-solving Skill is\n"
    "installed in your Agent State, read its SKILL.md and relevant supporting\n"
    "files before substantive task actions, and apply it to this task.\n"
)


def now_ms() -> int:
    return int(time.time() * 1000)


def load_secret_env() -> dict[str, str]:
    env: dict[str, str] = {}
    path = PREFIX / "secret.env"
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("export "):
            line = line[len("export "):]
        if "=" in line:
            key, value = line.split("=", 1)
            env[key] = value.strip().strip("'").strip('"')
    return env


def copy_skills(src: Path | None, dest: Path) -> list[str]:
    dest.mkdir(parents=True, exist_ok=True)
    names: list[str] = []
    if src is None or not src.is_dir():
        return names
    if (src / "SKILL.md").is_file():  # a single skill folder
        target = dest / src.name
        shutil.copytree(src, target, dirs_exist_ok=True)
        return [src.name]
    for child in sorted(src.iterdir()):
        if child.is_dir() and (child / "SKILL.md").is_file():
            shutil.copytree(child, dest / child.name, dirs_exist_ok=True)
            names.append(child.name)
    return names


# -- local Gemini bridge lifecycle (for Claude Code & Codex on gemini-4-hydrogen) ------------


class GeminiBridgeProcess:
    def __init__(self, cfg: Path, out_dir: Path) -> None:
        self.cfg = cfg
        self.out_dir = out_dir
        self.proc: subprocess.Popen | None = None
        self.port: int | None = None

    def start(self) -> int:
        port_file = self.cfg / "bridge.port"
        port_file.unlink(missing_ok=True)
        err_path = self.out_dir / "gemini-bridge.stderr"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, str(PREFIX / "gemini_bridge.py"),
            "--port", "0",
            "--port-file", str(port_file),
            "--base-url", CONFIG.get("google_base_url", "https://go.penguin.ooo/api/google/v1beta"),
            "--model", MODEL,
            "--thinking", THINKING,
            "--secret-env", str(PREFIX / "secret.env"),
            "--sig-cache", str(self.cfg / "bridge_sigs.json"),
            "--usage-log", str(self.out_dir / "bridge_usage.jsonl"),
        ]
        err_f = open(err_path, "wb")
        try:
            self.proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=err_f,
                start_new_session=True,
            )
        finally:
            err_f.close()
        deadline = time.time() + 15.0
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"gemini_bridge exited early ({self.proc.returncode}): {err_path.read_text(errors='replace')[:500]}")
            if port_file.is_file():
                try:
                    self.port = int(port_file.read_text().strip())
                    with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                        if r.status == 200:
                            return self.port
                except Exception:
                    pass
            time.sleep(0.1)
        raise RuntimeError("gemini_bridge did not become healthy within 15s")

    def stop(self) -> None:
        if self.proc is not None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=5)
            except Exception:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            self.proc = None


# -- harness specifics ---------------------------------------------------------------------


def _write_codex_config(cfg: Path, base_url: str) -> None:
    toml = (
        f'model = {json.dumps(MODEL)}\n'
        'model_provider = "rsi"\n'
        f'model_reasoning_effort = {json.dumps(THINKING)}\n'
        'model_context_window = 1048576\n\n'
        '[shell_environment_policy]\n'
        'exclude = ["RSI_CODEX_API_KEY", "DEEPSEEK_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "API_KEY"]\n\n'
        '[model_providers.rsi]\n'
        'name = "RSI Provider"\n'
        f'base_url = {json.dumps(base_url)}\n'
        'env_key = "RSI_CODEX_API_KEY"\n'
        'wire_api = "responses"\n'
        'supports_websockets = false\n'
    )
    (cfg / "config.toml").write_text(toml, encoding="utf-8")


def prepare_config(cfg: Path, agents_md: str | None, skills_src: Path | None) -> dict:
    """Write the harness's native config dir: global instruction file and skills."""
    cfg.mkdir(parents=True, exist_ok=True)
    info: dict = {"config_dir": str(cfg)}
    if HARNESS == "claude-code":
        info["skills"] = copy_skills(skills_src, cfg / "skills")
        if agents_md:
            (cfg / "CLAUDE.md").write_text(agents_md, encoding="utf-8")
        settings = {
            "permissions": {"defaultMode": "bypassPermissions"},
            "includeCoAuthoredBy": False,
            "cleanupPeriodDays": 3650,
        }
        (cfg / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
        (cfg / ".claude.json").write_text(
            json.dumps({"hasCompletedOnboarding": True, "bypassPermissionsModeAccepted": True}),
            encoding="utf-8",
        )
    elif HARNESS == "pi":
        info["skills"] = copy_skills(skills_src, cfg / "skills")
        if agents_md:
            (cfg / "AGENTS.md").write_text(agents_md, encoding="utf-8")
        (cfg / "settings.json").write_text(json.dumps({"enableAnalytics": False}), encoding="utf-8")
        base_url = CONFIG.get("pi_base_url") or CONFIG.get("openai_base_url")
        if base_url:
            provider = CONFIG.get("pi_provider", "deepseek")
            (cfg / "models.json").write_text(
                json.dumps({"providers": {provider: {"baseUrl": base_url}}}, indent=2),
                encoding="utf-8",
            )
    elif HARNESS == "dsh":
        import dsh_support  # type: ignore

        info.update(dsh_support.prepare_config(cfg, agents_md, skills_src, copy_skills, CONFIG))
    elif HARNESS == "codex":
        info["skills"] = copy_skills(skills_src, cfg / "skills")
        # Also mirror into isolated HOME/.agents/skills so Codex discovers skills regardless of lookup path.
        copy_skills(skills_src, cfg / "home" / ".agents" / "skills")
        if agents_md:
            (cfg / "AGENTS.md").write_text(agents_md, encoding="utf-8")
        if not CONFIG.get("use_gemini_bridge"):
            _write_codex_config(cfg, CONFIG.get("codex_base_url") or "https://go.penguin.ooo/api/openai")
    elif HARNESS == "penguin":
        # PenguinHarness prepares its isolated throw-away PENGUIN_HOME per run inside penguin_support.
        info["skills"] = []
    else:
        raise SystemExit(f"unknown harness {HARNESS}")
    return info


def command_for(cfg: Path, prompt_file: Path, out_dir: Path, secret: dict[str, str], bridge_port: int | None = None):
    """(argv, env, stdin_path) for one headless run."""
    inherited_prefixes = ("CLAUDE", "ANTHROPIC", "PI_", "DSH_", "DEEPSEEK", "OPENAI", "GEMINI", "CODEX_", "RSI_CODEX_")
    env = {k: v for k, v in os.environ.items() if not k.startswith(inherited_prefixes)}
    env.update({"HOME": os.environ.get("HOME", "/home/agent"), "NO_COLOR": "1", "TERM": "dumb"})
    env["PATH"] = f"{PREFIX}/node/bin:{PREFIX}/cli/bin:{PREFIX}/bin:" + env.get("PATH", "/usr/bin:/bin")
    primary_key = (
        (secret.get("GEMINI_API_KEY") if PROTOCOL == "google" else None)
        or (secret.get("OPENAI_API_KEY") if PROTOCOL == "openai" else None)
        or secret.get("DEEPSEEK_API_KEY")
        or secret.get("API_KEY")
        or ""
    )
    if HARNESS == "claude-code":
        alias = CONFIG.get("cc_model_alias") or MODEL
        if bridge_port is not None:
            anth_url = f"http://127.0.0.1:{bridge_port}"
            anth_key = "local-gemini-bridge"
        else:
            anth_url = CONFIG.get("anthropic_base_url", "https://go.penguin.ooo/api/anthropic")
            anth_key = primary_key
        cc_effort = "max" if THINKING in ("max", "xhigh") else THINKING
        env.update({
            "CLAUDE_CONFIG_DIR": str(cfg),
            "ANTHROPIC_BASE_URL": anth_url,
            "ANTHROPIC_AUTH_TOKEN": anth_key,
            "ANTHROPIC_MODEL": alias,
            "ANTHROPIC_DEFAULT_OPUS_MODEL": alias,
            "ANTHROPIC_DEFAULT_SONNET_MODEL": alias,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": alias,
            "ANTHROPIC_SMALL_FAST_MODEL": alias,
            "CLAUDE_CODE_SUBAGENT_MODEL": alias,
            "CLAUDE_CODE_EFFORT_LEVEL": cc_effort,
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "DISABLE_AUTOUPDATER": "1",
            "DISABLE_TELEMETRY": "1",
            "DISABLE_ERROR_REPORTING": "1",
            "DISABLE_BUG_COMMAND": "1",
            "API_TIMEOUT_MS": str(CONFIG.get("api_timeout_ms", 1800000)),
        })
        env.update(CONFIG.get("extra_env", {}))
        argv = [BIN, "-p", "--output-format", "stream-json", "--verbose",
                "--model", alias, "--effort", cc_effort, "--dangerously-skip-permissions"]
        return argv, env, prompt_file
    if HARNESS == "pi":
        pi_prov = CONFIG.get("pi_provider", "deepseek")
        env.update({"PI_CODING_AGENT_DIR": str(cfg), "PI_OFFLINE": "1"})
        if pi_prov == "google":
            env["GEMINI_API_KEY"] = secret.get("GEMINI_API_KEY") or primary_key
        elif pi_prov == "openai":
            env["OPENAI_API_KEY"] = secret.get("OPENAI_API_KEY") or primary_key
        else:
            env["DEEPSEEK_API_KEY"] = secret.get("DEEPSEEK_API_KEY") or primary_key
        env.update(CONFIG.get("extra_env", {}))
        prompt = prompt_file.read_text(encoding="utf-8")
        argv = [BIN, "-p", "--mode", "json", "--offline", "--provider", pi_prov,
                "--model", MODEL, "--thinking", THINKING, "--session-dir", str(cfg / "sessions"), prompt]
        return argv, env, None
    if HARNESS == "dsh":
        import dsh_support  # type: ignore

        return dsh_support.command_for(cfg, prompt_file, out_dir, env, secret, CONFIG, BIN)
    if HARNESS == "codex":
        if bridge_port is not None:
            _write_codex_config(cfg, f"http://127.0.0.1:{bridge_port}/v1")
            codex_key = "local-gemini-bridge"
        else:
            codex_key = primary_key
        (cfg / "home").mkdir(parents=True, exist_ok=True)
        env.update({
            "HOME": str(cfg / "home"),
            "CODEX_HOME": str(cfg),
            "RSI_CODEX_API_KEY": codex_key,
        })
        env.update(CONFIG.get("extra_env", {}))
        argv = [
            BIN, "exec",
            "--dangerously-bypass-approvals-and-sandbox",
            "--skip-git-repo-check",
            "--model", MODEL,
            "-c", f"model_reasoning_effort={THINKING}",
            "--json",
            "-",
        ]
        return argv, env, prompt_file
    raise SystemExit(f"unknown harness {HARNESS}")


def run_harness(
    cfg: Path,
    prompt_file: Path,
    out_dir: Path,
    workdir: Path,
    timeout: float | None,
    *,
    agents_md: str | None = None,
    skills_src: Path | None = None,
) -> dict:
    secret = load_secret_env()
    if HARNESS == "penguin":
        import penguin_support  # type: ignore

        return penguin_support.run_penguin(
            cfg=cfg,
            prompt_file=prompt_file,
            out_dir=out_dir,
            workdir=workdir,
            timeout=timeout,
            secret=secret,
            config=CONFIG,
            bin_path=BIN,
            prefix=PREFIX,
            agents_md=agents_md,
            skills_src=skills_src,
            copy_skills=copy_skills,
        )

    bridge: GeminiBridgeProcess | None = None
    bridge_port: int | None = None
    try:
        if CONFIG.get("use_gemini_bridge"):
            bridge = GeminiBridgeProcess(cfg, out_dir)
            bridge_port = bridge.start()
        argv, env, stdin_path = command_for(cfg, prompt_file, out_dir, secret, bridge_port=bridge_port)
        out_dir.mkdir(parents=True, exist_ok=True)
        started = now_ms()
        timed_out = False
        stdin = open(stdin_path, "rb") if stdin_path else subprocess.DEVNULL
        with open(out_dir / "stdout.jsonl", "wb") as out, open(out_dir / "stderr.txt", "wb") as err:
            proc = subprocess.Popen(argv, cwd=str(workdir), env=env, stdin=stdin, stdout=out, stderr=err,
                                    start_new_session=True)
            try:
                exit_code = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    exit_code = proc.wait(timeout=30)
                except Exception:
                    os.killpg(proc.pid, signal.SIGKILL)
                    exit_code = proc.wait()
            finally:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        if stdin_path:
            stdin.close()
        if HARNESS == "codex":
            shutil.rmtree(cfg / "shell_snapshots", ignore_errors=True)
        return {"exit_code": exit_code, "timed_out": timed_out, "started_at_ms": started,
                "finished_at_ms": now_ms(), "argv0": Path(argv[0]).name}
    finally:
        if bridge is not None:
            bridge.stop()


def remaining_budget() -> float | None:
    try:
        return float(DEADLINE_FILE.read_text().strip()) - time.time()
    except (OSError, ValueError):
        return None


def cmd_main(_args) -> int:
    timeout = CONFIG.get("run_timeout_sec")
    if timeout:
        DEADLINE_FILE.write_text(str(time.time() + float(timeout)))
    if (STATE / "training-request.json").is_file():
        import rsi_trainer  # type: ignore

        outcome = rsi_trainer.run_training(LOGS, CONFIG)
        (LOGS / "rsi-outcome.json").write_text(json.dumps(outcome, indent=2), encoding="utf-8")
        return 0 if outcome.get("exit_code") == 0 else int(outcome.get("exit_code", 1))
    agents_md = (STATE / "AGENTS.md").read_text(encoding="utf-8") if (STATE / "AGENTS.md").is_file() else None
    skills = STATE / "skills" if (STATE / "skills").is_dir() else None
    cfg = LOGS / HARNESS / "main"
    info = prepare_config(cfg, agents_md, skills)
    outcome = run_harness(
        cfg, PREFIX / "instruction.md", LOGS / HARNESS / "main-run",
        Path(CONFIG.get("workdir", "/app")),
        float(timeout) if timeout else None,
        agents_md=agents_md, skills_src=skills,
    )
    merged_info = {**info, **({k: v for k, v in outcome.items() if k == "skills"} if outcome.get("skills") else {})}
    outcome.update({"mode": "main", **merged_info})
    (LOGS / "rsi-outcome.json").write_text(json.dumps(outcome, indent=2), encoding="utf-8")
    return 0 if outcome["exit_code"] == 0 or outcome["timed_out"] else outcome["exit_code"]


def cmd_rollout(args) -> int:
    root = LOGS / "rollouts"
    root.mkdir(parents=True, exist_ok=True)
    label = "".join(c if c.isalnum() or c in "-_." else "-" for c in (args.label or "rollout"))[:60]
    ts = time.strftime("%H%M%S", time.gmtime())
    rdir = Path(tempfile.mkdtemp(prefix=f"{ts}-{label}-", dir=str(root)))
    skill = None if args.skill in (None, "", "none") else Path(args.skill).resolve()
    if skill is not None and not (skill / "SKILL.md").is_file():
        # Also allow a directory containing skill subfolders (e.g. RRSI multi-file state skills/)
        if not any((c / "SKILL.md").is_file() for c in skill.iterdir() if c.is_dir()):
            print(json.dumps({"error": f"{skill}/SKILL.md not found"}))
            return 2
    prompt_file = Path(args.prompt_file).resolve()
    workdir = Path(args.workdir or os.getcwd()).resolve()
    cfg = rdir / "config"
    agents_text = TEST_READER
    if args.agents_md:
        agents_text = Path(args.agents_md).read_text(encoding="utf-8")
    info = prepare_config(cfg, agents_text, skill)
    budget = remaining_budget()
    timeout = args.timeout
    if budget is not None:
        timeout = min(timeout or budget, max(30.0, budget - 30.0))
    shutil.copy2(prompt_file, rdir / "prompt.md")
    outcome = run_harness(
        cfg, prompt_file, rdir, workdir, timeout,
        agents_md=agents_text, skills_src=skill,
    )
    merged_info = {**info, **({k: v for k, v in outcome.items() if k == "skills"} if outcome.get("skills") else {})}
    outcome.update({"mode": "rollout", "label": label, "skill": str(skill) if skill else None,
                    "workdir": str(workdir), "rollout_dir": str(rdir), **merged_info})
    final = extract_final_text(rdir / "stdout.jsonl")
    (rdir / "final.txt").write_text(final, encoding="utf-8")
    outcome["final_text"] = str(rdir / "final.txt")
    (rdir / "outcome.json").write_text(json.dumps(outcome, indent=2), encoding="utf-8")
    print(json.dumps({k: outcome[k] for k in ("rollout_dir", "exit_code", "timed_out", "final_text", "skills")}))
    return 0 if outcome["exit_code"] == 0 else 1


def extract_final_text(stream: Path) -> str:
    if HARNESS == "penguin":
        import penguin_support  # type: ignore

        return penguin_support.final_text_from_stdout(stream)
    text = ""
    try:
        lines = stream.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return text
    for line in lines:
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if HARNESS == "claude-code" and ev.get("type") == "result":
            text = ev.get("result") or text
        elif HARNESS == "pi" and ev.get("type") == "message_end":
            msg = ev.get("message") or {}
            if msg.get("role") == "assistant":
                parts = msg.get("content") or []
                joined = "".join(p.get("text", "") for p in parts if isinstance(p, dict) and p.get("type") == "text")
                text = joined or text
        elif HARNESS == "dsh":
            import dsh_support  # type: ignore

            text = dsh_support.final_text_from_event(ev) or text
        elif HARNESS == "codex" and ev.get("type") == "item.completed":
            item = ev.get("item") or {}
            if item.get("type") == "agent_message" and isinstance(item.get("text"), str):
                text = item["text"] or text
    if not text and HARNESS == "dsh":
        text = "\n".join(l for l in lines if not l.startswith("{"))
    return text


def main() -> int:
    parser = argparse.ArgumentParser(prog="rollout" if sys.argv[0].endswith("rollout") else "driver.py")
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("main")
    r = sub.add_parser("rollout", help="fresh headless run with a chosen Skill (training rollouts)")
    r.add_argument("--skill", required=True, help="Skill folder containing SKILL.md, or 'none'")
    r.add_argument("--prompt-file", required=True, help="Markdown task prompt for the fresh run")
    r.add_argument("--workdir", help="working directory for the fresh run (default: cwd)")
    r.add_argument("--label", help="short name for the rollout directory")
    r.add_argument("--timeout", type=float, help="seconds (capped by the remaining training budget)")
    r.add_argument("--agents-md", help="optional path to custom AGENTS.md for this rollout")
    argv = sys.argv[1:]
    if sys.argv[0].endswith("rollout") and (not argv or argv[0] != "rollout"):
        argv = ["rollout", *argv]
    args = parser.parse_args(argv)
    if args.cmd == "main":
        return cmd_main(args)
    if args.cmd == "rollout":
        return cmd_rollout(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
