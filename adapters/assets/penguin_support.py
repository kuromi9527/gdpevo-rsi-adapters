"""PenguinHarness (`@prismshadow/penguin-cli@0.2.20`) in-container runner for driver.py.

Mirrors official `penguin_agent/run.sh` + `helper.mjs` in pure Python:
- Creates an isolated throw-away `PENGUIN_HOME` outside `/logs` (so `.project_config.toml`
  holding the API key never enters `/logs`).
- Copies `AGENTS.md` and `skills/` into `agents/default_agent/agent_state/`.
- Starts `penguin server` on `PORT=0 HOST=127.0.0.1`, waits for `/api/projects/<id>/usage` 200.
- Runs `penguin run --approve allow-all --source benchmark --json`.
- Collects `penguin cost --by session --json` and `--by model --json`, stops the server,
  copies traces to `out_dir/traces/` (scrubbing API keys), and deletes `PENGUIN_HOME`.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def _toml_str(val: str) -> str:
    return json.dumps(val, ensure_ascii=False)


def _render_project_config(
    *,
    provider: str,
    model_id: str,
    client_type: str,
    base_url: str,
    api_key: str,
    display_name: str,
) -> str:
    lines = [
        f"default_model = {{ provider = {_toml_str(provider)}, model_id = {_toml_str(model_id)} }}",
        "",
        "[providers]",
        "",
        "[[models]]",
        f"provider = {_toml_str(provider)}",
        f"model_id = {_toml_str(model_id)}",
        f"name = {_toml_str(display_name)}",
        f"client_type = {_toml_str(client_type)}",
        f"base_url = {_toml_str(base_url)}",
        f"api_key = {_toml_str(api_key)}",
        "",
    ]
    return "\n".join(lines)


def _penguin_api(root: Path, method: str, api_path: str, body: dict | None = None) -> tuple[int, str]:
    lock_file = root / "server.lock"
    token_file = root / "api-token"
    if not lock_file.is_file() or not token_file.is_file():
        return 0, ""
    try:
        lock = json.loads(lock_file.read_text(encoding="utf-8"))
        token = token_file.read_text(encoding="utf-8").strip()
        port = lock.get("port")
    except Exception:
        return 0, ""
    if not port or not token:
        return 0, ""
    url = f"http://localhost:{port}{api_path}"
    headers = {"Authorization": f"Bearer {token}"}
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")
    except Exception as exc:
        return 0, str(exc)


def _wait_project(root: Path, project_id: str, server_proc: subprocess.Popen, timeout_sec: float = 60.0) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        if server_proc.poll() is not None:
            return False
        status, _ = _penguin_api(root, "GET", f"/api/projects/{project_id}/usage")
        if status == 200:
            return True
        time.sleep(0.5)
    return False


def _scrub_dir(root: Path, secrets: list[str]) -> None:
    needles = [s.encode("utf-8") for s in secrets if s and len(s) >= 8]
    if not needles or not root.is_dir():
        return
    for p in root.rglob("*"):
        if not p.is_file() or p.is_symlink():
            continue
        try:
            if p.stat().st_size > 128 * 1024 * 1024:
                continue
            raw = p.read_bytes()
        except OSError:
            continue
        new = raw
        for n in needles:
            if n in new:
                new = new.replace(n, b"[REDACTED]")
        if new != raw:
            try:
                p.write_bytes(new)
            except OSError:
                pass


def run_penguin(
    *,
    cfg: Path,
    prompt_file: Path,
    out_dir: Path,
    workdir: Path,
    timeout: float | None,
    secret: dict[str, str],
    config: dict[str, Any],
    bin_path: str,
    prefix: Path,
    agents_md: str | None,
    skills_src: Path | None,
    copy_skills,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.mkdir(parents=True, exist_ok=True)
    project_id = "default_project"
    agent_id = "default_agent"
    proto = config.get("protocol", "deepseek")
    model_id = config["model_id"]
    thinking = config.get("thinking", "max")
    # PenguinHarness thinking level ladder: low | medium | high | xhigh | max
    api_key = (
        (secret.get("GEMINI_API_KEY") if proto == "google" else None)
        or (secret.get("OPENAI_API_KEY") if proto == "openai" else None)
        or secret.get("DEEPSEEK_API_KEY")
        or secret.get("API_KEY")
        or ""
    )
    if proto == "openai":
        p_provider = config.get("penguin_provider", "openai")
        p_client = config.get("penguin_client_type", "openai-official")
        p_base = config.get("openai_base_url", "https://api.openai.com/v1")
    elif proto == "google":
        p_provider = config.get("penguin_provider", "penguin-go")
        p_client = config.get("penguin_client_type", "mmsp")
        p_base = (
            config.get("google_root_url", "https://go.penguin.ooo/api/google")
            if p_client == "google-genai"
            else config.get("mmsp_base_url", "https://go.penguin.ooo/api/v1")
        )
    else:
        p_provider = config.get("penguin_provider", "penguin-go")
        p_client = config.get("penguin_client_type", "mmsp")
        p_base = config.get("mmsp_base_url", "https://go.penguin.ooo/api/v1")

    penguin_home = Path(tempfile.mkdtemp(prefix="penguin-home-"))
    server_proc: subprocess.Popen | None = None
    started = int(time.time() * 1000)
    timed_out = False
    exit_code = 3
    skills_installed: list[str] = []

    base_env = {
        k: v for k, v in os.environ.items()
        if not k.startswith(("PENGUIN_", "CLAUDE", "ANTHROPIC", "PI_", "DSH_", "DEEPSEEK", "OPENAI", "GEMINI"))
    }
    base_env.update({
        "HOME": os.environ.get("HOME", "/home/agent"),
        "NO_COLOR": "1",
        "TERM": "dumb",
        "PENGUIN_HOME": str(penguin_home),
        "PENGUIN_LANG": "en",
        "PATH": f"{prefix}/node/bin:{prefix}/cli/bin:{prefix}/bin:" + base_env.get("PATH", "/usr/bin:/bin"),
    })

    try:
        proj_dir = penguin_home / "projects" / project_id
        state_dir = proj_dir / "agents" / agent_id / "agent_state"
        state_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.symlink(f"projects/{project_id}", penguin_home / project_id)
        except OSError:
            pass

        cfg_toml = _render_project_config(
            provider=p_provider,
            model_id=model_id,
            client_type=p_client,
            base_url=p_base,
            api_key=api_key,
            display_name=model_id,
        )
        cfg_file = proj_dir / ".project_config.toml"
        fd = os.open(cfg_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(cfg_toml)

        if agents_md:
            (state_dir / "AGENTS.md").write_text(agents_md, encoding="utf-8")
        if skills_src is not None and skills_src.is_dir():
            skills_installed = copy_skills(skills_src, state_dir / "skills")
            # Also copy any sibling files (e.g. RRSI AGENTS.md already handled above)

        # Start penguin server from prefix (never from workspace!)
        srv_env = dict(base_env, PORT="0", HOST="127.0.0.1")
        srv_log = open(out_dir / "penguin-server.log", "wb")
        try:
            server_proc = subprocess.Popen(
                [bin_path, "server"],
                cwd=str(prefix),
                env=srv_env,
                stdin=subprocess.DEVNULL,
                stdout=srv_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        finally:
            srv_log.close()

        server_ready = _wait_project(penguin_home, project_id, server_proc, timeout_sec=60.0)
        if not server_ready:
            return {
                "exit_code": 3,
                "timed_out": False,
                "started_at_ms": started,
                "finished_at_ms": int(time.time() * 1000),
                "argv0": "penguin",
                "server_ready": False,
                "skills": skills_installed,
            }

        prompt_text = prompt_file.read_text(encoding="utf-8")
        argv = [
            bin_path, "run",
            "-m", prompt_text,
            "--workspace", str(workdir),
            "--project-id", project_id,
            "--agent-id", agent_id,
            "--provider", p_provider,
            "--model-id", model_id,
            "--thinking", thinking,
            "--approve", "allow-all",
            "--source", "benchmark",
            "--json",
        ]
        if timeout is not None and timeout > 0:
            argv.extend(["--timeout", f"{int(timeout)}s"])

        with open(out_dir / "stdout.jsonl", "wb") as out_f, open(out_dir / "stderr.txt", "wb") as err_f:
            proc = subprocess.Popen(
                argv,
                cwd=str(prefix),
                env=base_env,
                stdin=subprocess.DEVNULL,
                stdout=out_f,
                stderr=err_f,
                start_new_session=True,
            )
            wait_limit = (timeout + 60.0) if timeout is not None else None
            try:
                exit_code = proc.wait(timeout=wait_limit)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(proc.pid, signal.SIGINT)
                    exit_code = proc.wait(timeout=15)
                except Exception:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    exit_code = proc.wait()

        # Check soft timeout status from penguin-run JSON output
        run_obj: dict[str, Any] = {}
        try:
            raw_out = (out_dir / "stdout.jsonl").read_text(encoding="utf-8", errors="replace").strip()
            if raw_out:
                run_obj = json.loads(raw_out.splitlines()[-1])
        except Exception:
            run_obj = {}
        if run_obj.get("status") == "running" and run_obj.get("sessionId"):
            timed_out = True
            sid = run_obj["sessionId"]
            _penguin_api(penguin_home, "POST", f"/api/sessions/{sid}/abort")
            abort_deadline = time.time() + 45.0
            while time.time() < abort_deadline:
                st, body = _penguin_api(penguin_home, "GET", f"/api/sessions/{sid}")
                if st == 200:
                    try:
                        if (json.loads(body).get("session") or {}).get("status") == "idle":
                            break
                    except Exception:
                        pass
                time.sleep(1.0)

        # Collect exact product usage/cost before stopping server
        for by_kind, fname in (("session", "penguin-cost-by-session.json"), ("model", "penguin-cost-by-model.json")):
            res = subprocess.run(
                [bin_path, "cost", "--by", by_kind, "--days", "7", "--project-id", project_id, "--json"],
                cwd=str(prefix),
                env=base_env,
                capture_output=True,
                timeout=30,
            )
            if res.stdout:
                (out_dir / fname).write_bytes(res.stdout)

        # Copy traces out for trajectory extraction & RFC-0002 export
        agents_dir = proj_dir / "agents"
        if agents_dir.is_dir():
            for agent_sub in agents_dir.iterdir():
                tr = agent_sub / "traces"
                if tr.is_dir():
                    dest = out_dir / "traces" / agent_sub.name
                    shutil.copytree(tr, dest, dirs_exist_ok=True)

        _scrub_dir(out_dir, [api_key, *[v for v in secret.values() if isinstance(v, str)]])

        return {
            "exit_code": exit_code,
            "timed_out": timed_out,
            "started_at_ms": started,
            "finished_at_ms": int(time.time() * 1000),
            "argv0": "penguin",
            "server_ready": True,
            "session_id": run_obj.get("sessionId"),
            "run_status": run_obj.get("status"),
            "skills": skills_installed,
        }
    finally:
        if server_proc is not None:
            try:
                subprocess.run(
                    [bin_path, "server", "stop", "--root", str(penguin_home)],
                    cwd=str(prefix),
                    env=base_env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=20,
                )
            except Exception:
                pass
            try:
                server_proc.wait(timeout=10)
            except Exception:
                try:
                    os.killpg(server_proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        shutil.rmtree(penguin_home, ignore_errors=True)


def final_text_from_stdout(stream: Path) -> str:
    try:
        raw = stream.read_text(encoding="utf-8", errors="replace").strip()
        if not raw:
            return ""
        obj = json.loads(raw.splitlines()[-1])
        if isinstance(obj, dict) and isinstance(obj.get("text"), str):
            return obj["text"]
    except Exception:
        pass
    return ""
