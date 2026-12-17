#!/usr/bin/env python3
"""Scheduler for the GDPEVO Essential RSI benchmark (Row 13 + Row 14).

Supports 5 harnesses (penguin, pi, dsh, claude-code, codex),
3 models (deepseek-flash, gemini-4-hydrogen, gpt-6.2-sol),
and 5 variants (baseline, skillopt, skilladam, rrsi, rsiagent).

Backward-compatible with existing deepseek-flash units in results/plan.json:
  deepseek-flash UIDs:  train/<harness>/<method>/<scenario>
                        test/<harness>/<variant>/<scenario>/<task>/r<rep>
  other models UIDs:    train/<model>/<harness>/<method>/<scenario>
                        test/<model>/<harness>/<variant>/<scenario>/<task>/r<rep>

Usage:
    orchestrate.py plan-matrix [--include-gpt] [--include-published]
    orchestrate.py plan [--model ...] [--harness ...] [--scenario ...] [--variant ...]
    orchestrate.py run [--concurrency 24] [--max-train 8] [--only <glob> ...]
    orchestrate.py status [--model <m>]
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

EXP = Path("/data/plugin-harness/rsi-exp")
DATA = Path("/data/plugin-harness/gdpevo-essential")
PLAN = EXP / "results" / "plan.json"
RUNS = EXP / "runs"
LOGS = EXP / "logs" / "harbor"
SCENARIOS = [
    "court-clerk-operations", "coverage-review", "engineering-portfolio-analytics",
    "financial-control", "portfolio-management", "service-ticket-resolution",
]
METHODS = ["skillopt", "skilladam", "rrsi", "rsiagent"]
VARIANTS = ["baseline", *METHODS]
REPS = 3
MAX_ATTEMPTS = 4

HARNESSES = {
    "claude-code": {
        "agent": "cc_agent:ClaudeCodeGDP",
        "bundle": EXP / "bundles/claude-code-2.1.336-node-24.18.0-linux-x64.tar.gz",
    },
    "pi": {
        "agent": "pi_gdp_agent:PiGDP",
        "bundle": EXP / "bundles/pi-1.8.0-node-24.18.0-linux-x64.tar.gz",
    },
    "dsh": {
        "agent": "dsh_agent:DSHAgent",
        "bundle": EXP / "bundles/dsh-0.2.2-rc.5-node-24.18.0-linux-x64.tar.gz",
    },
    "codex": {
        "agent": "codex_gdp_agent:CodexGDP",
        "bundle": EXP / "bundles/codex-0.174.0-node-24.18.0-linux-x64.tar.gz",
    },
    "penguin": {
        "agent": "penguin_gdp_agent:PenguinGDP",
        "bundle": EXP / "bundles/penguin-0.2.20-node-24.18.0-linux-x64.tar.gz",
    },
}

MODELS = {
    "deepseek-flash": {
        "harbor_model": "deepseek/deepseek-flash",
        "thinking": "max",
        "api_host": "go.penguin.ooo",
        "secrets_provider": "deepseek",
    },
    "gemini-4-hydrogen": {
        "harbor_model": "google/gemini-4-hydrogen",
        "thinking": "xhigh",
        "api_host": "go.penguin.ooo",
        "secrets_provider": "google",
    },
    "gpt-6.2-sol": {
        "harbor_model": "openai/gpt-6.2-sol",
        "thinking": "max",
        "api_host": "api.openai.com",
        "secrets_provider": "openai",
    },
}


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def unit_model(u: dict) -> str:
    return u.get("model") or "deepseek-flash"


def load() -> dict:
    if PLAN.exists():
        return json.loads(PLAN.read_text())
    return {"created": utc(), "units": {}}


def save(plan: dict) -> None:
    PLAN.parent.mkdir(parents=True, exist_ok=True)
    tmp = PLAN.with_suffix(".tmp")
    tmp.write_text(json.dumps(plan, indent=1, sort_keys=True))
    os.replace(tmp, PLAN)


def test_tasks(scenario: str) -> list[str]:
    root = DATA / f"penguinharness-benchmark-gdpevo-essential-{scenario}-test" / "tasks"
    return sorted(p.name for p in root.iterdir() if (p / "task.toml").is_file())


def train_uid(model: str, harness: str, method: str, scenario: str) -> str:
    if model == "deepseek-flash":
        return f"train/{harness}/{method}/{scenario}"
    return f"train/{model}/{harness}/{method}/{scenario}"


def test_uid(model: str, harness: str, variant: str, scenario: str, task: str, rep: int) -> str:
    if model == "deepseek-flash":
        return f"test/{harness}/{variant}/{scenario}/{task}/r{rep}"
    return f"test/{model}/{harness}/{variant}/{scenario}/{task}/r{rep}"


# -- planning -----------------------------------------------------------------------------


def _add_combos(plan: dict, combos: list[tuple[str, str, str, str]]) -> int:
    """Add (model, harness, variant, scenario) tuples to plan."""
    units = plan["units"]
    added = 0
    for model, h, v, s in combos:
        if v in METHODS:
            uid = train_uid(model, h, v, s)
            if uid not in units:
                units[uid] = {
                    "kind": "train", "model": model, "harness": h, "method": v, "scenario": s,
                    "status": "pending", "attempts": [],
                }
                added += 1
        for task in test_tasks(s):
            for rep in range(1, REPS + 1):
                uid = test_uid(model, h, v, s, task, rep)
                if uid not in units:
                    units[uid] = {
                        "kind": "test", "model": model, "harness": h, "variant": v, "scenario": s,
                        "task": task, "rep": rep, "status": "pending", "attempts": [],
                    }
                    added += 1
    return added


def cmd_plan(args) -> None:
    plan = load()
    combos = [
        (m, h, v, s)
        for m in args.model
        for h in args.harness
        for v in args.variant
        for s in args.scenario
    ]
    added = _add_combos(plan, combos)
    save(plan)
    print(f"added {added} units; total {len(plan['units'])}")


def cmd_plan_matrix(args) -> None:
    """Populate the exact Row 13 + Row 14 GDPEvo Essential matrix."""
    plan = load()
    combos: list[tuple[str, str, str, str]] = []
    # Row 14: 5 harnesses x {deepseek-flash, gemini-4-hydrogen} x {baseline, skillopt, skilladam}
    for m in ("deepseek-flash", "gemini-4-hydrogen"):
        for h in ("penguin", "pi", "dsh", "claude-code", "codex"):
            for v in ("baseline", "skillopt", "skilladam"):
                if not args.include_published and m == "deepseek-flash" and h == "penguin":
                    continue  # already published in penguin-harness-benchmark/experiments/gdpevo-essential
                for s in SCENARIOS:
                    combos.append((m, h, v, s))
    # Row 13 net-new: PenguinHarness x {deepseek-flash, gemini-4-hydrogen} x {rrsi, rsiagent}
    for m in ("deepseek-flash", "gemini-4-hydrogen"):
        for v in ("rrsi", "rsiagent"):
            for s in SCENARIOS:
                combos.append((m, "penguin", v, s))
    # Row 13 GPT-6.2-Sol slice: PenguinHarness x gpt-6.2-sol x all 5 variants
    if args.include_gpt:
        for v in ("baseline", "skillopt", "skilladam", "rrsi", "rsiagent"):
            for s in SCENARIOS:
                combos.append(("gpt-6.2-sol", "penguin", v, s))
    added = _add_combos(plan, combos)
    save(plan)
    print(f"plan-matrix added {added} units; total {len(plan['units'])}")


# -- launching ----------------------------------------------------------------------------


def state_dir_for(u: dict) -> Path:
    m = unit_model(u)
    prefix = "" if m == "deepseek-flash" else f"{m}-"
    if u["kind"] == "train":
        return EXP / "states" / "train" / f"{prefix}{u['method']}-{u['harness']}-{u['scenario']}"
    if u["variant"] == "baseline":
        return EXP / "states" / "test-base"
    return EXP / "states" / "final" / f"{prefix}{u['variant']}-{u['harness']}-{u['scenario']}"


def ensure_train_state(u: dict) -> None:
    path = state_dir_for(u)
    if not (path / "training-request.json").is_file():
        subprocess.run(
            [sys.executable, str(EXP / "scripts/make_states.py"), "train",
             u["method"], u["harness"], u["scenario"], unit_model(u)],
            check=True, stdout=subprocess.DEVNULL,
        )


def _resolve_api_host(model: str) -> str:
    spec = MODELS[model]
    host = spec["api_host"]
    if model == "gpt-6.2-sol":
        env_path = EXP / "secrets" / "openai.env"
        if env_path.is_file():
            for raw in env_path.read_text(encoding="utf-8").splitlines():
                line = raw.strip().removeprefix("export ").strip()
                if line.startswith("OPENAI_BASE_URL="):
                    val = line.split("=", 1)[1].strip().strip("'").strip('"')
                    parsed = urlparse(val)
                    if parsed.hostname:
                        host = parsed.hostname
    return host


def launch(uid: str, u: dict) -> dict:
    m = unit_model(u)
    mspec = MODELS[m]
    h = HARNESSES[u["harness"]]
    attempt = len(u["attempts"]) + 1
    kind = u["kind"]
    m_tag = "" if m == "deepseek-flash" else f"{m}__"
    if kind == "train":
        ensure_train_state(u)
        pkg = f"penguinharness-benchmark-gdpevo-essential-{u['scenario']}-train"
        task = "train_tasks"
        job = f"train__{m_tag}{u['harness']}__{u['method']}__{u['scenario']}__a{attempt}"
    else:
        pkg = f"penguinharness-benchmark-gdpevo-essential-{u['scenario']}-test"
        task = u["task"]
        job = f"test__{m_tag}{u['harness']}__{u['variant']}__{task}__r{u['rep']}__a{attempt}"
    state = state_dir_for(u)
    if not state.is_dir():
        raise RuntimeError(f"state {state} missing for {uid}")
    out = RUNS / kind
    out.mkdir(parents=True, exist_ok=True)
    if (out / job).exists():
        job = f"{job}__{int(time.time())}"
    LOGS.mkdir(parents=True, exist_ok=True)
    api_host = _resolve_api_host(m)
    cmd = [
        "harbor", "run", "-p", f"{pkg}/tasks", "-i", task,
        "-a", h["agent"], "-m", mspec["harbor_model"],
        "--ak", f"install_bundle={h['bundle']}",
        "--ak", f"state_dir={state}",
        "--ak", f"thinking={mspec['thinking']}",
        "--ak", "run_timeout=task",
        "--allow-agent-host", api_host,
        "--agent-setup-timeout-multiplier", "2.5",
        "-k", "1", "-n", "1", "--job-name", job, "-o", str(out), "-y",
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(EXP / "adapters")
    env.setdefault("RSI_SECRETS_DIR", str(EXP / "secrets"))
    log = open(LOGS / f"{job}.log", "wb")
    try:
        proc = subprocess.Popen(cmd, cwd=str(DATA), env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
    finally:
        log.close()
    rec = {"attempt": attempt, "job": job, "job_dir": str(out / job), "pid": proc.pid,
           "started": utc(), "state_dir": str(state)}
    u["attempts"].append(rec)
    u["status"] = "running"
    return rec


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        done, _ = os.waitpid(pid, os.WNOHANG)
        return done == 0
    except ChildProcessError:
        return Path(f"/proc/{pid}").exists() and "zombie" not in Path(f"/proc/{pid}/status").read_text().lower()


def trial_result(job_dir: Path) -> dict | None:
    for f in sorted(job_dir.glob("*__*/result.json")):
        try:
            return json.loads(f.read_text()) | {"_trial_dir": str(f.parent)}
        except ValueError:
            return None
    return None


QUOTA_ERROR_RE = re.compile(
    r"(?:HTTP\s+Error\s+402|API\s+Error:\s*402|\"error_status\"\s*:\s*402|\"status\"\s*:\s*402|"
    r"\"code\"\s*:\s*\"insufficient[_ ]?(?:balance|quota|funds)\"|"
    r"\"type\"\s*:\s*\"insufficient[_ ]?(?:balance|quota|funds)\"|"
    r"llm\s+request\s+error:\s*Insufficient\s+balance|"
    r"\"errorMessage\"\s*:\s*\"402[:\s]|Payment\s+Required|credit\s+balance\s+is\s+too\s+low|"
    r"exceeded\s+your\s+current\s+quota|usage_limit_reached|weekly\s+usage\s+limit|"
    r"gateway\s+key.*limit|account.*quota.*reached|stop-at|余额不足)",
    re.IGNORECASE,
)


def _has_quota_error(res: dict) -> str | None:
    exc = res.get("exception_info") or {}
    exc_text = f"{exc.get('exception_type', '')}: {exc.get('exception_message', '')}"
    m = QUOTA_ERROR_RE.search(exc_text)
    if m:
        return m.group(0)
    tdir = res.get("_trial_dir")
    if not tdir:
        return None
    agent_dir = Path(tdir) / "agent"
    if not agent_dir.is_dir():
        return None
    meta = (res.get("agent_result") or {}).get("metadata") or {}
    reward = ((res.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    if meta.get("status") == "completed" and (reward or 0) > 0:
        return None
    candidates = [
        *agent_dir.glob("*/main-run/stderr.txt"),
        *agent_dir.glob("*/main-run/stdout.jsonl"),
        *agent_dir.glob("*/main-run/gemini-bridge.stderr"),
        *agent_dir.glob("**/penguin-cost-by-model.json"),
        *agent_dir.glob("**/penguin-cost-by-session.json"),
        *agent_dir.glob("rollouts/*/stderr.txt"),
        *agent_dir.glob("rollouts/*/stdout.jsonl"),
        agent_dir / "optimizer" / "progress.log",
    ]
    for p in candidates:
        try:
            size = p.stat().st_size
            with p.open("rb") as fh:
                if size > 16384:
                    fh.seek(size - 16384)
                tail = fh.read().decode("utf-8", errors="replace")
            m = QUOTA_ERROR_RE.search(tail)
            if m:
                return f"{p.name}: {m.group(0)}"
        except OSError:
            continue
    return None


SILENT_API_ERROR_RE = re.compile(
    r"(?:Insufficient balance|HTTP\s+Error\s+402|\"code\"\s*:\s*429|HTTP\s+429|\b429\s*[:\s]|"
    r"RESOURCE_EXHAUSTED|Resource exhausted|Too Many Requests|Too many concurrent requests|"
    r"Maximum concurrency limit|llm request failed after \d+ retries|Model request failed|"
    r"Invalid API token|Project does not exist|UND_ERR_CONNECT_TIMEOUT|Connect Timeout|"
    r"fetch failed|ECONNRESET|socket hang up|502 Bad Gateway|503 Service|529|server_is_overloaded)",
    re.IGNORECASE,
)


def _has_silent_api_error(res: dict) -> str | None:
    """Detect API/network failures that caused a harness to exit 0 without submitting an answer."""
    tdir = res.get("_trial_dir")
    if not tdir:
        return None
    tpath = Path(tdir)
    vfile = tpath / "verifier" / "test-stdout.txt"
    try:
        vtxt = vfile.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    if '"answer_status": "missing"' not in vtxt:
        return None
    agent_dir = tpath / "agent"
    if not agent_dir.is_dir():
        return None
    # 1. PenguinHarness cost/error summaries
    for pf in list(agent_dir.rglob("penguin-cost-by-model.json")) + list(agent_dir.rglob("penguin-cost-by-session.json")):
        try:
            txt = pf.read_text(encoding="utf-8", errors="replace")
            for m in re.finditer(r'"(?:message|error_message)"\s*:\s*"([^"]+)"', txt):
                hit = SILENT_API_ERROR_RE.search(m.group(1))
                if hit:
                    return f"{pf.name}: {hit.group(0)}"
        except OSError:
            continue
    # 2. Pi session jsonl (strictly error assistant messages)
    for jf in agent_dir.rglob("*.jsonl"):
        if jf.name == "stdout.jsonl":
            continue
        try:
            if jf.stat().st_size > 20_000_000:
                continue
            for line in jf.read_text(encoding="utf-8", errors="replace").splitlines():
                if '"stopReason":"error"' not in line and '"errorMessage"' not in line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                msg = obj.get("message") if isinstance(obj, dict) else None
                if not isinstance(msg, dict):
                    msg = obj if isinstance(obj, dict) else {}
                em = str(msg.get("errorMessage") or "")
                hit = SILENT_API_ERROR_RE.search(em)
                if hit:
                    return f"pi: {hit.group(0)}"
        except OSError:
            continue
    # 3. Harness stderr / bridge stderr
    for ef in list(agent_dir.rglob("stderr.txt")) + list(agent_dir.rglob("gemini-bridge.stderr")):
        try:
            tail = ef.read_text(encoding="utf-8", errors="replace")[-8192:]
            hit = SILENT_API_ERROR_RE.search(tail)
            if hit:
                return f"{ef.name}: {hit.group(0)}"
        except OSError:
            continue
    return None


def classify(res: dict | None, kind: str = "test") -> tuple[str, str]:
    """(outcome, reason): done | retry | quota_paused | failed."""
    if res is None:
        return "retry", "no trial result"
    q = _has_quota_error(res)
    if q:
        return "quota_paused", f"API balance/quota exhausted ({q})"
    exc = res.get("exception_info") or {}
    exc_type = str(exc.get("exception_type") or "")
    msg = f"{exc_type}: {exc.get('exception_message', '')}"
    if "address pool" in msg or "fully subnetted" in msg:
        return "retry", "docker address pool exhausted"
    if "No such exec instance" in msg:
        return "retry", "docker exec interrupted"
    if exc_type and exc_type != "AgentTimeoutError":
        return "retry", f"exception ({msg.strip(': ')[:180]})"
    agent_exec = res.get("agent_execution") or {}
    meta = ((res.get("agent_result") or {}).get("metadata") or {})
    if not agent_exec.get("started_at"):
        return "retry", f"agent never started ({msg.strip(': ')[:200]})"
    if meta.get("status") not in ("completed", "timeout"):
        return "retry", f"agent status={meta.get('status')} ({msg.strip(': ')[:160]})"
    if not meta.get("requests"):
        return "retry", f"no model requests ({meta.get('status')}; {msg.strip(': ')[:200]})"
    reward = ((res.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    if reward is None:
        if kind == "train":
            return "retry", "train verifier produced no reward"
        return "done", "no reward (verifier gave none)"
    if kind == "train" and float(reward) <= 0.0:
        return "retry", "train reward=0.0 (likely rollout error)"
    if kind == "test" and float(reward) == 0.0:
        api_err = _has_silent_api_error(res)
        if api_err:
            return "retry", f"silent API error caused missing answer ({api_err})"
    return "done", f"reward={reward}"


def finish_train(uid: str, u: dict, res: dict) -> bool:
    """Freeze exported Skill as final test State for this (model, harness, method, scenario)."""
    trial = Path(res["_trial_dir"])
    direct = trial / "artifacts" / "submission" / "skill" / "SKILL.md"
    candidates = (
        ([direct] if direct.is_file() else [])
        + list(trial.glob("artifacts/**/submission/skill/SKILL.md"))
        + list(trial.glob("artifacts/**/skill/SKILL.md"))
    )
    if not candidates:
        u["skill"] = None
        u["note"] = "no exported Skill"
        return False
    skill_dir = candidates[0].parent
    out = state_dir_for({
        "kind": "test", "model": unit_model(u), "variant": u["method"],
        "harness": u["harness"], "scenario": u["scenario"],
    })
    subprocess.run(
        [sys.executable, str(EXP / "scripts/make_states.py"), "final", str(skill_dir), str(out)],
        check=True, stdout=subprocess.DEVNULL,
    )
    u["skill"] = str(skill_dir)
    u["final_state"] = str(out)
    return True


def _is_transient_harbor_startup(job: str) -> str | None:
    """Detect transient dockerd-busy Harbor startup errors that shouldn't burn MAX_ATTEMPTS."""
    log_path = LOGS / f"{job}.log"
    if not log_path.is_file():
        return None
    try:
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-4096:]
    except OSError:
        return None
    for needle in (
        "network_mode='allowlist' is not supported",
        "address pool",
        "fully subnetted",
        "Cannot connect to the Docker daemon",
        "Error response from daemon",
    ):
        if needle in tail:
            return needle
    return None


def poll(plan: dict) -> set[str]:
    quota_models: set[str] = set()
    for uid, u in plan["units"].items():
        if u["status"] != "running":
            continue
        rec = u["attempts"][-1]
        if pid_alive(rec["pid"]):
            continue
        res = trial_result(Path(rec["job_dir"]))
        outcome, reason = classify(res, kind=u["kind"])
        if outcome == "retry" and reason == "no trial result":
            hiccup = _is_transient_harbor_startup(rec["job"])
            if hiccup:
                u["attempts"].pop()
                u["status"] = "pending"
                u["note"] = f"transient startup retry ({hiccup})"
                print(f"[{utc()}] {uid}: pending (transient harbor startup: {hiccup})", flush=True)
                continue
        rec.update({"finished": utc(), "outcome": outcome, "reason": reason,
                    "trial_dir": (res or {}).get("_trial_dir")})
        if outcome == "quota_paused":
            quota_models.add(unit_model(u))
            u["attempts"].pop()
            u["status"] = "pending"
            u["note"] = reason
        elif outcome == "retry" and len(u["attempts"]) < MAX_ATTEMPTS:
            u["status"] = "pending"
        elif outcome == "retry":
            u["status"] = "failed"
        else:
            if u["kind"] == "train" and res is not None:
                try:
                    ok = finish_train(uid, u, res)
                    if not ok and len(u["attempts"]) < MAX_ATTEMPTS:
                        u["status"] = "pending"
                        print(f"[{utc()}] {uid}: retry (no exported Skill)", flush=True)
                        continue
                except Exception as exc:
                    u["note"] = f"freeze failed: {exc}"
            u["status"] = "done"
        print(f"[{utc()}] {uid}: {u['status']} ({reason})", flush=True)
    return quota_models


def available_mem_gb() -> float:
    """Return Linux MemAvailable in GiB from /proc/meminfo."""
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                return kb / (1024.0 * 1024.0)
    except OSError:
        pass
    return 999.0


def ready(u: dict, plan: dict) -> bool:
    if u["status"] != "pending":
        return False
    if u["kind"] == "test" and u["variant"] in METHODS:
        t = plan["units"].get(train_uid(unit_model(u), u["harness"], u["variant"], u["scenario"]))
        return bool(t and t["status"] == "done" and t.get("final_state"))
    return True


SCENARIO_ORDER = {
    s: i for i, s in enumerate([
        "financial-control", "coverage-review", "service-ticket-resolution",
        "portfolio-management", "engineering-portfolio-analytics", "court-clerk-operations",
    ])
}


def _parse_model_caps(items: list[str] | None) -> dict[str, int]:
    caps: dict[str, int] = {}
    for item in items or []:
        if "=" not in item:
            continue
        k, v = item.split("=", 1)
        caps[k.strip()] = int(v.strip())
    return caps


def pick(
    plan: dict,
    running_by_model: Counter,
    running_train_by_model: Counter,
    max_train: int,
    max_per_model: int,
    only: list[str],
    allowed_models: set[str] | None,
    paused_models: set[str],
    model_caps: dict[str, int] | None = None,
    model_train_caps: dict[str, int] | None = None,
) -> str | None:
    model_caps = model_caps or {}
    model_train_caps = model_train_caps or {}

    def ok(uid: str, u: dict) -> bool:
        m = unit_model(u)
        if m in paused_models:
            return False
        if allowed_models is not None and m not in allowed_models:
            return False
        cap = model_caps.get(m, max_per_model)
        if running_by_model[m] >= cap:
            return False
        return not only or any(fnmatch.fnmatch(uid, pat) for pat in only)

    def skey(item: tuple[str, dict]) -> tuple:
        uid, u = item
        return (SCENARIO_ORDER.get(u["scenario"], 99), u.get("rep", 0), uid)

    pending = [(uid, u) for uid, u in plan["units"].items() if ok(uid, u) and ready(u, plan)]
    if not pending:
        return None

    # Group ready units by model and choose from the model with the lowest fill ratio
    # (running / cap) so models with smaller per-model caps (e.g. gpt-6.2-sol=8) stay utilized
    # alongside high-cap models (deepseek-flash=42, gemini-4-hydrogen=42).
    by_model: dict[str, list[tuple[str, dict]]] = {}
    for item in pending:
        by_model.setdefault(unit_model(item[1]), []).append(item)

    total_running_train = sum(running_train_by_model.values())
    active_models = sorted(
        by_model.keys(),
        key=lambda m: (running_by_model[m] / max(1, model_caps.get(m, max_per_model)), running_by_model[m], m),
    )
    default_train_cap = max(1, (max_train + max(1, len(active_models)) - 1) // max(1, len(active_models)))

    for m in active_models:
        items = by_model[m]
        m_train_cap = model_train_caps.get(m, default_train_cap)
        trains = [it for it in items if it[1]["kind"] == "train"]
        finals = [it for it in items if it[1]["kind"] == "test" and it[1]["variant"] in METHODS]
        bases = [it for it in items if it[1]["kind"] == "test" and it[1]["variant"] == "baseline"]
        if trains and total_running_train < max_train and running_train_by_model[m] < m_train_cap:
            return min(trains, key=skey)[0]
        if finals:
            return min(finals, key=skey)[0]
        if bases:
            return min(bases, key=skey)[0]
        if trains and total_running_train < max_train and running_train_by_model[m] < model_train_caps.get(m, max_train):
            return min(trains, key=skey)[0]
    return None


def cmd_run(args) -> None:
    stop = {"flag": False}
    paused_models: set[str] = set()
    allowed_models = set(args.models) if args.models else None
    model_caps = _parse_model_caps(args.model_caps)
    model_train_caps = _parse_model_caps(args.model_train_caps)
    last_mem_warn = 0.0
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    while not stop["flag"]:
        plan = load()
        hit = poll(plan)
        for m in sorted(hit):
            if m not in paused_models:
                paused_models.add(m)
                print(
                    f"[{utc()}] *** MODEL PAUSED ({m}): API balance/quota exhausted. "
                    f"Holding new {m} launches while other models keep running. ***",
                    flush=True,
                )
        running_units = [u for u in plan["units"].values() if u["status"] == "running"]
        running_by_model = Counter(unit_model(u) for u in running_units)
        running_train_by_model = Counter(unit_model(u) for u in running_units if u["kind"] == "train")
        free = args.concurrency - len(running_units)
        launched_this_tick = 0
        while free > 0 and not stop["flag"]:
            avail_gb = available_mem_gb()
            if avail_gb < args.min_free_gb:
                now = time.time()
                if now - last_mem_warn >= 60.0:
                    print(
                        f"[{utc()}] [mem-guard] MemAvailable={avail_gb:.1f} GiB < {args.min_free_gb:.1f} GiB "
                        f"(running={len(running_units)}); holding new launches until memory frees.",
                        flush=True,
                    )
                    last_mem_warn = now
                break
            if os.getloadavg()[0] > args.max_load:
                time.sleep(3.0)
                if os.getloadavg()[0] > args.max_load:
                    break
            uid = pick(
                plan,
                running_by_model,
                running_train_by_model,
                args.max_train,
                args.max_per_model,
                args.only,
                allowed_models,
                paused_models,
                model_caps=model_caps,
                model_train_caps=model_train_caps,
            )
            if uid is None:
                break
            u = plan["units"][uid]
            m = unit_model(u)
            try:
                rec = launch(uid, u)
                launched_this_tick += 1
                running_by_model[m] += 1
                if u["kind"] == "train":
                    running_train_by_model[m] += 1
                save(plan)
                print(
                    f"[{utc()}] launch {uid} -> {rec['job']} "
                    f"(active={sum(running_by_model.values())}/{args.concurrency}, "
                    f"by_model={dict(running_by_model)}, mem_avail={avail_gb:.1f}G)",
                    flush=True,
                )
            except Exception as exc:
                u["status"] = "failed"
                u["note"] = f"launch error: {exc}"
                save(plan)
                print(f"[{utc()}] {uid}: launch error {exc}", flush=True)
            free -= 1
            if free > 0 and args.stagger > 0 and not stop["flag"]:
                time.sleep(args.stagger)
        if launched_this_tick == 0:
            save(plan)
        active = [u for u in plan["units"].values() if u["status"] == "running"]
        waiting = [
            uid for uid, u in plan["units"].items()
            if u["status"] == "pending"
            and unit_model(u) not in paused_models
            and (allowed_models is None or unit_model(u) in allowed_models)
            and (not args.only or any(fnmatch.fnmatch(uid, p) for p in args.only))
        ]
        if not active and not any(ready(plan["units"][w], plan) for w in waiting):
            if paused_models:
                print(f"[{utc()}] All active trials settled; paused_models={sorted(paused_models)}. Exiting cleanly.", flush=True)
            else:
                print(f"[{utc()}] nothing running and nothing ready; {len(waiting)} pending blocked. exit.", flush=True)
            break
        time.sleep(args.poll)


def cmd_status(args) -> None:
    plan = load()
    rows = Counter()
    totals = Counter()
    for u in plan["units"].values():
        m = unit_model(u)
        if args.model and m != args.model:
            continue
        key = (m, u["harness"], u["kind"], u.get("variant") or u.get("method"))
        rows[key + (u["status"],)] += 1
        totals[u["status"]] += 1
    keys = sorted({k[:4] for k in rows})
    print(f"{'model':18s} {'harness':12s} {'kind':6s} {'variant':10s} pending running done failed")
    for k in keys:
        print(f"{k[0]:18s} {k[1]:12s} {k[2]:6s} {k[3]:10s} " + " ".join(
            f"{rows[k + (s,)]:7d}" for s in ("pending", "running", "done", "failed")))
    print(f"{'TOTAL':49s} " + " ".join(f"{totals[s]:7d}" for s in ("pending", "running", "done", "failed")))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pm = sub.add_parser("plan-matrix", help="Populate full Row 13 + Row 14 GDPEvo Essential matrix")
    pm.add_argument("--include-gpt", action="store_true", help="Also plan Row 13 gpt-6.2-sol units")
    pm.add_argument("--include-published", action="store_true", help="Also plan already-published penguin x deepseek-flash")
    pp = sub.add_parser("plan")
    pp.add_argument("--model", nargs="+", default=["deepseek-flash"])
    pp.add_argument("--harness", nargs="+", default=list(HARNESSES))
    pp.add_argument("--scenario", nargs="+", default=SCENARIOS)
    pp.add_argument("--variant", nargs="+", default=["baseline", "skillopt", "skilladam"])
    pr = sub.add_parser("run")
    pr.add_argument("--concurrency", type=int, default=48)
    pr.add_argument("--max-train", type=int, default=10)
    pr.add_argument("--max-per-model", type=int, default=32, help="Default per-model concurrency cap")
    pr.add_argument("--model-caps", nargs="*", default=[], help="Per-model overrides, e.g. gpt-6.2-sol=8 deepseek-flash=42")
    pr.add_argument("--model-train-caps", nargs="*", default=[], help="Per-model train caps, e.g. gpt-6.2-sol=2")
    pr.add_argument("--models", nargs="*", default=None, help="Restrict scheduling to these models (default: all)")
    pr.add_argument("--stagger", type=float, default=2.5, help="Seconds between consecutive container launches")
    pr.add_argument("--min-free-gb", type=float, default=8.0, help="Pause new launches if Linux MemAvailable < threshold (GiB)")
    pr.add_argument("--max-load", type=float, default=28.0, help="Pause new launches momentarily if 1m load average > threshold")
    pr.add_argument("--poll", type=float, default=15)
    pr.add_argument("--only", nargs="*", default=[])
    ps = sub.add_parser("status")
    ps.add_argument("--model", default=None)
    args = p.parse_args()
    {"plan-matrix": cmd_plan_matrix, "plan": cmd_plan, "run": cmd_run, "status": cmd_status}[args.cmd](args)


if __name__ == "__main__":
    main()
