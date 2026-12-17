#!/usr/bin/env python3
"""Build Agent States for the GDPEVO Essential RSI benchmark (Row 13 + Row 14).

    make_states.py base                                            -> states/test-base
    make_states.py train <method> <harness> <scenario> [model_id]  -> states/train/...
    make_states.py final <skill-dir> <out>                         -> test State with frozen Skill

Supports:
  harnesses: claude-code, pi, dsh, codex, penguin
  methods:   skillopt, skilladam, rrsi, rsiagent
  models:    deepseek-flash (default), gemini-4-hydrogen, gpt-6.2-sol
"""

from __future__ import annotations

import hashlib
import os
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

EXP = Path(os.environ.get("RSI_EXP_DIR", "/data/plugin-harness/rsi-exp"))
STATES = Path(os.environ.get("RSI_STATES_DIR", str(EXP / "states")))
DATA = Path(os.environ.get("GDPEVO_DATA_DIR", "/data/plugin-harness/gdpevo-essential"))
TOOLKITS = Path(os.environ.get("RSI_PLATFORM_DIR", "/data/plugin-harness/penguin-harness-rsi-platform")) / "plugins"
RSIAGENT_REPO = Path(os.environ.get("RSIAGENT_REPO_DIR", "/data/plugin-harness/rsiagent-rsi-toolkit"))

SCENARIOS = [
    "court-clerk-operations", "coverage-review", "engineering-portfolio-analytics",
    "financial-control", "portfolio-management", "service-ticket-resolution",
]
HARNESS_NAMES = {
    "claude-code": "Claude Code",
    "pi": "Pi",
    "dsh": "DeepSeek Harness (DSH)",
    "codex": "Codex",
    "penguin": "PenguinHarness",
}
MODEL_INFO = {
    "deepseek-flash": ("deepseek/deepseek-flash (DeepSeek-V4.1-Flash-1017)", "max"),
    "gemini-4-hydrogen": ("google/gemini-4-hydrogen (Gemini-4-Hydrogen)", "xhigh"),
    "gpt-6.2-sol": ("openai/gpt-6.2-sol (GPT-6.2-Sol)", "xhigh"),
}
TRAIN_BUDGET_SEC = 21600
TEST_READER = (
    "Complete the supplied benchmark task. If a learned task-solving Skill is\n"
    "installed in your Agent State, read its SKILL.md and relevant supporting\n"
    "files before substantive task actions, and apply it to this task.\n"
)


def git_head(path: Path) -> str:
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def toolkit_version(method: str) -> dict:
    if method == "rsiagent":
        pkg = json.loads((RSIAGENT_REPO / "package.json").read_text())
        return {
            "package": pkg.get("name", "@kebbboy/rsiagent"),
            "version": pkg.get("version", "0.2.0"),
            "source": "https://github.com/Prism-Shadow/penguin-harness-plugins/pull/20",
            "source_commit": git_head(RSIAGENT_REPO),
        }
    pkg = json.loads((TOOLKITS / f"{method}-rsi-toolkit" / "package.json").read_text())
    return {
        "package": pkg.get("name"),
        "version": pkg.get("version"),
        "source": "https://github.com/Prism-Shadow/penguin-harness-rsi-platform",
        "source_commit": git_head(TOOLKITS.parent),
    }


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def build_base() -> Path:
    out = STATES / "test-base"
    shutil.rmtree(out, ignore_errors=True)
    write(out / "AGENTS.md", TEST_READER)
    return out


def cosine_budgets(steps: int, l_max: int = 4, l_min: int = 2) -> list[int]:
    if steps <= 1:
        return [l_max]
    return [max(l_min, round(l_min + (l_max - l_min) * (1 + math.cos(math.pi * t / steps)) / 2))
            for t in range(1, steps + 1)]


def training_request(method: str, harness: str, scenario: str, task_meta: dict, model_id: str = "deepseek-flash") -> dict:
    train_pkg = f"penguinharness-benchmark-gdpevo-essential-{scenario}-train"
    cases = [f"train_{i:03d}" for i in range(1, 6)]
    model_label, thinking = MODEL_INFO.get(model_id, (model_id, "max"))
    common = {
        "experiment": "cross-harness-gdpevo-essential-rsi",
        "method": method,
        "toolkit": toolkit_version(method),
        "benchmark": train_pkg,
        "test_benchmark": f"penguinharness-benchmark-gdpevo-essential-{scenario}-test",
        "dataset_commit": git_head(DATA),
        "training_unit": f"{scenario} ({task_meta.get('task_group')}): all five training tasks in one continuing session and container",
        "cases": cases,
        "target": {
            "harness": HARNESS_NAMES[harness],
            "model": model_label,
            "model_id": model_id,
            "thinking": thinking,
            "tools": "the harness's stock tools",
            "fresh_rollout_command": "rollout --skill <skill-dir|none> --prompt-file <file> --workdir <dir> --label <name>",
        },
        "feedback": "POST http://127.0.0.1:%s/api/judge {task_id, answer} -> normalized score and diagnostics" % task_meta.get("service_port"),
        "score_scale": "judge score in [0, 100]; normalize by /100 for optimizer statistics",
        "time_budget_seconds": TRAIN_BUDGET_SEC,
        "exports": {
            "answers": "/app/submission/answers/train_001.json ... train_005.json",
            "skill": "/app/submission/skill/SKILL.md (+ supporting files in the same folder)",
            "learning_records": "/app/submission/learning/ (summary.json, state.json, per-iteration folders)",
        },
    }
    if method == "skilladam":
        common.update({
            "initialization_cases": cases,
            "batch_rule": "full training set (all five cases) for every observation and candidate evaluation; no sampling",
            "sampling_seed": None,
            "proposal_iterations": 2,
            "optimizer": {"beta2": 0.9, "base_budget": 4, "min_budget": 1, "variance_cap": 0.1,
                          "budget_unit": "unified-diff hunks"},
            "acceptance_rule": "strict improvement of the mean normalized reward over the five training cases; no per-case regression threshold",
        })
    elif method == "skillopt":
        epochs = 4
        common.update({
            "epochs": epochs,
            "rollout_batch_size": 5,
            "reflection_minibatch_size": 8,
            "merge_batch_size": 8,
            "analyst_refinement_passes": 3,
            "fast_update_steps": epochs,
            "edit_budget_schedule": {"kind": "cosine", "L_max": 4, "L_min": 2, "per_step": cosine_budgets(epochs)},
            "selection_source": "train_all",
            "selection_task_ids": cases,
            "selection_metric": "mean judge score over the selection tasks (normalized /100)",
            "slow_comparison_task_ids": cases,
            "optimizer_model": f"same as Target ({model_label}, thinking {thinking})",
            "acceptance_rule": "strict improvement of the aggregate selection score; ties keep the current Skill",
            "sampling_seed": None,
        })
    elif method == "rrsi":
        common.update({
            "rrsi": {
                "T": 3,
                "cal_runs": 2,
                "k": 1,
                "m": 1,
                "b_min": 1,
                "b_max": 3,
                "w": 1,
                "m_draft": 1,
                "z": 2.0,
                "beta0": 0.10,
                "beta1": 40.0,
                "w_s": 100.0,
                "w_c": 15.0,
                "w_n": 0.5,
                "n_prune": 2,
                "repair_rounds": 2,
            },
            "acceptance_rule": "Algorithm 2 noise-adjusted floor (S' >= S* - delta) + token-cost rule + Critic pre-screen",
        })
    elif method == "rsiagent":
        common.update({
            "rsiagent": {
                "max_deep_targets": 3,
                "max_practices": 2,
                "pass_threshold": 95.0,
            },
            "acceptance_rule": "Broad wave batch consolidation + Curriculum-routed Deep exploration + FrozenMemory SHA-256 verification",
        })
    else:
        raise ValueError(f"Unknown method: {method}")
    return common


def build_train(method: str, harness: str, scenario: str, model_id: str = "deepseek-flash") -> Path:
    import tomllib

    task_dir = DATA / f"penguinharness-benchmark-gdpevo-essential-{scenario}-train" / "tasks" / "train_tasks"
    task_meta = tomllib.loads((task_dir / "task.toml").read_text())["metadata"]
    if model_id == "deepseek-flash":
        out = STATES / "train" / f"{method}-{harness}-{scenario}"
    else:
        out = STATES / "train" / f"{model_id}-{method}-{harness}-{scenario}"
    shutil.rmtree(out, ignore_errors=True)
    skill_name = f"{method}-training"
    if method == "rsiagent":
        src = RSIAGENT_REPO / "skills" / "rsiagent" / "SKILL.md"
    else:
        src = TOOLKITS / f"{method}-rsi-toolkit" / "skills" / f"{method}-rsi-toolkit" / "references" / "training.md"
    write(out / "skills" / skill_name / "SKILL.md", src.read_text(encoding="utf-8"))
    write(out / "training-request.json",
          json.dumps(training_request(method, harness, scenario, task_meta, model_id), indent=2) + "\n")
    write(out / "AGENTS.md", (
        f"Training state for {method} on {harness} ({model_id}) / {scenario}.\n"
        "Driven by /opt/rsi-harness/rsi_trainer.py.\n"
    ))
    return out


def digest_dir(path: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(p for p in path.rglob("*") if p.is_file()):
        h.update(str(f.relative_to(path)).encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def build_final(skill_dir: Path, out: Path) -> Path:
    """Test State = test reader (or RRSI evolved AGENTS.md) + frozen copy of exported Skill folder."""
    if not (skill_dir / "SKILL.md").is_file():
        raise SystemExit(f"{skill_dir}/SKILL.md missing")
    text = (skill_dir / "SKILL.md").read_text(encoding="utf-8")
    m = re.search(r"^name:\s*['\"]?([A-Za-z0-9._-]+)", text, re.M)
    name = m.group(1) if m else "learned-skill"
    shutil.rmtree(out, ignore_errors=True)
    evolved_agents = skill_dir.parent / "AGENTS.md"
    if evolved_agents.is_file():
        write(out / "AGENTS.md", evolved_agents.read_text(encoding="utf-8"))
    else:
        write(out / "AGENTS.md", TEST_READER)
    shutil.copytree(skill_dir, out / "skills" / name)
    (out / "skills" / name).chmod(0o755)
    meta = {"skill_name": name, "source": str(skill_dir), "sha256": digest_dir(out / "skills" / name)}
    write(out.parent / f"{out.name}.json", json.dumps(meta, indent=2) + "\n")
    return out


def main(argv: list[str]) -> None:
    if argv[:1] == ["base"]:
        print(build_base())
    elif argv[:1] == ["train"] and len(argv) in (4, 5):
        model_id = argv[4] if len(argv) == 5 else "deepseek-flash"
        print(build_train(argv[1], argv[2], argv[3], model_id))
    elif argv[:1] == ["final"] and len(argv) == 3:
        print(build_final(Path(argv[1]), Path(argv[2])))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
