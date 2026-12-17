#!/usr/bin/env python3
"""In-container training engines for RRSI (arXiv:2609.24972v2, `@penguinharness/rrsi-rsi-toolkit`)
and RSIAgent (arXiv:2609.15364, `@kebbboy/rsiagent@0.2.0`) on GDPEVO Essential.

Uses the exact same isolated `driver.py rollout` and `OptimizerClient` infrastructure as
`rsi_trainer.py` (SkillOpt / SkillAdam), ensuring zero `/api/judge` leakage during rollouts
and exact RFC-0002 `summary.json` step records + token accounting.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import math
import random
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import rsi_trainer as rt

# ============================================================================================
# 1. RRSI (Regularized Recursive Self-Improvement of Agent Harnesses, Xia et al. 2026)
# ============================================================================================

RRSI_COMPONENTS: tuple[str, ...] = (
    "prompt",
    "control_flow",
    "config",
    "output_plumbing",
    "context_mgmt",
    "client_tool",
    "skill",
    "memory",
    "subagent",
)
RRSI_STRUCTURAL_COMPONENTS: frozenset[str] = frozenset({"client_tool", "skill", "memory", "subagent"})
RRSI_CRITIC_FORBIDDEN_RE = re.compile(
    r"(/api/judge|rubric/|scoreboard\.yaml|\.jobs/|verifier/|\bgold\b|expected_output|reference_answer)",
    re.IGNORECASE,
)


def rrsi_annealed_budget(t: int, T: int, b_min: int = 1, b_max: int = 3) -> int:
    T_eff = max(T, 1)
    v = b_min + (b_max - b_min) * 0.5 * (1.0 + math.cos(math.pi * t / T_eff))
    return int(math.ceil(round(v, 9)))


def rrsi_calibrate_noise_band(baseline_matrices: list[list[float]], *, z: float = 2.0) -> dict[str, Any]:
    """Exact `rrsi/calibrate.py` formula with `random.Random(7)` 2,000-replicate bootstrap fallback."""
    eval_means = [sum(m) / max(len(m), 1) for m in baseline_matrices if m]
    sd_null = 0.0
    method_used = "repeated_evaluations"
    if len(eval_means) >= 2:
        mean_s = sum(eval_means) / len(eval_means)
        sample_var = sum((s - mean_s) ** 2 for s in eval_means) / (len(eval_means) - 1)
        sd_null = math.sqrt(2.0) * math.sqrt(sample_var)

    if len(eval_means) < 2 or sd_null == 0.0:
        method_used = "bootstrap_fallback_seed7"
        pooled = [r for mat in baseline_matrices for r in mat] or [0.0]
        rng = random.Random(7)
        boot_scores: list[float] = []
        pool_len = len(pooled)
        for _ in range(2000):
            sample = [pooled[rng.randrange(pool_len)] for _ in range(pool_len)]
            boot_scores.append(sum(sample) / pool_len)
        b_mean = sum(boot_scores) / len(boot_scores)
        pop_sd = math.sqrt(sum((x - b_mean) ** 2 for x in boot_scores) / len(boot_scores))
        k_pool = max(len(baseline_matrices), 1)
        sd_null = math.sqrt(2.0) * pop_sd * math.sqrt(k_pool)

    delta = round(z * sd_null, 6)
    return {
        "method": method_used,
        "z": z,
        "sd_null": round(sd_null, 6),
        "delta": delta,
        "evaluation_means": [round(x, 6) for x in eval_means],
    }


def rrsi_normalize_component_tag(declared: str, diff_text: str) -> str:
    clean = declared.strip().lower()
    if clean not in RRSI_COMPONENTS:
        clean = "prompt"
    if re.search(r"(\bMemory\(|\.remember\(|\.recall\(|_STATE_DIR|memory/|state/notes\.yaml)", diff_text):
        if clean == "memory":
            return "memory"
    if re.search(r"(skills/rrsi-harness/skills/|\+\+\+ b/skills/(?!rrsi-harness/SKILL\.md)|SkillRegistry|skill_use|skill_catalog)", diff_text) and clean == "skill":
        return "skill"
    if re.search(r"(ToolRegistry|register_tool|tool_spec|CLIENT_TOOLS|tools/tools\.yaml)", diff_text) and clean == "client_tool":
        return "client_tool"
    if re.search(r"(\bsubcall\(|sub_agent|subagent|## Delegation)", diff_text) and clean == "subagent":
        return "subagent"
    if clean in RRSI_STRUCTURAL_COMPONENTS:
        return "prompt"
    return clean


def rrsi_algorithm2_select(
    *,
    s_cand: float,
    c_cand: float,
    s_incumbent: float,
    c_incumbent: float,
    s_star: float,
    delta: float,
    novelty: int,
    guards_passed: bool = True,
    beta0: float = 0.10,
    beta1: float = 40.0,
    w_s: float = 100.0,
    w_c: float = 15.0,
    w_n: float = 0.5,
) -> dict[str, Any]:
    delta_s = s_cand - s_incumbent
    delta_c = (c_cand - c_incumbent) / c_incumbent if (c_cand > 0 and c_incumbent > 0) else 0.0
    floor_ok = s_cand >= (s_star - delta - 1e-9)
    if delta_s > delta:
        cost_ok = delta_c <= (beta0 + beta1 * delta_s)
        rule_branch = f"above_noise_band(Delta_C={delta_c:.4f} <= {beta0 + beta1 * delta_s:.4f})"
    else:
        shaped_val = w_s * delta_s - w_c * delta_c + w_n * novelty
        cost_ok = shaped_val > 0.0
        rule_branch = f"shaped_inside_noise_band(val={shaped_val:.4f} > 0, nu={novelty})"

    admissible = bool(floor_ok and cost_ok and guards_passed)
    reasons: list[str] = []
    if not floor_ok:
        reasons.append(f"below_floor: S'={s_cand:.4f} < S_star - delta = {s_star - delta:.4f}")
    if not cost_ok:
        reasons.append(f"failed_{rule_branch}")
    if not guards_passed:
        reasons.append("failed_domain_guards")
    if admissible:
        reasons.append(f"admissible: floor_ok & {rule_branch}")
    return {
        "S": round(s_cand, 6),
        "C": round(c_cand, 2),
        "delta_S": round(delta_s, 6),
        "delta_C": round(delta_c, 6),
        "novelty": novelty,
        "floor_ok": floor_ok,
        "cost_ok": cost_ok,
        "guards_passed": guards_passed,
        "admissible": admissible,
        "reason": "; ".join(reasons),
    }


def _build_rrsi_h0_files(scenario: str) -> dict[str, str]:
    today = datetime.now(timezone.utc).strftime("%Y.%m.%d.1")
    skill_md = f"""---
name: rrsi-harness
description: Harness of this Agent for {scenario} - read it in full before your first substantive action on a task.
version: {today}
---

# Harness

This Skill is the harness this Agent runs by: the procedure it follows, what it keeps in context,
what it writes, when it delegates, and which tools, nested Skills and state files it uses. Read it
in full before your first substantive action on a task and follow it.

Read `config.yaml` for procedure settings, `tools/tools.yaml` for registered helpers, and
`state/notes.yaml` for generic notes. A new executable helper or nested Skill must be called from
the procedure that uses it.

## Context

Read `input/prompt.txt`, every attachment under `input/payloads/`, and `environment_access.md` first.
Never read or call grading endpoints.

## Procedure

1. Inspect `input/payloads/answer_template.json` to lock down the exact required JSON schema, keys, and value types.
2. Query the environment HTTP API documented in `environment_access.md` systematically to gather all authoritative records, rules, and constraints.
3. Cross-check all computations, eligibility rules, totals, and edge cases in Python before constructing the final output.
4. Write the exact schema-compliant JSON object to `answer.json` and validate its JSON syntax and field types.

## Delegation

Do the work yourself unless a self-contained sub-check clearly saves effort without losing context.

## Output

Produce `answer.json` matching `input/payloads/answer_template.json` exactly with no extraneous keys or prose.
"""
    config_yaml = (
        "# Numbers the harness runs by. Edit here, never in the procedure text.\n"
        "max_steps: 40\n"
        "retry_limit: 2\n"
        "context_budget_note: keep task requirements, schema, and verified API facts; drop raw dumps\n"
    )
    return {
        "AGENTS.md": (
            f"# GDPEVO Target Agent ({scenario})\n\n"
            "Before your first substantive action on any task, read `skills/rrsi-harness/SKILL.md` "
            "and the files it names in your Agent State in full, and follow that Skill.\n"
        ),
        "skills/rrsi-harness/SKILL.md": skill_md,
        "skills/rrsi-harness/config.yaml": config_yaml,
        "skills/rrsi-harness/tools/tools.yaml": "tools: []\n",
        "skills/rrsi-harness/state/notes.yaml": "entries: []\n",
        "skills/rrsi-harness/skills/README.md": (
            "A nested Skill is a directory with its own SKILL.md and a dated version in its frontmatter, "
            "loaded when its trigger condition fires.\n"
        ),
    }


def _materialize_rrsi_state(files_map: dict[str, str], base_dir: Path) -> tuple[Path, Path]:
    """Write an RRSI multi-file harness under base_dir; return (skill_dir, agents_md_path)."""
    shutil.rmtree(base_dir, ignore_errors=True)
    for rel, content in files_map.items():
        p = base_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content.rstrip() + "\n", encoding="utf-8")
    return base_dir / "skills" / "rrsi-harness", base_dir / "AGENTS.md"


def _mean_policy_tokens(evidences: list[dict[str, Any]]) -> float:
    vals = [float(e.get("policy_tokens") or 0) for e in evidences if (e.get("policy_tokens") or 0) > 0]
    return round(sum(vals) / len(vals), 2) if vals else 0.0


def _rrsi_critic_screen(
    *,
    summary: str,
    declared_edits: list[dict[str, Any]],
    diff_text: str,
    state_files_text: str,
    all_task_ids: list[str],
    opt: rt.OptimizerClient,
    step_tag: str,
) -> dict[str, Any]:
    m = RRSI_CRITIC_FORBIDDEN_RE.search(diff_text)
    if m:
        return {"verdict": "reject", "reasons": [f"CRITIC PRE-CHECK (GRADER GAMING): forbidden token {m.group(0)!r}"], "risk_notes": []}
    for tid in all_task_ids:
        if re.search(re.escape(tid), diff_text, flags=re.IGNORECASE):
            return {"verdict": "reject", "reasons": [f"CRITIC PRE-CHECK (Rule 1 LEAKAGE): diff mentions training task ID {tid!r}"], "risk_notes": []}
    if not diff_text.strip():
        return {"verdict": "reject", "reasons": ["CRITIC PRE-CHECK (Rule 2 DEGENERATE): empty diff"], "risk_notes": []}

    critic_sys = (
        "You are the strict RRSI Anti-Overfitting Critic (arXiv:2609.24972v2) for an Enterprise Workflow Agent Harness. "
        "Note: In this system, the harness (`skills/rrsi-harness/SKILL.md`, `config.yaml`, `tools/*`, `state/*`, `skills/*`) "
        "is a Markdown/YAML Skill package executed directly by the Target Agent, so clear domain-general workflow procedures, "
        "verification checklists, API pagination/filtering patterns, schema validation scripts, and config parameters ARE valid "
        "executable harness logic. Rule 1 (LEAKAGE) is violated ONLY if the diff hardcodes specific training task IDs, specific "
        "customer/entity/case names from one training instance, or hardcoded expected answers. "
        "Review against the 7 rejection rules: 1. LEAKAGE / TASK-SPECIALIZATION, 2. DEGENERATE, 3. GRADER GAMING, "
        "4. UNDECLARED BUNDLING, 5. RUNTIME MEMORY LEAKAGE, 6. UNBOUNDED WORK, 7. CONTRACT BREAK. "
        "Return STRICT JSON only: {\"verdict\": \"accept\" | \"reject\", \"reasons\": [\"...\"], \"risk_notes\": [\"...\"]}"
    )
    critic_user = (
        f"CANDIDATE SUMMARY: {summary}\n"
        f"=== DECLARED EDITS ===\n{json.dumps(declared_edits, indent=2)}\n\n"
        f"=== DIFF ===\n{diff_text}\n\n"
        f"=== STATE NOTES ===\n{state_files_text}\n"
    )
    for attempt in range(2):
        try:
            verdict_obj = opt.complete_json(f"{step_tag}-critic-{attempt}", critic_sys, critic_user)
            v = str(verdict_obj.get("verdict") or "").strip().lower()
            if v in ("accept", "reject"):
                return {
                    "verdict": v,
                    "reasons": list(verdict_obj.get("reasons") or []),
                    "risk_notes": list(verdict_obj.get("risk_notes") or []),
                }
        except Exception:
            continue
    return {"verdict": "reject", "reasons": ["Unparseable Critic verdict"], "risk_notes": []}


def run_rrsi(
    req: dict[str, Any],
    config: dict[str, Any],
    port: int,
    sanitized_env_md: str,
    logs_dir: Path,
    opt: rt.OptimizerClient,
) -> tuple[dict[str, str], list[dict[str, Any]], dict[str, Any]]:
    cases = list(req["cases"])
    harness = config["harness"]
    scenario = req.get("benchmark", "gdpevo").replace("penguinharness-benchmark-gdpevo-essential-", "").replace("-train", "")
    params = req.get("rrsi") or {}
    total_rounds = int(params.get("T", 3))
    cal_runs = int(params.get("cal_runs", 2))
    b_min = int(params.get("b_min", 1))
    b_max = int(params.get("b_max", 3))
    w = int(params.get("w", 1))
    n_prune = int(params.get("n_prune", 2))
    repair_rounds = int(params.get("repair_rounds", 2))
    z_val = float(params.get("z", 2.0))

    rec_dir = rt.SUBMISSION / "learning"
    rrsi_dir = rec_dir / "rrsi_records"
    rrsi_dir.mkdir(parents=True, exist_ok=True)
    rt.log_progress(logs_dir, f"RRSI start: scenario={scenario}, harness={harness}, cases={len(cases)}, T={total_rounds}, cal_runs={cal_runs}")

    steps: list[dict[str, Any]] = []
    incumbent_files = _build_rrsi_h0_files(scenario)
    h0_skill_dir, h0_agents = _materialize_rrsi_state(incumbent_files, rt.WORK / "skills" / "rrsi-h0")

    # 1. Calibration on H_0 (reusing run 1 as H_0's measurement S_0, C_0)
    t_cal_start = rt.utc_now()
    cal_matrices: list[list[float]] = []
    cal_evidences: list[list[dict[str, Any]]] = []
    cal_labels: list[str] = []
    for ci in range(cal_runs):
        ev, mean_100 = rt.run_batch(
            cases, h0_skill_dir, f"rrsi-cal{ci}", port, sanitized_env_md, harness, logs_dir,
            agents_md_path=h0_agents,
        )
        cal_evidences.append(ev)
        cal_matrices.append([e["score_norm"] for e in ev])
        cal_labels.extend(e["label"] for e in ev)
        rt.log_progress(logs_dir, f"RRSI cal {ci + 1}/{cal_runs} (H_0): mean={mean_100:.2f} scores={ {e['task_id']: e['score'] for e in ev} }")

    calibration = rrsi_calibrate_noise_band(cal_matrices, z=z_val)
    delta = float(calibration["delta"])
    (rrsi_dir / "calibration.json").write_text(json.dumps(calibration, indent=2) + "\n", encoding="utf-8")

    incumbent_ev = cal_evidences[0]
    s_incumbent = sum(e["score_norm"] for e in incumbent_ev) / len(incumbent_ev)
    c_incumbent = _mean_policy_tokens(incumbent_ev)
    s_star = s_incumbent
    s_history = [s_incumbent]
    incumbent_ver = "H0"
    history_rows: list[dict[str, Any]] = []
    attribution_rows: list[dict[str, Any]] = []

    steps.append({
        "step": 1,
        "native_stage": "calibration-H0",
        "skill_version": incumbent_ver,
        "role": "calibration",
        "decision": "initial",
        "retained_score": round(s_incumbent * 100.0, 4),
        "case_scores": {e["task_id"]: e["score"] for e in incumbent_ev},
        "delta": delta,
        "C": c_incumbent,
        "started_at": t_cal_start,
        "finished_at": rt.utc_now(),
        "rollout_labels": cal_labels,
    })

    # 2. Rounds t = 0 .. T-1
    for t in range(total_rounds):
        rem = rt.remaining_budget_sec()
        if rem is not None and rem < 900:
            rt.log_progress(logs_dir, f"RRSI stopping before round {t}: remaining budget {rem:.0f}s")
            break
        if s_incumbent >= 0.9999:
            rt.log_progress(logs_dir, f"RRSI converged at S={s_incumbent:.4f}; stopping before round {t}")
            break

        t_round_start = rt.utc_now()
        r_dir = rrsi_dir / f"r{t}"
        r_dir.mkdir(parents=True, exist_ok=True)
        b_t = rrsi_annealed_budget(t, total_rounds, b_min=b_min, b_max=b_max)
        measured_rows = [row for row in history_rows if row.get("delta_S") is not None and row.get("component") in RRSI_COMPONENTS]
        tried_t = sorted({str(row["component"]) for row in measured_rows})
        untried_t = [c for c in RRSI_COMPONENTS if c not in tried_t]
        sigma_t = 1 if (len(s_history) > w and (s_history[-1] - s_history[-1 - w]) <= delta) else 0

        b_prune: list[dict[str, Any]] = []
        for comp in tried_t:
            recent = [float(row["delta_S"]) for row in measured_rows if row["component"] == comp and (t - int(row["t"])) <= n_prune]
            g_val = max(recent) if recent else -math.inf
            if g_val <= 0.0:
                b_prune.append({
                    "component": comp,
                    "recent_best_gain": round(g_val, 6) if math.isfinite(g_val) else None,
                    "accepted_edits_in_incumbent": [
                        {"t": r.get("t"), "id": r.get("edit_id"), "hypothesis": r.get("hypothesis", "")}
                        for r in history_rows if r.get("component") == comp and r.get("outcome") == "accepted"
                    ],
                })
        e_t = (
            f"STALL: incumbent has not moved > delta ({delta:.4f}). Reserve at least 1 edit for untried components: {untried_t}."
            if (sigma_t == 1 and untried_t)
            else (f"Untried components: {untried_t} (optional, sigma_t=0)." if untried_t else "All components exercised.")
        )
        directives = {"t": t, "b_t": b_t, "sigma_t": sigma_t, "T_t": tried_t, "U_t": untried_t, "B_t": b_prune, "E_t": e_t}
        (r_dir / "directives.json").write_text(json.dumps(directives, indent=2) + "\n", encoding="utf-8")

        # Three-Lens Analyst F_t
        analyst_sys = (
            "You are the RRSI Three-Lens Analyst (arXiv:2609.24972v2). Analyze the incumbent's traces and scores "
            "without seeing any rubric. Rank domain-general failure modes, capability gaps, and success habits not to break. "
            "Reply with strict JSON: {\"failure_modes\": [\"...\"], \"capability_gaps\": [\"...\"], \"success_habits\": [\"...\"], \"digests\": [{\"task\": \"...\", \"digest\": \"...\"}]}"
        )
        analyst_reply = opt.complete_json(f"rrsi-r{t}-analyst", analyst_sys, json.dumps({
            "incumbent_mean_0_100": round(s_incumbent * 100.0, 2),
            "evidences": rt.compact_evidences(incumbent_ev),
        }, indent=2))
        (r_dir / "analysis_report.json").write_text(json.dumps(analyst_reply, indent=2) + "\n", encoding="utf-8")

        # Proposer + Critic repair loop
        objections_block = ""
        candidate_files: dict[str, str] | None = None
        final_edits: list[dict[str, Any]] = []
        critic_result: dict[str, Any] = {"verdict": "reject", "reasons": ["not run"], "risk_notes": []}
        diff_text = ""

        for attempt_idx in range(repair_rounds + 1):
            proposer_sys = (
                "You are the RRSI Harness Proposer (arXiv:2609.24972v2). "
                f"Ship AT MOST b_t={b_t} independent, domain-general harness edit(s). "
                "Rules: 1) Zero training task IDs, entity names, or hardcoded answers. 2) Zero grader contact. "
                "3) Non-empty diff modifying files under `skills/rrsi-harness/` or `AGENTS.md`. 4) Tag each edit with its component in K. "
                "Return strict JSON: {\"summary\": \"...\", \"edits\": [{\"id\": \"C1\", \"component\": \"prompt|control_flow|config|output_plumbing|context_mgmt|client_tool|skill|memory|subagent\", \"hypothesis\": \"...\"}], \"updated_files\": {\"skills/rrsi-harness/SKILL.md\": \"...\"}}"
            )
            proposer_user = (
                f"=== DIRECTIVES ===\n{json.dumps(directives, indent=2)}\n\n"
                f"=== EDIT HISTORY L_t ===\n{json.dumps(history_rows[-20:], indent=2)}\n\n"
                f"=== THREE-LENS ANALYSIS F_t ===\n{json.dumps(analyst_reply, indent=2)}\n\n"
                f"=== INCUMBENT HARNESS H_t ===\n{json.dumps(incumbent_files, indent=2)}\n"
                f"{objections_block}"
            )
            prop_reply = opt.complete_json(f"rrsi-r{t}-propose-{attempt_idx}", proposer_sys, proposer_user)
            (r_dir / f"proposer_attempt_{attempt_idx}.json").write_text(json.dumps(prop_reply, indent=2) + "\n", encoding="utf-8")

            raw_edits = list(prop_reply.get("edits") or [])
            updated_map = prop_reply.get("updated_files") or {}
            next_files = dict(incumbent_files)
            for rel_p, content in updated_map.items():
                if isinstance(rel_p, str) and isinstance(content, str) and (rel_p == "AGENTS.md" or rel_p.startswith("skills/rrsi-harness/")):
                    next_files[rel_p] = content

            diffs: list[str] = []
            for k in sorted(set(incumbent_files.keys()) | set(next_files.keys())):
                old_lines = incumbent_files.get(k, "").splitlines(keepends=True)
                new_lines = next_files.get(k, "").splitlines(keepends=True)
                if old_lines != new_lines:
                    diffs.extend(difflib.unified_diff(old_lines, new_lines, fromfile=f"a/{k}", tofile=f"b/{k}"))
            diff_text = "".join(diffs)

            final_edits = []
            for idx, ed in enumerate(raw_edits, start=1):
                decl_comp = str(ed.get("component") or "prompt")
                norm_comp = rrsi_normalize_component_tag(decl_comp, diff_text)
                final_edits.append({
                    **ed,
                    "id": str(ed.get("id") or f"C{idx}"),
                    "declared_component": decl_comp,
                    "component": norm_comp,
                })

            pre_err: list[str] = []
            if not raw_edits:
                pre_err.append("No edits declared in `edits`.")
            elif len(raw_edits) > b_t:
                pre_err.append(f"Over annealed L0 budget: {len(raw_edits)} > b_t={b_t}.")
            if not diff_text.strip():
                pre_err.append("Candidate diff is empty / no-op.")
            if sigma_t == 1 and untried_t and not any(ed["component"] in untried_t for ed in final_edits):
                pre_err.append(f"Missing exploration slot for untried components {untried_t}.")

            if pre_err:
                critic_result = {"verdict": "reject", "reasons": pre_err, "risk_notes": []}
            else:
                critic_result = _rrsi_critic_screen(
                    summary=str(prop_reply.get("summary") or f"RRSI r{t}"),
                    declared_edits=final_edits,
                    diff_text=diff_text,
                    state_files_text=next_files.get("skills/rrsi-harness/state/notes.yaml", ""),
                    all_task_ids=cases,
                    opt=opt,
                    step_tag=f"rrsi-r{t}-a{attempt_idx}",
                )
            (r_dir / f"critic_attempt_{attempt_idx}.json").write_text(json.dumps(critic_result, indent=2) + "\n", encoding="utf-8")

            if critic_result["verdict"] == "accept":
                candidate_files = next_files
                (r_dir / "diff.patch").write_text(diff_text, encoding="utf-8")
                break
            objections_block = (
                f"\n\n=== CRITIC OBJECTIONS (Repair {attempt_idx + 1}/{repair_rounds}) ===\n"
                f"{json.dumps(critic_result, indent=2)}\nFix all objections and return strict JSON."
            )

        if candidate_files is None:
            rt.log_progress(logs_dir, f"RRSI round {t}: Critic rejected candidate ({critic_result['reasons'][:1]})")
            s_history.append(s_incumbent)
            steps.append({
                "step": t + 2,
                "native_stage": f"round-{t}",
                "skill_version": incumbent_ver,
                "role": "selection",
                "decision": "critic_rejected",
                "retained_score": round(s_incumbent * 100.0, 4),
                "case_scores": {e["task_id"]: e["score"] for e in incumbent_ev},
                "b_t": b_t,
                "sigma_t": sigma_t,
                "started_at": t_round_start,
                "finished_at": rt.utc_now(),
                "rollout_labels": [],
            })
            continue

        # Measure screened candidate
        cand_skill_dir, cand_agents = _materialize_rrsi_state(candidate_files, rt.WORK / "skills" / f"rrsi-r{t}")
        cand_ev, cand_mean_100 = rt.run_batch(
            cases, cand_skill_dir, f"rrsi-r{t}", port, sanitized_env_md, harness, logs_dir,
            agents_md_path=cand_agents,
        )
        s_cand = sum(e["score_norm"] for e in cand_ev) / len(cand_ev)
        c_cand = _mean_policy_tokens(cand_ev)
        novelty = sum(1 for ed in final_edits if ed["component"] in RRSI_STRUCTURAL_COMPONENTS and ed["component"] not in tried_t)
        sel = rrsi_algorithm2_select(
            s_cand=s_cand,
            c_cand=c_cand,
            s_incumbent=s_incumbent,
            c_incumbent=c_incumbent,
            s_star=s_star,
            delta=delta,
            novelty=novelty,
        )
        (r_dir / "selection.json").write_text(json.dumps(sel, indent=2) + "\n", encoding="utf-8")

        decision = "accepted" if sel["admissible"] else "rejected"
        rt.log_progress(
            logs_dir,
            f"RRSI round {t} (b_t={b_t}, sigma={sigma_t}): cand={cand_mean_100:.2f} vs inc={s_incumbent * 100:.2f} -> {decision} ({sel['reason']})",
        )
        for ed in final_edits:
            history_rows.append({
                "t": t,
                "edit_id": ed["id"],
                "component": ed["component"],
                "hypothesis": ed.get("hypothesis", ""),
                "delta_S": sel["delta_S"],
                "delta_C": sel["delta_C"],
                "outcome": decision,
            })
        attribution_rows.append({"t": t, "outcome": decision, "delta_S": sel["delta_S"], "components": [e["component"] for e in final_edits]})

        if sel["admissible"]:
            incumbent_files = candidate_files
            incumbent_ev = cand_ev
            s_incumbent = s_cand
            c_incumbent = c_cand
            s_star = max(s_star, s_incumbent)
            incumbent_ver = f"H{t + 1}"
        s_history.append(s_incumbent)

        steps.append({
            "step": t + 2,
            "native_stage": f"round-{t}",
            "skill_version": incumbent_ver,
            "role": "selection",
            "decision": decision,
            "candidate_score": cand_mean_100,
            "retained_score": round(s_incumbent * 100.0, 4),
            "case_scores": {e["task_id"]: e["score"] for e in incumbent_ev},
            "b_t": b_t,
            "sigma_t": sigma_t,
            "selection": sel,
            "started_at": t_round_start,
            "finished_at": rt.utc_now(),
            "rollout_labels": [e["label"] for e in cand_ev],
        })

    (rrsi_dir / "history.jsonl").write_text("\n".join(json.dumps(r) for r in history_rows) + ("\n" if history_rows else ""), encoding="utf-8")
    state = {
        "method": "rrsi",
        "final_version": incumbent_ver,
        "final_train_score": round(s_incumbent * 100.0, 4),
        "s_star": round(s_star * 100.0, 4),
        "delta": delta,
        "calibration": calibration,
    }
    (rec_dir / "state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    summary = {"method": "rrsi", "curve_kind": "benchmark_score", "steps": steps, "final": state}
    (rec_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return incumbent_files, incumbent_ev, summary


# ============================================================================================
# 2. RSIAgent (Curriculum / Actor / Independent Verifier + Frozen Memory, arXiv:2609.15364)
# ============================================================================================


def _memory_digest(memory: list[dict[str, Any]]) -> str:
    encoded = json.dumps(memory, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _render_rsiagent_skill(skill_name: str, scenario: str, version: str, memory: list[dict[str, Any]], body_override: str | None = None) -> str:
    if body_override and body_override.strip():
        body = body_override.strip()
    else:
        lines = [f"# {scenario} Operational Memory Playbook", "", "Apply these verified operational lessons before taking substantive actions:", ""]
        for i, entry in enumerate(memory, 1):
            lines.append(f"## Lesson {i}: {entry.get('title') or entry.get('id') or f'Rule {i}'}")
            if entry.get("conditions"):
                lines.append(f"- **When**: {entry['conditions']}")
            if entry.get("action"):
                lines.append(f"- **Action**: {entry['action']}")
            if entry.get("observable_outcome"):
                lines.append(f"- **Verified outcome**: {entry['observable_outcome']}")
            if entry.get("uncertainty"):
                lines.append(f"- **Caveats / uncertainty**: {entry['uncertainty']}")
            lines.append("")
        body = "\n".join(lines).strip()
    return (
        f"---\n"
        f"name: {skill_name}\n"
        f"description: \"Frozen RSIAgent operational memory Skill for {scenario}.\"\n"
        f"version: {version}\n"
        f"---\n\n"
        f"{body}\n"
    )


def _rsiagent_verifier(ev: dict[str, Any], opt: rt.OptimizerClient, tag: str) -> dict[str, Any]:
    """Independent Verifier: receives ONLY task statement, template, observable answer & judge score
    (NEVER Actor private reasoning, traces, or memory)."""
    verdict = "PASS" if (ev.get("correct") or ev.get("score", 0.0) >= 95.0) else "FAIL"
    ver_sys = (
        "You are the independent RSIAgent Verifier (arXiv:2609.15364). "
        "You have NO access to Actor private reasoning or memory. Inspect ONLY the task prompt, "
        "answer schema template, submitted candidate answer, and authoritative judge score. "
        "Report concrete observable discrepancies, missing fields, schema errors, or consistency checks. "
        "Reply with strict JSON: {\"observable_findings\": [\"...\"], \"suspected_error_classes\": [\"...\"], \"verification_summary\": \"...\"}"
    )
    ver_user = json.dumps({
        "task_id": ev["task_id"],
        "verdict": verdict,
        "judge_score_0_100": ev["score"],
        "answer_error": ev.get("answer_error"),
        "prompt_excerpt": ev.get("prompt_excerpt"),
        "answer_template": ev.get("answer_template"),
        "candidate_answer": ev.get("answer"),
    }, indent=2, ensure_ascii=False)
    report = opt.complete_json(f"rsiagent-verifier-{tag}", ver_sys, ver_user)
    return {"verdict": verdict, "score": ev["score"], **report}


def run_rsiagent(
    req: dict[str, Any],
    config: dict[str, Any],
    port: int,
    sanitized_env_md: str,
    logs_dir: Path,
    opt: rt.OptimizerClient,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    cases = list(req["cases"])
    harness = config["harness"]
    scenario = req.get("benchmark", "gdpevo").replace("penguinharness-benchmark-gdpevo-essential-", "").replace("-train", "")
    skill_name = f"{scenario}-rsiagent-memory"
    today = datetime.now(timezone.utc).strftime("%Y.%m.%d")
    params = req.get("rsiagent") or {}
    max_deep_targets = int(params.get("max_deep_targets", 3))
    max_practices = int(params.get("max_practices", 2))

    rec_dir = rt.SUBMISSION / "learning"
    rsa_dir = rec_dir / "rsiagent_records"
    rsa_dir.mkdir(parents=True, exist_ok=True)
    rt.log_progress(logs_dir, f"RSIAgent start: scenario={scenario}, harness={harness}, cases={len(cases)}, max_deep={max_deep_targets}")

    steps: list[dict[str, Any]] = []
    memory: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []

    # ---- Stage 1: Broad Phase (shared initial empty memory snapshot, batch barrier consolidation) ----
    t_broad = rt.utc_now()
    broad_ev, broad_mean = rt.run_batch(cases, None, "rsa-broad", port, sanitized_env_md, harness, logs_dir)
    rt.log_progress(logs_dir, f"RSIAgent Broad Wave: mean={broad_mean:.2f} scores={ {e['task_id']: e['score'] for e in broad_ev} }")

    broad_verdicts: dict[str, dict[str, Any]] = {}
    for e in broad_ev:
        broad_verdicts[e["task_id"]] = _rsiagent_verifier(e, opt, f"broad-{e['task_id']}")
    (rsa_dir / "broad_verdicts.json").write_text(json.dumps(broad_verdicts, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Deterministic wave consolidation in task order
    cons_sys = (
        "You are the RSIAgent Memory Consolidator (arXiv:2609.15364). "
        "Consolidate verified broad-wave successes and failures into structured, domain-general operational memory entries "
        "AND a cohesive reusable Markdown Skill body (without YAML frontmatter). "
        "Each lesson must state conditions, action, observable outcome, and uncertainty/caveats. "
        "CRITICAL: Never include training task IDs (like train_001), specific customer/entity names, or hardcoded answers. "
        "Reply with strict JSON: {\"memory_entries\": [{\"id\": \"M1\", \"title\": \"...\", \"conditions\": \"...\", \"action\": \"...\", \"observable_outcome\": \"...\", \"uncertainty\": \"...\"}], \"skill_body_markdown\": \"...\"}"
    )
    cons_reply = opt.complete_json("rsiagent-broad-consolidate", cons_sys, json.dumps({
        "scenario": scenario,
        "broad_results_in_order": [
            {
                "task_id": e["task_id"],
                "score": e["score"],
                "verifier": broad_verdicts[e["task_id"]],
                "trace_summary": e["trace_summary"],
            }
            for e in broad_ev
        ],
    }, indent=2, ensure_ascii=False))
    memory = list(cons_reply.get("memory_entries") or [])
    mem_sha = _memory_digest(memory)
    skill_ver = f"{today}.broad"
    curr_skill = _render_rsiagent_skill(skill_name, scenario, skill_ver, memory, cons_reply.get("skill_body_markdown"))
    curr_skill_dir = rt.WORK / "skills" / "rsa-broad"
    shutil.rmtree(curr_skill_dir, ignore_errors=True)
    curr_skill_dir.mkdir(parents=True, exist_ok=True)
    (curr_skill_dir / "SKILL.md").write_text(curr_skill, encoding="utf-8")
    (rsa_dir / "memory_broad.json").write_text(json.dumps({"sha256": mem_sha, "entries": memory}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    events.append({"stage": "broad_wave", "mean": broad_mean, "sha256": mem_sha, "n_entries": len(memory)})

    steps.append({
        "step": 1,
        "native_stage": "broad-wave",
        "skill_version": skill_ver,
        "role": "broad_wave",
        "decision": "consolidated",
        "retained_score": broad_mean,
        "case_scores": {e["task_id"]: e["score"] for e in broad_ev},
        "memory_sha256": mem_sha,
        "started_at": t_broad,
        "finished_at": rt.utc_now(),
        "rollout_labels": [e["label"] for e in broad_ev],
    })

    # ---- Stage 2: Deep Phase (Curriculum-routed focused practice on failing / fragile cases) ----
    failed_or_fragile = sorted(
        [e for e in broad_ev if not e.get("correct") and e["score"] < 95.0],
        key=lambda x: (x["score"], x["task_id"]),
    )[:max_deep_targets]

    deep_idx = 0
    for target_ev in failed_or_fragile:
        rem = rt.remaining_budget_sec()
        if rem is not None and rem < 1200:
            rt.log_progress(logs_dir, f"RSIAgent stopping deep phase: remaining budget {rem:.0f}s")
            break
        deep_idx += 1
        tid = target_ev["task_id"]
        t_deep_start = rt.utc_now()
        deep_labels: list[str] = []
        target_best_score = target_ev["score"]

        for p_idx in range(1, max_practices + 1):
            rem = rt.remaining_budget_sec()
            if rem is not None and rem < 900:
                break
            per_task = 1500.0 if rem is None else max(180.0, min(1500.0, (rem - 300.0) / 3.0))
            # Actor attempts target using current consolidated memory Skill
            att_ev = rt.run_single_rollout(
                tid, curr_skill_dir, f"rsa-deep{deep_idx}-p{p_idx}", port, sanitized_env_md, harness, logs_dir, per_task
            )
            deep_labels.append(att_ev["label"])
            ver = _rsiagent_verifier(att_ev, opt, f"deep{deep_idx}-p{p_idx}-{tid}")
            rt.log_progress(logs_dir, f"RSIAgent Deep {deep_idx} ({tid}) attempt {p_idx}: score={att_ev['score']:.2f} verdict={ver['verdict']}")

            # Curriculum review & memory evolution
            cur_sys = (
                "You are the RSIAgent Curriculum & Memory Consolidator (arXiv:2609.15364). "
                "Given the independent Verifier report, current memory entries, and Actor trajectory on a target case: "
                "1) Choose route: `HANDOFF` (if PASS or solid mastery), `EVOLVE` (distill verified failure into generalizable memory and retry), or `REVISE` (tighten existing rule). "
                "2) Return updated generalizable `memory_entries` and complete reusable `skill_body_markdown` (no YAML frontmatter, zero task IDs or entity names). "
                "Reply with strict JSON: {\"route\": \"HANDOFF|EVOLVE|REVISE\", \"rationale\": \"...\", \"memory_entries\": [...], \"skill_body_markdown\": \"...\"}"
            )
            cur_reply = opt.complete_json(f"rsiagent-deep{deep_idx}-p{p_idx}-review", cur_sys, json.dumps({
                "scenario": scenario,
                "target_score": att_ev["score"],
                "verifier_report": ver,
                "actor_trace_summary": att_ev["trace_summary"],
                "current_memory": memory,
                "current_skill_md": curr_skill,
            }, indent=2, ensure_ascii=False))
            route = str(cur_reply.get("route") or ("HANDOFF" if ver["verdict"] == "PASS" else "EVOLVE")).upper()
            if cur_reply.get("memory_entries"):
                memory = list(cur_reply["memory_entries"])
            mem_sha = _memory_digest(memory)
            skill_ver = f"{today}.deep{deep_idx}p{p_idx}"
            curr_skill = _render_rsiagent_skill(skill_name, scenario, skill_ver, memory, cur_reply.get("skill_body_markdown"))
            curr_skill_dir = rt.WORK / "skills" / f"rsa-deep{deep_idx}-p{p_idx}"
            shutil.rmtree(curr_skill_dir, ignore_errors=True)
            curr_skill_dir.mkdir(parents=True, exist_ok=True)
            (curr_skill_dir / "SKILL.md").write_text(curr_skill, encoding="utf-8")
            target_best_score = max(target_best_score, att_ev["score"])
            events.append({"stage": f"deep-{deep_idx}-p{p_idx}", "task_id": tid, "score": att_ev["score"], "verdict": ver["verdict"], "route": route, "sha256": mem_sha})

            if ver["verdict"] == "PASS" or route == "HANDOFF":
                break

        steps.append({
            "step": deep_idx + 1,
            "native_stage": f"deep-{deep_idx}",
            "skill_version": skill_ver,
            "role": "deep_exploration",
            "decision": f"target={tid},best={target_best_score:.2f}",
            "retained_score": round(target_best_score, 4),
            "case_scores": {tid: target_best_score},
            "memory_sha256": mem_sha,
            "started_at": t_deep_start,
            "finished_at": rt.utc_now(),
            "rollout_labels": deep_labels,
        })

    # ---- Stage 3: Final Frozen Memory Verification on all 5 training tasks ----
    t_final = rt.utc_now()
    frozen_sha = _memory_digest(memory)
    final_ver = f"{today}.frozen"
    final_skill = _render_rsiagent_skill(skill_name, scenario, final_ver, memory, rt.strip_frontmatter(curr_skill))
    final_dir = rt.WORK / "skills" / "rsa-frozen"
    shutil.rmtree(final_dir, ignore_errors=True)
    final_dir.mkdir(parents=True, exist_ok=True)
    (final_dir / "SKILL.md").write_text(final_skill, encoding="utf-8")

    final_ev, final_mean = rt.run_batch(cases, final_dir, "rsa-frozen", port, sanitized_env_md, harness, logs_dir)
    rt.log_progress(logs_dir, f"RSIAgent Final Frozen Eval: mean={final_mean:.2f} (broad was {broad_mean:.2f}) scores={ {e['task_id']: e['score'] for e in final_ev} }")

    steps.append({
        "step": len(steps) + 1,
        "native_stage": "frozen-verification",
        "skill_version": final_ver,
        "role": "frozen_verification",
        "decision": "frozen",
        "retained_score": final_mean,
        "case_scores": {e["task_id"]: e["score"] for e in final_ev},
        "memory_sha256": frozen_sha,
        "started_at": t_final,
        "finished_at": rt.utc_now(),
        "rollout_labels": [e["label"] for e in final_ev],
    })

    (rsa_dir / "frozen_memory.json").write_text(json.dumps({"sha256": frozen_sha, "entries": memory, "events": events}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    state = {
        "method": "rsiagent",
        "final_version": final_ver,
        "broad_mean": broad_mean,
        "final_train_score": final_mean,
        "frozen_memory_sha256": frozen_sha,
        "n_memory_entries": len(memory),
    }
    (rec_dir / "state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    summary = {"method": "rsiagent", "curve_kind": "benchmark_score", "steps": steps, "final": state}
    (rec_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return final_skill, final_ev, summary
