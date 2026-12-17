#!/usr/bin/env python3
"""Export finished units of results/plan.json as RFC-0002 Evaluation records.

    export_rfc0002.py [--out <penguin-harness-benchmark checkout>] [--date YYYYMMDD] [--traces <dir>]

One experiment per (harness, variant, scenario), as RFC-0002 requires for GDPevo's six
independently trained sub-benchmarks:

    experiments/gdpevo-essential/gdpevo-essential-<scenario>-<variant>-<harness>-deepseek-flash-1017-<date>/
        meta_info.yaml
        train-<k>/{attempt-1.yaml,summary.yaml}     (skillopt / skilladam: learner's step records)
        test/{attempt-1..3.yaml,summary.yaml}

Per-question score = verifier reward x 100; cost = adapter's MMSP list-price cost; duration =
agent_execution.finished_at - started_at; tokens from the adapter (input includes cache hits).
Trials without a reward are kept out of the means and listed under `error_reason`.
Redacted trajectories are copied to --traces (default results/traces/) and referenced by
`trace_filepath` relative to that archive root.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import re
import shutil
import statistics
import subprocess
import tarfile
from datetime import datetime, timezone
from pathlib import Path

EXP = Path("/data/plugin-harness/rsi-exp")
PLAN = EXP / "results" / "plan.json"
PKGS = Path("/data/plugin-harness/penguin-harness-benchmark/packages")
HARNESS_META = {
    "claude-code": {"name": "Claude Code", "token": "claude-code"},
    "pi": {"name": "Pi", "token": "pi"},
    "dsh": {"name": "DeepSeek Harness", "token": "dsh"},
    "codex": {"name": "Codex", "token": "codex"},
    "penguin": {"name": "PenguinHarness", "token": "penguin"},
}
MODEL_META = {
    "deepseek-flash": {"name": "DeepSeek-V4.1-Flash-1017", "token": "deepseek-flash-1017", "thinking": "max", "provider": "penguin-go"},
    "gemini-4-hydrogen": {"name": "Gemini-4-Hydrogen", "token": "gemini-4-hydrogen", "thinking": "xhigh", "provider": "penguin-go"},
    "gpt-6.2-sol": {"name": "GPT-6.2-Sol", "token": "gpt-6.2-sol", "thinking": "max", "provider": "openai"},
}
ALGORITHM = {
    "skillopt": "skillopt-rsi-toolkit",
    "skilladam": "skilladam-rsi-toolkit",
    "rrsi": "rrsi-rsi-toolkit",
    "rsiagent": "rsiagent",
}
REFERENCES = {
    "skillopt": "https://arxiv.org/abs/2605.23904v1",
    "skilladam": "https://arxiv.org/abs/2609.08944v1",
    "rrsi": "https://arxiv.org/abs/2609.24972v2",
    "rsiagent": "https://arxiv.org/abs/2609.15364",
}
SECRET_PATTERNS = [
    re.compile(rb"sk-[A-Za-z0-9_-]{16,}"),
    re.compile(rb"ep_[A-Za-z0-9_-]{16,}"),
    re.compile(rb"mgp_[A-Za-z0-9_-]{16,}"),
    re.compile(rb"eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{10,}"),
]


def iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def zulu(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def yaml_dump(obj, indent: int = 0) -> str:
    """Minimal YAML writer matching the repository's style (no external dependency)."""
    pad = "  " * indent
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (dict, list)) and v:
                out.append(f"{pad}{k}:")
                out.append(yaml_dump(v, indent + 1))
            else:
                out.append(f"{pad}{k}: {scalar(v)}")
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                first = True
                for k, v in item.items():
                    lead = f"{pad}- " if first else f"{pad}  "
                    first = False
                    if isinstance(v, (dict, list)) and v:
                        out.append(f"{lead}{k}:")
                        out.append(yaml_dump(v, indent + 2))
                    else:
                        out.append(f"{lead}{k}: {scalar(v)}")
            else:
                out.append(f"{pad}- {scalar(item)}")
    return "\n".join(out)


def scalar(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        s = f"{v:.4f}".rstrip("0")
        whole, _, frac = s.partition(".")
        return f"{whole}.{frac.ljust(2, '0')}"
    if isinstance(v, int):
        return str(v)
    s = str(v)
    if s == "" or re.search(r"[:#\[\]{},&*!|>'\"%@`]", s) or s.strip() != s or re.fullmatch(r"[\d.eE+-]+|true|false|null", s):
        return "'" + s.replace("'", "''") + "'"
    return s


def case_id(benchmark_id: str, task: str) -> str:
    """Package case id for a native task directory name (e.g. coverage-review-test-001)."""
    num = task.rsplit("-", 1)[-1]
    for p in sorted((PKGS / benchmark_id).glob(f"CASE-{num}-*")):
        return p.name
    return task


def trial_record(trial_dir: Path, benchmark_id: str, task_ids: list[str]) -> dict:
    res = json.loads((trial_dir / "result.json").read_text())
    ar = res.get("agent_result") or {}
    ae = res.get("agent_execution") or {}
    started, finished = iso(ae.get("started_at")), iso(ae.get("finished_at"))
    reward = ((res.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    rec = {
        "source": [{"benchmark_id": benchmark_id, "task_id": t} for t in task_ids],
        "time": zulu(finished or iso(res.get("finished_at")) or datetime.now(timezone.utc)),
        "score": None if reward is None else round(100 * float(reward), 2),
        "cost": round(float(ar.get("cost_usd") or 0.0), 4),
        "duration_ms": round((finished - started).total_seconds() * 1000, 2) if started and finished else 0,
        "n_input_tokens": int(ar.get("n_input_tokens") or 0),
        "n_cache_tokens": int(ar.get("n_cache_tokens") or 0),
        "n_output_tokens": int(ar.get("n_output_tokens") or 0),
    }
    exc = res.get("exception_info") or {}
    meta = ar.get("metadata") or {}
    if reward is None:
        rec["error_reason"] = f"no verifier reward ({exc.get('exception_type') or meta.get('status')})"
    elif meta.get("status") == "timeout":
        rec["error_reason"] = "agent soft timeout reached; graded as left"
    return rec


def archive_trace(trial_dir: Path, traces_root: Path, rel: str) -> str:
    """Tar the redacted agent/ directory (sessions, rollouts, outcome) of one trial."""
    dest = traces_root / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest, "w:gz", compresslevel=3) as tar:
        for f in sorted((trial_dir / "agent").rglob("*")):
            if not f.is_file():
                continue
            data = f.read_bytes()
            for pat in SECRET_PATTERNS:
                data = pat.sub(b"<redacted>", data)
            info = tarfile.TarInfo(str(f.relative_to(trial_dir)))
            info.size = len(data)
            info.mtime = int(f.stat().st_mtime)
            import io

            tar.addfile(info, io.BytesIO(data))
    return rel


def summarize(attempts: list[list[dict]]) -> dict:
    per_attempt = []
    for recs in attempts:
        scored = [r["score"] for r in recs if r["score"] is not None]
        per_attempt.append(sum(scored) / len(scored) if scored else None)
    valid = [s for s in per_attempt if s is not None]
    n = len(attempts)

    def mean_of(key):
        totals = [sum(r[key] for r in recs) for recs in attempts]
        return round(sum(totals) / len(totals), 2) if totals else 0

    last_time = max((r["time"] for recs in attempts for r in recs), default=zulu(datetime.now(timezone.utc)))
    out = {
        "time": last_time,
        "score_mean": round(statistics.mean(valid), 2) if valid else None,
        "score_std": round(statistics.stdev(valid), 2) if len(valid) >= 2 else None,
        "n_attempt": n,
        "cost": round(sum(sum(r["cost"] for r in recs) for recs in attempts) / max(1, n), 4),
        "duration_ms": mean_of("duration_ms"),
        "n_input_tokens": mean_of("n_input_tokens"),
        "n_cache_tokens": mean_of("n_cache_tokens"),
        "n_output_tokens": mean_of("n_output_tokens"),
    }
    if n >= 2:
        tasks = {}
        for recs in attempts:
            for r in recs:
                t = r["source"][0]["task_id"]
                tasks[t] = tasks.get(t, False) or (r["score"] is not None and r["score"] >= 100.0)
        out["pass@k"] = round(100 * sum(tasks.values()) / len(tasks), 2) if tasks else None
    return out


def usage_in_window(trial_dir: Path, start: datetime, end: datetime, harness: str, inclusive_end: bool = False) -> dict:
    """Token usage of model requests whose timestamps fall in [start, end) (or [start, end] if inclusive_end)."""
    tot = {"n_input_tokens": 0, "n_cache_tokens": 0, "n_output_tokens": 0}
    in_win = (lambda ts: start <= ts <= end) if inclusive_end else (lambda ts: start <= ts < end)
    opt_log = trial_dir / "agent" / "optimizer" / "calls.jsonl"
    if opt_log.is_file():
        for line in opt_log.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            ts = iso(ev.get("timestamp"))
            if ts is not None and in_win(ts):
                tot["n_input_tokens"] += int(ev.get("n_input_tokens") or 0)
                tot["n_cache_tokens"] += int(ev.get("n_cache_tokens") or 0)
                tot["n_output_tokens"] += int(ev.get("n_output_tokens") or 0)
    if harness == "dsh":
        import sys
        if str(EXP / "adapters") not in sys.path:
            sys.path.insert(0, str(EXP / "adapters"))
        from dsh_agent import parse_dsh_session_usage

        u, _ = parse_dsh_session_usage(
            trial_dir / "agent",
            start_ms=int(start.timestamp() * 1000),
            end_ms=int(end.timestamp() * 1000) - (0 if inclusive_end else 1),
        )
        tot["n_input_tokens"] += u.n_input_tokens
        tot["n_cache_tokens"] += u.n_cache_tokens
        tot["n_output_tokens"] += u.n_output_tokens
        return tot
    if harness == "penguin":
        # Match rollout dirs whose outcome started_at_ms falls in [start, end)
        start_ms = int(start.timestamp() * 1000)
        end_ms = int(end.timestamp() * 1000)
        rollouts_dir = trial_dir / "agent" / "rollouts"
        if rollouts_dir.is_dir():
            for rdir in sorted(p for p in rollouts_dir.iterdir() if p.is_dir()):
                oc = json.loads((rdir / "outcome.json").read_text()) if (rdir / "outcome.json").is_file() else {}
                st_ms = oc.get("started_at_ms")
                if not isinstance(st_ms, (int, float)):
                    continue
                if st_ms < start_ms or (st_ms > end_ms if inclusive_end else st_ms >= end_ms):
                    continue
                cf = rdir / "penguin-cost-by-session.json"
                if cf.is_file():
                    try:
                        for g in (json.loads(cf.read_text()).get("groups") or []):
                            cr = int(g.get("cacheRead") or 0)
                            cw = int(g.get("cacheWrite") or 0)
                            out = int(g.get("output") or 0)
                            tot["n_input_tokens"] += cr + cw
                            tot["n_cache_tokens"] += cr
                            tot["n_output_tokens"] += out
                    except ValueError:
                        pass
        return tot
    seen: set[str] = set()
    for f in sorted((trial_dir / "agent").rglob("*.jsonl")):
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            ts = iso(ev.get("timestamp")) if isinstance(ev.get("timestamp"), str) else None
            if ts is None or not in_win(ts):
                continue
            if harness == "codex" and ev.get("type") == "token_usage_record" and "sessions" in f.parts:
                pl = ev.get("payload") or {}
                u = pl.get("usage") or {}
                key = str(pl.get("response_id") or f"{f.name}:{ts.isoformat()}")
                if key in seen:
                    continue
                seen.add(key)
                inp = int(u.get("input_tokens") or 0)
                cached = int(u.get("cached_input_tokens") or 0)
                tot["n_input_tokens"] += max(inp, cached)
                tot["n_cache_tokens"] += cached
                tot["n_output_tokens"] += int(u.get("output_tokens") or 0)
            elif harness == "claude-code" and ev.get("type") == "assistant" and "projects" in f.parts:
                msg = ev.get("message") or {}
                u = msg.get("usage") or {}
                key = msg.get("id") or ev.get("requestId") or ev.get("uuid")
                if not key or key in seen:
                    continue
                seen.add(key)
                cr, cw = int(u.get("cache_read_input_tokens") or 0), int(u.get("cache_creation_input_tokens") or 0)
                tot["n_input_tokens"] += int(u.get("input_tokens") or 0) + cr + cw
                tot["n_cache_tokens"] += cr
                tot["n_output_tokens"] += int(u.get("output_tokens") or 0)
            elif harness == "pi" and "sessions" in f.parts:
                kind = ev.get("type")
                u = None
                if kind == "message":
                    msg = ev.get("message") or {}
                    if msg.get("role") == "assistant":
                        u = msg.get("usage")
                elif kind in ("usage", "compaction", "branch_summary"):
                    u = ev.get("usage")
                key = f"{f.name}:{ev.get('id')}"
                if isinstance(u, dict) and key not in seen:
                    seen.add(key)
                    tot["n_input_tokens"] += int(u.get("input") or 0) + int(u.get("cacheRead") or 0) + int(u.get("cacheWrite") or 0)
                    tot["n_cache_tokens"] += int(u.get("cacheRead") or 0)
                    tot["n_output_tokens"] += int(u.get("output") or 0)
    return tot


def train_phases(trial_dir: Path, benchmark_id: str, harness: str, price: dict | None) -> list[tuple[dict, dict]]:
    """[(attempt_record, summary)] per learner step; fallback: one phase for the whole unit."""
    cases = [case_id(benchmark_id, f"x-{i:03d}") for i in range(1, 6)]
    learning = next(iter(trial_dir.glob("artifacts/**/submission/learning/summary.json")), None)
    steps = []
    if learning:
        try:
            doc = json.loads(learning.read_text())
            steps = doc.get("steps") if isinstance(doc, dict) else doc
        except ValueError:
            steps = []
    phases = []
    valid_steps = [st for st in (steps or []) if st.get("retained_score") is not None and iso(st.get("started_at")) and iso(st.get("finished_at"))]
    for idx, st in enumerate(valid_steps):
        start, end = iso(st.get("started_at")), iso(st.get("finished_at"))
        score = st.get("retained_score")
        usage = usage_in_window(trial_dir, start, end, harness, inclusive_end=(idx == len(valid_steps) - 1))
        cost = 0.0
        if price:
            cost = ((usage["n_input_tokens"] - usage["n_cache_tokens"]) * price["uncached_input"]
                    + usage["n_cache_tokens"] * price["cached_input"] + usage["n_output_tokens"] * price["output"]) / 1e6
        rec = {"source": [{"benchmark_id": benchmark_id, "task_id": c} for c in cases], "time": zulu(end),
               "score": round(float(score), 2), "cost": round(cost, 4),
               "duration_ms": round((end - start).total_seconds() * 1000, 2), **usage}
        summ = {"time": rec["time"], "summary": f"{st.get('native_stage', '')}: {st.get('decision', '')}".strip(": "),
                "score_mean": rec["score"], "score_std": None, "n_attempt": 1, "cost": rec["cost"],
                "duration_ms": rec["duration_ms"], **usage}
        phases.append((rec, summ))
    if not phases:
        rec = trial_record(trial_dir, benchmark_id, cases)
        summ = {"time": rec["time"], "summary": "whole training unit (final training verifier grade)",
                "score_mean": rec["score"], "score_std": None, "n_attempt": 1, "cost": rec["cost"],
                "duration_ms": rec["duration_ms"], "n_input_tokens": rec["n_input_tokens"],
                "n_cache_tokens": rec["n_cache_tokens"], "n_output_tokens": rec["n_output_tokens"]}
        phases.append((rec, summ))
    return phases


def _export_one(task_args: tuple) -> str | None:
    model, harness, variant, scenario, g, out_root, traces_root, date_str, provider, author, homepage, dataset_commit, skip_existing = task_args
    if len(g["tests"]) < 3 or any(len(v) < 5 for v in g["tests"].values()):
        print(f"skip incomplete {model}/{harness}/{variant}/{scenario}: reps={ {k: len(v) for k, v in g['tests'].items()} }", flush=True)
        return None
    hm = HARNESS_META[harness]
    mm = MODEL_META.get(model, {"name": model, "token": model, "thinking": "max"})
    exp_id = f"gdpevo-essential-{scenario}-{variant}-{hm['token']}-{mm['token']}-{date_str}"
    d = out_root / exp_id
    if skip_existing and (d / "meta_info.yaml").is_file() and (d / "test" / "summary.yaml").is_file():
        return exp_id
    shutil.rmtree(d, ignore_errors=True)
    test_bench = f"penguinharness-benchmark-gdpevo-essential-{scenario}-test"
    train_bench = f"penguinharness-benchmark-gdpevo-essential-{scenario}-train"
    attempts = []
    any_trial = None
    for rep in sorted(g["tests"]):
        recs = []
        for u, trial in sorted(g["tests"][rep], key=lambda x: x[0]["task"]):
            any_trial = trial
            rec = trial_record(trial, test_bench, [case_id(test_bench, u["task"])])
            rec["trace_filepath"] = archive_trace(
                trial, traces_root, f"{exp_id}/test/attempt-{rep}/{case_id(test_bench, u['task'])}.tar.gz")
            recs.append(rec)
        attempts.append(recs)
        (d / "test").mkdir(parents=True, exist_ok=True)
        (d / "test" / f"attempt-{rep}.yaml").write_text(yaml_dump(recs) + "\n")
    (d / "test" / "summary.yaml").write_text(yaml_dump(summarize(attempts)) + "\n")
    res = json.loads((any_trial / "result.json").read_text())
    meta_ar = (res.get("agent_result") or {}).get("metadata") or {}
    price = meta_ar.get("usd_per_million_tokens")
    setting = {
        "dataset_commit": dataset_commit,
        "harbor_version": "0.23.0",
        "adapter": "cross-harness GDPEVO adapters (rsi-exp/adapters): offline bundle, native skills, test reader instruction",
        "harness_package": (meta_ar.get("bundle") or {}).get("package"),
        "node_version": (meta_ar.get("bundle") or {}).get("node_version"),
        "model_api_name": model,
        "max_turns": -1,
        "test_budget_seconds_per_task": 14400,
        "cost_basis": meta_ar.get("cost_basis"),
        "usd_per_million_tokens": price,
    }
    meta = {
        "experiment_id": exp_id,
        "status": "draft",
        "submit_time": zulu(datetime.now(timezone.utc)),
        "harness_name": hm["name"],
        "harness_version": meta_ar.get("harness_version"),
        "harness_setting": setting,
        "model_name": mm["name"],
        "model_provider": mm.get("provider", provider),
        "thinking_level": meta_ar.get("thinking") or mm["thinking"],
    }
    if variant in ALGORITHM and g["train"]:
        u, trial = g["train"]
        setting["train_budget_seconds"] = 21600
        setting["frozen_skill"] = u.get("final_state")
        sha = Path(u["final_state"] + ".json") if u.get("final_state") else None
        if sha and sha.exists():
            setting["frozen_skill_sha256"] = json.loads(sha.read_text()).get("sha256")
        meta["algorithm"] = ALGORITHM[variant]
        meta["training_data"] = [train_bench]
        for k, (rec, summ) in enumerate(train_phases(trial, train_bench, harness, price), start=1):
            (d / f"train-{k}").mkdir(parents=True, exist_ok=True)
            if k == 1:
                rec["trace_filepath"] = archive_trace(trial, traces_root, f"{exp_id}/train/training-unit.tar.gz")
            (d / f"train-{k}" / "attempt-1.yaml").write_text(yaml_dump([rec]) + "\n")
            (d / f"train-{k}" / "summary.yaml").write_text(yaml_dump(summ) + "\n")
        meta["references"] = [REFERENCES[variant]]
    meta["test_data"] = [test_bench]
    meta["author"] = {"name": author, **({"homepage": homepage} if homepage else {})}
    (d / "meta_info.yaml").write_text(yaml_dump(meta) + "\n")
    return exp_id


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EXP / "results" / "rfc0002"))
    ap.add_argument("--traces", default=str(EXP / "results" / "traces"))
    ap.add_argument("--date", default=datetime.now(timezone.utc).strftime("%Y%m%d"))
    ap.add_argument("--provider", default="penguin-go")
    ap.add_argument("--author", default="TODO-author")
    ap.add_argument("--homepage", default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()
    plan = json.loads(PLAN.read_text())["units"]
    out_root = Path(args.out) / "experiments" / "gdpevo-essential"
    traces_root = Path(args.traces)
    dataset_commit = subprocess.check_output(["git", "-C", "/data/plugin-harness/gdpevo-essential", "rev-parse", "HEAD"], text=True).strip()
    groups: dict[tuple, dict] = {}
    for uid, u in plan.items():
        if u["status"] != "done":
            continue
        variant = u.get("variant") or u.get("method")
        model = u.get("model") or "deepseek-flash"
        g = groups.setdefault((model, u["harness"], variant, u["scenario"]), {"tests": {}, "train": None})
        trial = Path(u["attempts"][-1]["trial_dir"])
        if u["kind"] == "train":
            g["train"] = (u, trial)
        else:
            g["tests"].setdefault(u["rep"], []).append((u, trial))
    jobs = [
        (model, harness, variant, scenario, g, out_root, traces_root, args.date, args.provider, args.author, args.homepage, dataset_commit, args.skip_existing)
        for (model, harness, variant, scenario), g in sorted(groups.items())
    ]
    written = []
    if args.workers <= 1:
        for j in jobs:
            res = _export_one(j)
            if res:
                written.append(res)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_export_one, j) for j in jobs]
            for fut in as_completed(futs):
                res = fut.result()
                if res:
                    written.append(res)
    print(f"wrote {len(written)} experiments under {out_root}", flush=True)


if __name__ == "__main__":
    main()
