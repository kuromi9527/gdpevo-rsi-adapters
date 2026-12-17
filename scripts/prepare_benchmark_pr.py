#!/usr/bin/env python3
"""Stage and validate RFC-0002 experiments + RFC-0005 leaderboard update in penguin-harness-benchmark."""

from __future__ import annotations

import math
import re
import shutil
import statistics
from datetime import datetime, timezone
from pathlib import Path

import yaml

SRC_EXPS = Path("/data/plugin-harness/rsi-exp/results/rfc0002/experiments/gdpevo-essential")
REPO = Path("/data/plugin-harness/penguin-harness-benchmark")
DST_EXPS = REPO / "experiments" / "gdpevo-essential"
LB_FILE = REPO / "leaderboards" / "gdpevo-essential" / "leaderboard.yaml"
PKGS_DIR = REPO / "packages"

AUTHOR = {
    "name": "Liu Fan",
    "homepage": "https://github.com/kuromi9527",
}
TRACE_RELEASE_URL = "https://github.com/kuromi9527/penguin-harness-benchmark/releases/tag/gdpevo-essential-traces-20261208"
LEADERBOARD_URL = "https://penguin.ooo/leaderboards/gdpevo-essential"
ISSUE_116_URL = "https://github.com/Prism-Shadow/penguin-harness-community/issues/116"
ISSUE_32_URL = "https://github.com/Prism-Shadow/penguin-harness-community/issues/32"

ID_RE = re.compile(r"^[A-Za-z0-9-]+$")
ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
VALID_THINKING = {"low", "medium", "high", "xhigh", "max"}
VALID_PHASE_RE = re.compile(r"^(?:test|(?:train|val)-[1-9]\d*)$")

SCENARIOS = [
    "court-clerk-operations",
    "coverage-review",
    "engineering-portfolio-analytics",
    "financial-control",
    "portfolio-management",
    "service-ticket-resolution",
]


class FlowDict(dict):
    """YAML dict rendered in compact inline flow style for leaderboard args."""


def _represent_flow_dict(dumper, data):
    return dumper.represent_mapping("tag:yaml.org,2002:map", data.items(), flow_style=True)


yaml.SafeDumper.add_representer(FlowDict, _represent_flow_dict)


def dump_yaml(data) -> str:
    return yaml.safe_dump(
        data,
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=False,
        width=120,
    )


def sanitize_exp_id(raw_id: str) -> str:
    return raw_id.replace("gpt-6.2-sol", "gpt-6-2-sol")


def build_references(existing_refs: list[str] | None, harness_name: str, model_name: str) -> list[str]:
    refs: list[str] = []
    for r in existing_refs or []:
        if isinstance(r, str) and r.strip() and r not in refs:
            refs.append(r.strip())
    if LEADERBOARD_URL not in refs:
        refs.append(LEADERBOARD_URL)
    if model_name == "DeepSeek-V4.1-Flash-1017" and harness_name in ("Claude Code", "DeepSeek Harness", "Pi"):
        if ISSUE_116_URL not in refs:
            refs.append(ISSUE_116_URL)
    elif model_name == "DeepSeek-V4.1-Flash-1017" and harness_name == "Codex":
        if ISSUE_32_URL not in refs:
            refs.append(ISSUE_32_URL)
    if TRACE_RELEASE_URL not in refs:
        refs.append(TRACE_RELEASE_URL)
    return refs


def stage_experiments() -> list[dict]:
    submit_ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    existing_official = {
        p.name for p in DST_EXPS.iterdir() if p.is_dir() and not p.name.endswith("-20261207")
    }
    # Clean any previous staged 20261207 runs in DST_EXPS
    for p in list(DST_EXPS.iterdir()):
        if p.is_dir() and p.name.endswith("-20261207"):
            shutil.rmtree(p)

    staged_meta: list[dict] = []

    for src_dir in sorted(SRC_EXPS.iterdir()):
        if not src_dir.is_dir():
            continue
        new_id = sanitize_exp_id(src_dir.name)
        assert new_id not in existing_official, f"Collision with official experiment: {new_id}"
        assert ID_RE.match(new_id), f"Invalid RFC-0002 experiment_id: {new_id}"

        dst_dir = DST_EXPS / new_id
        dst_dir.mkdir(parents=True, exist_ok=False)

        # 1. Transform meta_info.yaml
        meta = yaml.safe_load((src_dir / "meta_info.yaml").read_text(encoding="utf-8"))
        meta["experiment_id"] = new_id
        meta["status"] = "draft"
        meta["submit_time"] = submit_ts
        meta["harness_version"] = str(meta["harness_version"])

        hs = meta.get("harness_setting")
        if isinstance(hs, dict):
            hs.pop("frozen_skill", None)

        if meta.get("algorithm") == "rsiagent":
            meta["algorithm"] = "kebbboy__rsiagent"

        # Clean optional fields: omit empty training_data/algorithm if None
        if meta.get("algorithm") is None:
            meta.pop("algorithm", None)
        if not meta.get("training_data"):
            meta.pop("training_data", None)

        meta["references"] = build_references(
            meta.get("references"), meta["harness_name"], meta["model_name"]
        )
        meta["author"] = dict(AUTHOR)

        # Reorder keys cleanly per RFC-0002
        key_order = [
            "experiment_id",
            "status",
            "submit_time",
            "harness_name",
            "harness_version",
            "harness_setting",
            "model_name",
            "model_provider",
            "thinking_level",
            "algorithm",
            "training_data",
            "validation_data",
            "test_data",
            "references",
            "author",
        ]
        ordered_meta = {k: meta[k] for k in key_order if k in meta}
        for k, v in meta.items():
            if k not in ordered_meta:
                ordered_meta[k] = v

        (dst_dir / "meta_info.yaml").write_text(dump_yaml(ordered_meta), encoding="utf-8")
        staged_meta.append(ordered_meta)

        # 2. Copy & transform phase dirs
        for phase_dir in sorted(p for p in src_dir.iterdir() if p.is_dir()):
            phase = phase_dir.name
            assert VALID_PHASE_RE.match(phase), f"Invalid phase name: {phase}"
            dst_phase = dst_dir / phase
            dst_phase.mkdir(parents=True, exist_ok=False)

            # summary.yaml
            summary = yaml.safe_load((phase_dir / "summary.yaml").read_text(encoding="utf-8"))
            summary.pop("pass@k", None)
            (dst_phase / "summary.yaml").write_text(dump_yaml(summary), encoding="utf-8")

            # attempt-*.yaml
            for att_file in sorted(phase_dir.glob("attempt-*.yaml")):
                records = yaml.safe_load(att_file.read_text(encoding="utf-8"))
                for rec in records:
                    if isinstance(rec.get("trace_filepath"), str):
                        rec["trace_filepath"] = sanitize_exp_id(rec["trace_filepath"])
                (dst_phase / att_file.name).write_text(dump_yaml(records), encoding="utf-8")

    return staged_meta


def update_leaderboard(staged_meta: list[dict]) -> None:
    # Preserve the existing official leaderboard lines verbatim (zero spurious diff)
    raw_lines = LB_FILE.read_text(encoding="utf-8").splitlines()
    # Strip any previously appended -20261207 entries if re-run
    cut_idx = len(raw_lines)
    for i, ln in enumerate(raw_lines):
        if "-20261207" in ln:
            # Walk back to the preceding "  - op: mean"
            j = i
            while j > 0 and not raw_lines[j].startswith("  - op:"):
                j -= 1
            cut_idx = j
            break
    base_text = "\n".join(raw_lines[:cut_idx]).rstrip() + "\n"

    # Group staged experiments by (model_name, harness_name, algorithm)
    groups: dict[tuple[str, str, str], dict[str, str]] = {}
    for m in staged_meta:
        key = (m["model_name"], m["harness_name"], m.get("algorithm") or "")
        td = m["test_data"][0]
        prefix = "penguinharness-benchmark-gdpevo-essential-"
        suffix = "-test"
        assert td.startswith(prefix) and td.endswith(suffix), f"Unexpected test_data: {td}"
        scen = td[len(prefix) : -len(suffix)]
        groups.setdefault(key, {})[scen] = m["experiment_id"]

    model_rank = {
        "DeepSeek-V4.1-Flash-1017": 0,
        "Gemini-4-Hydrogen": 1,
        "GPT-6.2-Sol": 2,
    }
    harness_rank = {
        "PenguinHarness": 0,
        "Claude Code": 1,
        "DeepSeek Harness": 2,
        "Pi": 3,
        "Codex": 4,
    }
    algo_rank = {
        "skillopt-rsi-toolkit": 0,
        "skilladam-rsi-toolkit": 1,
        "rrsi-rsi-toolkit": 2,
        "kebbboy__rsiagent": 3,
        "": 4,
    }

    sorted_keys = sorted(
        groups.keys(),
        key=lambda k: (model_rank.get(k[0], 99), harness_rank.get(k[1], 99), algo_rank.get(k[2], 99)),
    )

    assert len(sorted_keys) == 36, f"Expected 36 new leaderboard groups, got {len(sorted_keys)}"

    chunks = [base_text.rstrip("\n")]
    for k in sorted_keys:
        scen_map = groups[k]
        assert set(scen_map.keys()) == set(SCENARIOS), f"Missing scenarios for {k}: {scen_map.keys()}"
        chunks.append("  - op: mean")
        chunks.append("    args:")
        for s in SCENARIOS:
            chunks.append(f"      - {{ experiment_id: {scen_map[s]}, phase: test, metric: score_mean }}")

    LB_FILE.write_text("\n".join(chunks) + "\n", encoding="utf-8")
    lb = yaml.safe_load(LB_FILE.read_text(encoding="utf-8"))
    print(f"Updated {LB_FILE}: {len(lb['values'])} total entries (pure append, 0 deletions)")


def validate_all() -> None:
    """Strict validator mirroring RFC-0002, RFC-0005, and PenguinHarness hub/read.mjs."""
    # Build valid (benchmark_id, task_id) registry from packages/
    valid_benchmarks: dict[str, set[str]] = {}
    for pkg in PKGS_DIR.iterdir():
        if pkg.is_dir() and (pkg / "benchmark_config.toml").is_file():
            tasks = {t.name for t in pkg.iterdir() if t.is_dir() and (t / "task_config.toml").is_file()}
            valid_benchmarks[pkg.name] = tasks

    lb = yaml.safe_load(LB_FILE.read_text(encoding="utf-8"))
    assert lb["leaderboard_id"] == "gdpevo-essential"
    assert ID_RE.match(lb["leaderboard_id"])
    assert lb["status"] == "published"
    assert lb["title"] and lb["author"]["name"]

    seen_entry_keys: set[str] = set()
    waffle_task_sets: list[set[str]] = []
    all_checked_exps: set[str] = set()
    new_checked = 0

    for idx, entry in enumerate(lb["values"]):
        assert entry["op"] == "mean"
        args = entry["args"]
        assert len(args) == 6, f"Entry {idx} has {len(args)} args"

        identities = set()
        entry_tasks: set[str] = set()
        leaf_means = []

        for arg in args:
            exp_id = arg["experiment_id"]
            phase = arg["phase"]
            metric = arg["metric"]
            exp_dir = DST_EXPS / exp_id
            assert exp_dir.is_dir(), f"Missing experiment dir: {exp_dir}"
            assert ID_RE.match(exp_id), f"Invalid experiment_id: {exp_id}"
            all_checked_exps.add(exp_id)

            meta = yaml.safe_load((exp_dir / "meta_info.yaml").read_text(encoding="utf-8"))
            assert meta["experiment_id"] == exp_id
            assert meta["status"] in ("draft", "published")
            assert ISO_UTC_RE.match(str(meta["submit_time"])), f"Bad submit_time in {exp_id}: {meta['submit_time']}"
            for req_k in ("harness_name", "harness_version", "model_name", "model_provider", "thinking_level", "test_data", "author"):
                assert meta.get(req_k), f"Missing {req_k} in {exp_id}"
            assert meta["thinking_level"] in VALID_THINKING
            assert meta["author"].get("name")
            for b_id in meta["test_data"] + (meta.get("training_data") or []):
                assert b_id in valid_benchmarks, f"Unknown benchmark_id {b_id} in {exp_id}"

            # Check no local /data paths leaked into meta_info.yaml
            raw_meta = (exp_dir / "meta_info.yaml").read_text(encoding="utf-8")
            assert "/data/" not in raw_meta, f"Local /data/ path leaked in {exp_id}"
            assert "TODO" not in raw_meta, f"TODO leaked in {exp_id}"
            assert "ghp_" not in raw_meta, f"Token leaked in {exp_id}"

            identities.add((meta["harness_name"], meta["model_name"], meta.get("algorithm") or "", phase))

            # Validate ALL phases in this experiment dir
            phase_dirs = [p for p in exp_dir.iterdir() if p.is_dir()]
            phase_names = {p.name for p in phase_dirs}
            assert "test" in phase_names, f"No test/ phase in {exp_id}"

            for pdir in phase_dirs:
                assert VALID_PHASE_RE.match(pdir.name), f"Bad phase dir {pdir.name} in {exp_id}"
                summ = yaml.safe_load((pdir / "summary.yaml").read_text(encoding="utf-8"))
                assert ISO_UTC_RE.match(str(summ["time"])), f"Bad summary time in {exp_id}/{pdir.name}"
                for num_k in ("score_mean", "n_attempt", "cost", "duration_ms", "n_input_tokens", "n_cache_tokens", "n_output_tokens"):
                    v = summ[num_k]
                    assert isinstance(v, (int, float)) and math.isfinite(v), f"Non-finite {num_k} in {exp_id}/{pdir.name}"
                assert summ["n_input_tokens"] >= summ["n_cache_tokens"] >= 0, f"Negative uncached tokens in {exp_id}/{pdir.name}"
                assert summ["n_output_tokens"] >= 0 and summ["cost"] >= 0 and summ["duration_ms"] > 0

                n_att = int(summ["n_attempt"])
                att_files = sorted(pdir.glob("attempt-*.yaml"))
                assert len(att_files) == n_att, f"n_attempt mismatch in {exp_id}/{pdir.name}: {n_att} vs {len(att_files)}"

                att_scores = []
                for af in att_files:
                    recs = yaml.safe_load(af.read_text(encoding="utf-8"))
                    assert isinstance(recs, list) and len(recs) > 0
                    for rec in recs:
                        assert ISO_UTC_RE.match(str(rec["time"])), f"Bad attempt time in {af}"
                        assert isinstance(rec["source"], list) and len(rec["source"]) > 0
                        for src_item in rec["source"]:
                            bid = src_item["benchmark_id"]
                            tid = src_item["task_id"]
                            assert bid in valid_benchmarks, f"Unknown benchmark {bid} in {af}"
                            assert tid in valid_benchmarks[bid], f"Unknown task {tid} in {bid} ({af})"
                            if pdir.name == phase:
                                entry_tasks.add(f"{bid}/{tid}")
                        for rk in ("score", "cost", "duration_ms", "n_input_tokens", "n_cache_tokens", "n_output_tokens"):
                            v = rec[rk]
                            assert isinstance(v, (int, float)) and math.isfinite(v), f"Bad {rk} in {af}"
                        assert rec["n_input_tokens"] >= rec["n_cache_tokens"] >= 0, f"Neg uncached in {af}"
                    att_scores.append(sum(float(r["score"]) for r in recs) / len(recs))

                # Check score_mean & score_std match RFC-0002 formulas (within rounding tolerance 0.05)
                calc_mean = sum(att_scores) / len(att_scores)
                assert abs(calc_mean - float(summ["score_mean"])) <= 0.05, (
                    f"score_mean mismatch in {exp_id}/{pdir.name}: calc={calc_mean:.4f} vs yaml={summ['score_mean']}"
                )
                if n_att > 1:
                    calc_std = statistics.stdev(att_scores)
                    assert summ["score_std"] is not None
                    assert abs(calc_std - float(summ["score_std"])) <= 0.05, (
                        f"score_std mismatch in {exp_id}/{pdir.name}: calc={calc_std:.4f} vs yaml={summ['score_std']}"
                    )

                if pdir.name == phase:
                    leaf_means.append(float(summ[metric]))

            if exp_id.endswith("-20261207"):
                new_checked += 1

        assert len(identities) == 1, f"Inconsistent leaf identities in entry {idx}: {identities}"
        ident = next(iter(identities))
        key = "|".join(ident)
        assert key not in seen_entry_keys, f"Duplicate leaderboard key: {key}"
        seen_entry_keys.add(key)
        waffle_task_sets.append(entry_tasks)

    # Every entry must cover the exact same 30 Waffle Grid tasks
    ref_tasks = waffle_task_sets[0]
    assert len(ref_tasks) == 30, f"Expected 30 test tasks, got {len(ref_tasks)}"
    for i, ts in enumerate(waffle_task_sets):
        assert ts == ref_tasks, f"Waffle task mismatch at entry {i}: diff={ts ^ ref_tasks}"

    # Verify every directory under experiments/gdpevo-essential/ is referenced in leaderboard.yaml
    all_disk_exps = {p.name for p in DST_EXPS.iterdir() if p.is_dir()}
    assert all_disk_exps == all_checked_exps, f"Unreferenced or missing dirs: {all_disk_exps ^ all_checked_exps}"

    print(
        f"VALIDATION PASSED 100%: {len(lb['values'])} leaderboard entries "
        f"({len(all_checked_exps)} experiment dirs: {new_checked} new + {len(all_checked_exps)-new_checked} official), "
        f"30/30 aligned Waffle Grid tasks, 0 RFC-0002/RFC-0005 errors!"
    )


def main() -> None:
    staged = stage_experiments()
    print(f"Staged {len(staged)} RFC-0002 experiment directories into {DST_EXPS}")
    update_leaderboard(staged)
    validate_all()


if __name__ == "__main__":
    main()
