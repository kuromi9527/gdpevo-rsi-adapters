"""PenguinHarness (`@prismshadow/penguin-cli@0.2.20`) on GDPEVO (`penguin_gdp_agent:PenguinGDP`).

Runs PenguinHarness headless inside the container via `penguin_support.py` (exact server +
`penguin run` + `penguin cost --by session` + traces flow matching official `PenguinAgent`),
integrated into our unified `GDPHarnessAgent` + `rsi_trainer.py` framework so Row 13
(Baseline / SkillOpt / SkillAdam / RRSI / RSIAgent) and Row 14 (cross-harness comparison)
share identical accounting, rollout isolation, and RFC-0002 export.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import gdp_common as gc
from gdp_base import GDPHarnessAgent


def _pos_int(val: Any) -> int:
    return int(val) if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val > 0 else 0


class PenguinGDP(GDPHarnessAgent):
    HARNESS = "penguin"
    BIN = "penguin"

    @staticmethod
    def name() -> str:
        return "penguin-gdp"

    def parse_version(self, stdout: str) -> str:
        return (stdout.strip().splitlines() or [""])[-1].strip().removeprefix("v")

    def harness_config(self) -> dict[str, Any]:
        config = super().harness_config()
        proto = config.get("protocol", "deepseek")
        if proto == "openai":
            config["penguin_provider"] = "openai"
            config["penguin_client_type"] = "openai-official"
        elif proto == "google":
            config["penguin_provider"] = "penguin-go"
            # Penguin Go supports both mmsp (/api/v1) and google-genai (/api/google).
            config["penguin_client_type"] = "mmsp"
        else:
            config["penguin_provider"] = "penguin-go"
            config["penguin_client_type"] = "mmsp"
        return config

    def parse_usage(self, root: Path) -> tuple[gc.Usage, dict[str, Any]]:
        """Sum `penguin-cost-by-session.json` across every run dir under `root`."""
        usage = gc.Usage()
        models: dict[str, int] = {}
        n_sessions = 0
        cost_files = sorted(root.rglob("penguin-cost-by-session.json")) if root.exists() else []
        for path in cost_files:
            doc = gc.read_json(path)
            groups = doc.get("groups") if isinstance(doc, dict) else None
            if not isinstance(groups, list):
                continue
            for g in groups:
                if not isinstance(g, dict):
                    continue
                cr = _pos_int(g.get("cacheRead"))
                cw = _pos_int(g.get("cacheWrite"))
                out = _pos_int(g.get("output"))
                reqs = _pos_int(g.get("requests"))
                if not (cr or cw or out or reqs):
                    continue
                n_sessions += 1
                usage.n_requests += reqs or 1
                usage.n_input_tokens += cr + cw
                usage.n_cache_tokens += cr
                usage.n_output_tokens += out
        model_files = sorted(root.rglob("penguin-cost-by-model.json")) if root.exists() else []
        for path in model_files:
            doc = gc.read_json(path)
            groups = doc.get("groups") if isinstance(doc, dict) else None
            if not isinstance(groups, list):
                continue
            for g in groups:
                if isinstance(g, dict):
                    k = str(g.get("key") or g.get("model") or "?")
                    models[k] = models.get(k, 0) + (_pos_int(g.get("requests")) or 1)
        return usage, {"session_files": n_sessions, "models_seen": models}
