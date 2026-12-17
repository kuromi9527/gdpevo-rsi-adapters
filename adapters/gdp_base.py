"""Harbor installed-agent base for the GDPEVO cross-harness adapters (see gdp_common.py)."""

from __future__ import annotations

import json
import os
import shlex
import tempfile
from pathlib import Path
from typing import Any

from pydantic import Field

from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template
from harbor.agents.options import InstalledAgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

import gdp_common as gc

ASSETS = Path(__file__).resolve().parent / "assets"


class GDPHarnessOptions(InstalledAgentOptions):
    thinking: str = Field(default="max", description="Reasoning level passed to the harness (max / xhigh).")
    install_bundle: str | None = Field(default=None, description="Host bundle from scripts/make_bundle.sh.")
    state_dir: str | None = Field(default=None, description="Host Agent State dir (AGENTS.md, skills/, training-request.json).")
    run_timeout: str | None = Field(default="task", description="task | unlimited | <n>[s|m|h].")
    secrets_provider: str | None = Field(default=None, description="Override host secrets file (<name>.env); defaults from model.")
    api_base_url: str | None = Field(default=None, description="Override provider API base URL.")
    workdir: str = Field(default="/app", description="Working directory of the main run.")


class GDPHarnessAgent(BaseInstalledAgent):
    """Common install/run/accounting; subclasses set HARNESS, BIN and the usage parser."""

    HARNESS: str = ""
    BIN: str = ""
    SECRET_KEYS: tuple[str, ...] = ("API_KEY",)
    options_model = GDPHarnessOptions
    options: GDPHarnessOptions

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._secrets: tuple[str, ...] = ()
        self._bundle: dict[str, Any] = {}
        self._state: dict[str, Any] = {}

    @staticmethod
    def name() -> str:  # overridden
        return "gdp-harness"

    def get_version_command(self) -> str | None:
        return f"{gc.PREFIX}/bin/{self.BIN} --version"

    def parse_version(self, stdout: str) -> str:
        return (stdout.strip().splitlines() or [""])[-1].strip()

    # -- helpers -----------------------------------------------------------------------------

    def _model_ref(self) -> tuple[str, str]:
        if not self.model_name or "/" not in self.model_name:
            raise ValueError("-m must be <provider>/<model_id>, e.g. deepseek/deepseek-flash")
        provider, model_id = self.model_name.split("/", 1)
        return provider, model_id

    def _state_path(self) -> Path | None:
        if not self.options.state_dir:
            return None
        path = Path(self.options.state_dir).expanduser().resolve()
        if not path.is_dir():
            raise ValueError(f"state_dir {path} is not a directory")
        return path

    def harness_config(self) -> dict[str, Any]:
        """Non-secret settings for the in-container driver; subclasses may extend."""
        provider, model_id = self._model_ref()
        spec = gc.model_spec(model_id)
        protocol = spec.get("protocol", provider)
        return {
            "harness": self.HARNESS,
            "bin": self.BIN,
            "provider": provider,
            "protocol": protocol,
            "model_id": model_id,
            "thinking": self.options.thinking,
            "workdir": self.options.workdir,
            "run_timeout_sec": gc.run_timeout_sec(self.logs_dir, self.options.run_timeout),
            "google_base_url": spec.get("google_base_url", "https://go.penguin.ooo/api/google/v1beta"),
            "google_root_url": spec.get("google_root_url", "https://go.penguin.ooo/api/google"),
            "openai_base_url": self.options.api_base_url or spec.get("openai_base_url", "https://go.penguin.ooo/api/openai"),
            "mmsp_base_url": spec.get("mmsp_base_url", "https://go.penguin.ooo/api/v1"),
            "optimizer_base_url": (
                self.options.api_base_url
                or (spec.get("google_base_url") if protocol == "google" else spec.get("openai_base_url"))
                or "https://go.penguin.ooo/api/openai"
            ),
        }

    async def _upload_text(self, environment: BaseEnvironment, text: str, remote: str, mode: int = 0o644) -> None:
        with tempfile.TemporaryDirectory(prefix="gdp-agent-") as tmp:
            local = Path(tmp) / Path(remote).name
            fd = os.open(local, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
            await environment.upload_file(local, remote)

    # -- install -----------------------------------------------------------------------------

    async def install(self, environment: BaseEnvironment) -> None:
        opts = self.options
        provider, model_id = self._model_ref()
        spec = gc.model_spec(model_id)
        sec_prov = opts.secrets_provider or spec.get("secrets_provider") or provider
        secret_env = gc.read_secret_env(sec_prov)
        if "API_KEY" not in secret_env:
            raise ValueError(f"credentials file for {sec_prov} lacks an API key")
        # Pass only the keys needed by this run (plus optional OPENAI_BASE_URL if defined in openai.env).
        allowed = {"API_KEY", "DEEPSEEK_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY", "OPENAI_BASE_URL"}
        container_env = {k: v for k, v in secret_env.items() if k in allowed}
        self._secrets = gc.secret_values(container_env)
        if not opts.api_base_url and secret_env.get("OPENAI_BASE_URL") and spec.get("protocol") == "openai":
            opts.api_base_url = secret_env["OPENAI_BASE_URL"]

        if not opts.install_bundle:
            raise ValueError("install_bundle is required (scripts/make_bundle.sh); GDPevo runs offline")
        bundle = Path(opts.install_bundle).expanduser().resolve()
        manifest = gc.bundle_manifest(bundle)
        if manifest.get("harness") != self.HARNESS:
            raise ValueError(f"install_bundle {bundle} is for {manifest.get('harness')}, not {self.HARNESS}")
        self._bundle = {**manifest, "path": str(bundle)}

        remote_bundle = "/opt/rsi-harness-bundle.tar.gz"
        await self.exec_as_root(environment, command=f"rm -rf {gc.PREFIX} {gc.STATE_DIR_REMOTE} && mkdir -p /opt")
        await environment.upload_file(bundle, remote_bundle)
        await self.exec_as_root(
            environment,
            command=(f"tar -xzf {remote_bundle} -C / --no-same-owner && rm -f {remote_bundle} && "
                     f"chmod -R a+rX {gc.PREFIX} && {gc.PREFIX}/bin/{self.BIN} --version"),
        )
        for asset in sorted(ASSETS.glob("*.py")):
            await environment.upload_file(asset, f"{gc.PREFIX}/{asset.name}")
        await self.exec_as_root(
            environment,
            command=(
                f"printf '%s\\n' '#!/bin/sh' 'exec python3 {gc.PREFIX}/driver.py rollout \"$@\"' "
                f"> {gc.PREFIX}/bin/rollout && chmod 755 {gc.PREFIX}/bin/rollout {gc.PREFIX}/driver.py && "
                f"ln -sf {gc.PREFIX}/bin/rollout /usr/local/bin/rollout"
            ),
        )

        state = self._state_path()
        self._state = gc.state_manifest(state)
        if state is not None:
            await environment.upload_dir(state, gc.STATE_DIR_REMOTE)
            await self.exec_as_root(
                environment,
                command=f"chown -R root:root {gc.STATE_DIR_REMOTE} && chmod -R a+rX,go-w {gc.STATE_DIR_REMOTE}",
            )

        ids = await self.exec_as_agent(environment, command="id -u && id -g")
        uid, gid = (ids.stdout or "").split()[:2]
        await self._upload_text(environment, gc.render_env_file(container_env), f"{gc.PREFIX}/secret.env", 0o600)
        await self._upload_text(environment, json.dumps(self.harness_config(), indent=2), f"{gc.PREFIX}/harness.json")
        await self.exec_as_root(
            environment,
            command=(f"chown {uid}:{gid} {gc.PREFIX}/secret.env && chmod 600 {gc.PREFIX}/secret.env && "
                     f"chmod 644 {gc.PREFIX}/harness.json && : > {gc.PREFIX}/deadline && "
                     f"chown {uid}:{gid} {gc.PREFIX}/deadline"),
        )
        record = {"harness": self.HARNESS, "bundle": self._bundle, "state": self._state,
                  "provider": provider, "model_id": model_id, "thinking": opts.thinking}
        logs = self.environment_logs_dir
        await self.exec_as_agent(
            environment,
            command=f"mkdir -p {logs} && printf '%s\\n' {shlex.quote(json.dumps(record))} > {logs}/rsi-install.json",
        )

    # -- run ---------------------------------------------------------------------------------

    @with_prompt_template
    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        await self._upload_text(environment, instruction, f"{gc.PREFIX}/instruction.md")
        # Refresh the timeout now that Harbor's trial config is final.
        await self._upload_text(environment, json.dumps(self.harness_config(), indent=2), f"{gc.PREFIX}/harness.json")
        await self.exec_as_root(environment, command=f"chmod 644 {gc.PREFIX}/instruction.md {gc.PREFIX}/harness.json")
        result = await self.exec_as_agent(
            environment,
            command=f"cd {shlex.quote(self.options.workdir)} && python3 {gc.PREFIX}/driver.py main",
            env={"RSI_LOGS": str(self.environment_logs_dir)},
        )
        if result.return_code not in (0, None):
            raise RuntimeError(f"{self.HARNESS} exited with {result.return_code}")

    # -- results -----------------------------------------------------------------------------

    def parse_usage(self, root: Path) -> tuple[gc.Usage, dict[str, Any]]:
        raise NotImplementedError

    def populate_context_post_run(self, context: AgentContext) -> None:
        logs = self.logs_dir
        redacted = gc.scrub_tree(logs.parent, self._secrets)
        gc.register_late_scrub(logs.parent, self._secrets)
        _, model_id = self._model_ref()
        total = gc.Usage()
        main_usage, main_meta = self.parse_usage(logs / self.HARNESS)
        total.add(main_usage)
        rollout_usage = gc.Usage()
        n_rollouts = 0
        rollouts = logs / "rollouts"
        if rollouts.is_dir():
            for rdir in sorted(p for p in rollouts.iterdir() if p.is_dir()):
                usage, _ = self.parse_usage(rdir)
                rollout_usage.add(usage)
                n_rollouts += 1
        total.add(rollout_usage)
        opt_usage = gc.Usage()
        opt_log = logs / "optimizer" / "calls.jsonl"
        if opt_log.is_file():
            for line in opt_log.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                opt_usage.n_requests += 1
                opt_usage.n_input_tokens += int(ev.get("n_input_tokens") or 0)
                opt_usage.n_cache_tokens += int(ev.get("n_cache_tokens") or 0)
                opt_usage.n_output_tokens += int(ev.get("n_output_tokens") or 0)
        total.add(opt_usage)
        outcome = gc.read_json(logs / "rsi-outcome.json") or {}
        context.n_input_tokens = total.n_input_tokens
        context.n_cache_tokens = total.n_cache_tokens
        context.n_output_tokens = total.n_output_tokens
        context.cost_usd = total.cost_usd(model_id)
        status = "timeout" if outcome.get("timed_out") else ("completed" if outcome.get("exit_code") == 0 else "error")
        if not outcome:
            status = "no_outcome"
        started, finished = outcome.get("started_at_ms"), outcome.get("finished_at_ms")
        context.metadata = {
            "harness": self.HARNESS,
            "harness_version": self._bundle.get("cli_version"),
            "bundle": self._bundle,
            "state": self._state,
            "model": self.model_name,
            "thinking": self.options.thinking,
            "status": status,
            "exit_code": outcome.get("exit_code"),
            "timed_out": bool(outcome.get("timed_out")),
            "run_timeout_sec": gc.run_timeout_sec(logs, self.options.run_timeout),
            "wall_seconds": round((finished - started) / 1000, 3) if started and finished else None,
            "requests": total.n_requests,
            "usage_main": main_usage.as_dict(),
            "usage_rollouts": rollout_usage.as_dict(),
            "usage_optimizer": opt_usage.as_dict(),
            "n_rollouts": n_rollouts,
            "cost_basis": gc.model_spec(model_id).get("cost_basis", "List price (USD per 1M tokens)"),
            "usd_per_million_tokens": gc.PRICES_USD_PER_M.get(model_id),
            "host_redacted_files": redacted,
            **main_meta,
        }
