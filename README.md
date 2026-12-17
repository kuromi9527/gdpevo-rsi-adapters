# GDPEvo Essential Cross-Harness & Cross-RSI Harbor Adapters

Harbor (`0.23.0`) installed-agent adapters and state/bundle scripts used in [Prism-Shadow/penguin-harness-benchmark#64](https://github.com/Prism-Shadow/penguin-harness-benchmark/pull/64) to evaluate **GDPEvo Essential** across 5 harnesses (`PenguinHarness`, `Claude Code`, `DeepSeek Harness`, `Pi`, `Codex`), 3 models (`DeepSeek-V4.1-Flash-1017`, `Gemini-4-Hydrogen`, `GPT-6.2-Sol`), and 5 RSI variants (`Baseline`, `SkillOpt`, `SkillAdam`, `RRSI`, `RSIAgent`).

## Repository Layout

- `adapters/` — Harbor `BaseInstalledAgent` adapters (loaded via `PYTHONPATH=$REPO/adapters`):
  - `gdp_base.py`, `gdp_common.py`: shared offline bundle installation, Agent State upload (`/opt/rsi-state`), `0600` credential injection (`/opt/rsi-harness/secret.env`), token/cost accounting, and post-run secret scrubbing.
  - `penguin_gdp_agent.py` (`penguin_gdp_agent:PenguinGDP`), `cc_agent.py` (`cc_agent:ClaudeCodeGDP`), `dsh_agent.py` (`dsh_agent:DSHAgent`), `pi_gdp_agent.py` (`pi_gdp_agent:PiGDP`), `codex_gdp_agent.py` (`codex_gdp_agent:CodexGDP`).
  - `adapters/assets/`: in-container scripts uploaded to `/opt/rsi-harness/`:
    - `driver.py`: dispatches `main` (training when `/opt/rsi-state/training-request.json` exists, otherwise held-out test) and `rollout` (isolated fresh-session rollouts used by the trainer).
    - `rsi_trainer.py`, `rsi_extra_methods.py`: in-container RSI training loops (`SkillOpt`, `SkillAdam`, `RRSI`, `RSIAgent`).
    - `penguin_support.py`, `dsh_support.py`, `gemini_bridge.py`: per-harness headless execution helpers.
- `scripts/`:
  - `make_bundle.sh`: builds offline Node.js + harness CLI `.tar.gz` bundles unpacked to `/opt/rsi-harness`.
  - `make_states.py`: generates `test-base`, `train`, and frozen `final` Agent States (and computes `frozen_skill_sha256`).
  - `orchestrate.py`: full benchmark matrix scheduler.
  - `export_rfc0002.py`, `prepare_benchmark_pr.py`: RFC-0002 / RFC-0005 export and validation scripts.

## Pinned Dependencies

| Dependency | Repository / Package | Version / Commit |
| :--- | :--- | :--- |
| Harbor | `harbor` | `0.23.0` |
| GDPEvo Essential dataset | `Prism-Shadow/gdpevo-essential` | `5f1657bac40aea2fea37ecf0d8dffebba2048ef0` |
| SkillOpt / SkillAdam / RRSI toolkits | `Prism-Shadow/penguin-harness-rsi-platform` | `e7f50c2197da0d3d1581df98c36a883bcf9d551d` |
| RSIAgent toolkit | `KeBbboy/rsiagent-rsi-toolkit` | `5875050de89b97367da2cb26e24552c0a536f27f` |
| PenguinHarness CLI | `@prismshadow/penguin-cli` | `0.2.20` (Node `24.18.0`) |

---

## Walkthrough: Reproducing `court-clerk-operations` + `SkillOpt` (`GPT-6.2-Sol` on `PenguinHarness`)

### 0. Prerequisites & Environment Variables

Clone the dataset and toolkit repositories, and point the helper scripts to your local directories:

```bash
export REPO_DIR=/path/to/gdpevo-rsi-adapters
export RSI_EXP_DIR=/path/to/workdir            # stores bundles/, states/, runs/, secrets/
export GDPEVO_DATA_DIR=/path/to/gdpevo-essential
export RSI_PLATFORM_DIR=/path/to/penguin-harness-rsi-platform
export RSI_SECRETS_DIR="$RSI_EXP_DIR/secrets"
```

Create a `0600` provider credential file (`$RSI_SECRETS_DIR/openai.env`). The adapter reads this on the host, uploads it to `/opt/rsi-harness/secret.env` (`0600`, outside `/logs`) inside the container, and scrubs any occurrences under the Harbor trial directory after the run:

```bash
mkdir -p "$RSI_SECRETS_DIR"
cat > "$RSI_SECRETS_DIR/openai.env" <<'EOF'
OPENAI_API_KEY=sk-...
# Optional: override OpenAI /v1/responses endpoint
# OPENAI_BASE_URL=https://api.openai.com/v1
EOF
chmod 600 "$RSI_SECRETS_DIR/openai.env"
```

### 1. Build the Offline Harness Bundle

GDPEvo containers run with strict network allowlists, so Node.js and `@prismshadow/penguin-cli@0.2.20` are packed offline once on the host:

```bash
bash "$REPO_DIR/scripts/make_bundle.sh" penguin 0.2.20 24.18.0
# Output: $RSI_EXP_DIR/bundles/penguin-0.2.20-node-24.18.0-linux-x64.tar.gz
```

### 2. Prepare Training State & Run Training

Generate the training Agent State (`AGENTS.md`, `skills/skillopt-training/SKILL.md`, and `training-request.json`):

```bash
python3 "$REPO_DIR/scripts/make_states.py" train skillopt penguin court-clerk-operations gpt-6.2-sol
# Output: $RSI_EXP_DIR/states/train/gpt-6.2-sol-skillopt-penguin-court-clerk-operations
```

Run Harbor on the `court-clerk-operations` training package (`6h` container budget). Replace `api.openai.com` with your `OPENAI_BASE_URL` host if using a custom OpenAI-compatible endpoint:

```bash
cd "$GDPEVO_DATA_DIR"
PYTHONPATH="$REPO_DIR/adapters" RSI_SECRETS_DIR="$RSI_SECRETS_DIR" \
harbor run \
  -p penguinharness-benchmark-gdpevo-essential-court-clerk-operations-train/tasks \
  -i train_tasks \
  -a penguin_gdp_agent:PenguinGDP \
  -m openai/gpt-6.2-sol \
  --ak install_bundle="$RSI_EXP_DIR/bundles/penguin-0.2.20-node-24.18.0-linux-x64.tar.gz" \
  --ak state_dir="$RSI_EXP_DIR/states/train/gpt-6.2-sol-skillopt-penguin-court-clerk-operations" \
  --ak thinking=max \
  --ak run_timeout=task \
  --allow-agent-host api.openai.com \
  --agent-setup-timeout-multiplier 2.5 \
  -k 1 -n 1 \
  --job-name train__gpt-6.2-sol__penguin__skillopt__court-clerk-operations \
  -o "$RSI_EXP_DIR/runs/train" \
  -y
```

What happens inside the container:
1. `GDPHarnessAgent.install()` (`adapters/gdp_base.py`) unpacks the offline bundle to `/opt/rsi-harness`, uploads `adapters/assets/*.py`, and uploads `state_dir` read-only to `/opt/rsi-state`.
2. `driver.py main` detects `/opt/rsi-state/training-request.json` and invokes `rsi_trainer.run_training()`.
3. `rsi_trainer.py` executes isolated target rollouts on `train_001`..`train_005` via `/opt/rsi-harness/bin/rollout` (fresh `PENGUIN_HOME` and session per rollout, `/api/judge` stripped from the target agent), scores each answer via the container's `POST http://127.0.0.1:9018/api/judge`, and evolves the Skill over 4 SkillOpt epochs (cosine edit budget `[4, 3, 2, 2]`, strict selection improvement).
4. At the end of training, `rsi_trainer.py` exports the best validated Skill to `/app/submission/skill/SKILL.md` (plus `/app/submission/answers/` and `/app/submission/learning/`), which Harbor downloads to `<train_trial_dir>/artifacts/submission/skill/`.

### 3. Save & Freeze the Final Skill

Freeze the exported Skill folder into a test Agent State directory:

```bash
TRAIN_TRIAL_DIR=$(ls -d "$RSI_EXP_DIR"/runs/train/train__gpt-6.2-sol__penguin__skillopt__court-clerk-operations/train_tasks__*)

python3 "$REPO_DIR/scripts/make_states.py" final \
  "$TRAIN_TRIAL_DIR/artifacts/submission/skill" \
  "$RSI_EXP_DIR/states/final/gpt-6.2-sol-skillopt-penguin-court-clerk-operations"
```

`make_states.py final` reads the frontmatter `name:` from `SKILL.md` (in our submitted run: `court-clerk-operations-playbook`) and writes:

- `states/final/gpt-6.2-sol-skillopt-penguin-court-clerk-operations/AGENTS.md` — fixed `TEST_READER` instruction telling the agent to read any installed `SKILL.md` before substantive actions.
- `states/final/gpt-6.2-sol-skillopt-penguin-court-clerk-operations/skills/<skill-name>/SKILL.md` — immutable copy of the exported Skill directory.
- `states/final/gpt-6.2-sol-skillopt-penguin-court-clerk-operations.json` — metadata with the deterministic directory `sha256` recorded as `frozen_skill_sha256` in `meta_info.yaml` (e.g. `0485c158a4504e584b00d6c6dbcbc685cc469e3020c8c07e7e497e5022e799c2`).

### 4. Load the Frozen Skill & Run Held-Out Tests

Point `--ak state_dir` at the frozen state directory and evaluate all 5 held-out test tasks (`court-clerk-operations-test-001` .. `005`) across 3 independent repetitions (`r1` .. `r3`):

```bash
cd "$GDPEVO_DATA_DIR"
for task in court-clerk-operations-test-001 \
            court-clerk-operations-test-002 \
            court-clerk-operations-test-003 \
            court-clerk-operations-test-004 \
            court-clerk-operations-test-005; do
  for rep in 1 2 3; do
    PYTHONPATH="$REPO_DIR/adapters" RSI_SECRETS_DIR="$RSI_SECRETS_DIR" \
    harbor run \
      -p penguinharness-benchmark-gdpevo-essential-court-clerk-operations-test/tasks \
      -i "$task" \
      -a penguin_gdp_agent:PenguinGDP \
      -m openai/gpt-6.2-sol \
      --ak install_bundle="$RSI_EXP_DIR/bundles/penguin-0.2.20-node-24.18.0-linux-x64.tar.gz" \
      --ak state_dir="$RSI_EXP_DIR/states/final/gpt-6.2-sol-skillopt-penguin-court-clerk-operations" \
      --ak thinking=max \
      --ak run_timeout=task \
      --allow-agent-host api.openai.com \
      --agent-setup-timeout-multiplier 2.5 \
      -k 1 -n 1 \
      --job-name "test__gpt-6.2-sol__penguin__skillopt__${task}__r${rep}" \
      -o "$RSI_EXP_DIR/runs/test" \
      -y
  done
done
```

How the frozen Skill is loaded during testing:
1. `GDPHarnessAgent.install()` uploads `state_dir` read-only to `/opt/rsi-state`.
2. Because `/opt/rsi-state/training-request.json` is absent, `driver.py main` enters test mode and calls `penguin_support.run_penguin()`.
3. `penguin_support.py` creates a fresh temporary `PENGUIN_HOME`, writes `/opt/rsi-state/AGENTS.md` to `projects/default_project/agents/default_agent/agent_state/AGENTS.md`, copies `/opt/rsi-state/skills/*` into `projects/default_project/agents/default_agent/agent_state/skills/`, starts a local `penguin server`, and runs `penguin run --workspace /app --thinking max --approve allow-all --source benchmark --json`.
4. For the no-skill `Baseline`, generate `states/test-base` with `python3 "$REPO_DIR/scripts/make_states.py" base` (contains only `AGENTS.md`, no `skills/`) and pass `--ak state_dir="$RSI_EXP_DIR/states/test-base"`.
