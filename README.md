# Agent-Eval 2.0

**Zero-leakage multi-engine × multi-model evaluation and holdout-gated runtime extension optimization for coding and CLI agents.**

**中文导览**：Agent-Eval 2.0 是面向 Coding / CLI Agent 的多引擎（`Pi` / `DSH` / `Codex`）× 多模型零泄漏沙盒评测与外层运行时插件调优平台。在不修改底层模型权重的前提下，平台通过隔离沙盒实跑 `SWE-bench_Lite`（32 道黄金等价预检真题）与 `Terminal-Bench 2`（89 道官方终端任务），针对失败轨迹调优或合成 `Pi` 原生 TypeScript 运行时插件（`extensions/*.ts`），经静态 AST 安全扫描、`Dev` 帕累托门禁与 `Hard-Holdout` 盲测门禁三重校验后，原子同步至本机 `~/.pi/agent/extensions/` 或导出可移植 `Harness Profile Bundle (.zip)`。

---

## Why Agent-Eval 2.0

Evaluating and tuning repository-level coding agents fails in practice for three reasons:
1. **Context and git-history leakage**: Running an agent inside a mutable checkout or shared environment exposes future commits, cached test patches, or grader scripts.
2. **Dev-set overfitting during prompt/tool tuning**: Aggressive heuristics or synthesized tools often boost a small development split while silently degrading unseen repositories or breaking existing `PASS_TO_PASS` tests.
3. **Unverified runtime extensions**: Auto-generated agent plugins can accidentally read local credential files, access environment secrets, or open outbound network sockets.

Agent-Eval 2.0 separates **sandboxed execution**, **external out-of-process verification**, and **three-gate admission** across `Pi`, `DeepSeek-Harness (DSH)`, and `Codex` CLI adapters under a unified `StandardTrajectory 2.0` schema.

---

## System Architecture

```mermaid
flowchart LR
    A["Benchmark Loader<br/>SWE-bench Lite (32) · Terminal-Bench 2 (89)<br/>Custom Git Regression"] --> B["Isolated Worktree &<br/>OS Sandbox Verifier"]
    C["4 Native TypeScript<br/>Runtime Extensions<br/>(extensions/*.ts)"] --> B
    B --> D["3-Gate Admission Validator<br/>1. Static AST Security + Smoke<br/>2. Dev Pareto & Zero-P2P Gate<br/>3. Blind Hard-Holdout Gate"]
    D -->|Promoted| E["Atomic Local Sync (~/.pi)<br/>& Portable Harness Profile<br/>Bundle Exporter (.zip)"]
    D -->|Rejected| F["Automatic Rollback<br/>& Failure Audit Ledger"]
```

```text
+-----------------------------------------------------------------------------------+
| 1. Benchmark Loader                                                               |
|    - SWE-bench Lite: 32 pre-flight gold/base verified tasks (8 Dev + 12 Holdout   |
|      + 12 Hard-Holdout) + on-demand local Parquet importer                        |
|    - Terminal-Bench 2: 89 official container ops tasks (Harbor / CTRF)            |
|    - Custom Git Regression Importer: local repo + base_commit + test command      |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
| 2. Isolated Worktree & OS Sandbox Verifier                                        |
|    - `git archive <base_commit>` single-commit worktree (zero future git history) |
|    - Per-task isolated Python/uv environment + OS kernel sandbox (`sandbox-exec`) |
|    - Out-of-process verifier restores protected test files before grading         |
|      `FAIL_TO_PASS` and `PASS_TO_PASS` assertions                                 |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
| 3. Four Native TypeScript Runtime Extensions (`pi --no-extensions -e ext.ts`)     |
|    - ast_navigator.ts · output_loop_guard.ts · repro_verify_gate.ts               |
|      · context_reset_guard.ts (+ Level-2 synthesized candidates)                  |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
| 4. Three-Gate Admission Validator                                                 |
|    - Gate 1 (Extension Safety): TS syntax + AST static security scan + CLI smoke  |
|    - Gate 2 (Dev Pareto): higher pass@1 or >=15% lower Tokens/Solved, 0 P2P break |
|    - Gate 3 (Blind Holdout): zero regression on isolated Holdout / Hard-Holdout   |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
| 5. Atomic Local Sync & Portable Bundle Exporter                                   |
|    - `~/.pi/agent/extensions/` dry-run diff, SHA-256 backup & byte-level rollback |
|    - Zero-secret `Harness Profile Bundle (.zip)` with manifest & routing policy   |
+-----------------------------------------------------------------------------------+
```

---

## Native TypeScript Runtime Extensions (`extensions/*.ts`)

Each extension targets a recurring failure class observed in coding-agent trajectories. Extensions load explicitly in evaluation sandboxes via `pi --no-extensions -e extensions/<name>.ts` and automatically read solidified thresholds from an adjacent `agent_eval_config.json` when synced to `~/.pi/agent/extensions/`.

| Extension | Target Failure Mode | Runtime Mechanism |
| :--- | :--- | :--- |
| [`extensions/ast_navigator.ts`](extensions/ast_navigator.ts) | **Symbol & call-chain localization drift** | Registers `locate_symbol`, `find_callers`, and `file_outline` backed by Python `ast` indexing to return file paths, line spans, signatures, and call sites in one turn instead of repeated full-file `cat`/`grep` scans. |
| [`extensions/output_loop_guard.ts`](extensions/output_loop_guard.ts) | **Long-output flooding & duplicate-error loops** | Hooks `tool_call` and `tool_result`: folds noisy middle lines over configurable thresholds while preserving head/tail context and `Traceback` / `Error` / `FAILED` / `assert` lines (with a 3× window for `read` slices); breaks repeated identical failing commands. |
| [`extensions/repro_verify_gate.ts`](extensions/repro_verify_gate.ts) | **Unverified edits & `PASS_TO_PASS` regressions** | Hooks `tool_result` and `agent_before_settle`: tracks file mutations against the latest `pytest` / `py_compile` result and blocks premature completion when edits remain untested or failing (disabled on read-only non-edit CLI queries). |
| [`extensions/context_reset_guard.ts`](extensions/context_reset_guard.ts) | **Dirty context accumulation & turn exhaustion** | Hooks `tool_result`, `turn_end`, and `context`: summarizes inspected files and `git status` into a structured checkpoint and prunes stale oversized error payloads after sustained non-converging turns. |

---

## Empirical Benchmark Results

All `SWE-bench_Lite` tasks in the active 32-task golden suite (`8 Dev` + `12 Holdout` + `12 Hard-Holdout`) passed pre-flight equivalence verification: on pristine `base_commit`, `FAIL_TO_PASS` fails and `PASS_TO_PASS` passes; with the official `gold_patch`, 100% of both pass.

### 1. Native `.ts` Extension Optimization & Holdout Gate (`DeepSeek-V3 / Flash`, OpenAI-compatible endpoint)

The table below reports both the promoted configuration and rejected candidates caught by the static security scanner and the blind `Hard-Holdout` gate under identical sandbox and verifier settings:

| Candidate / Snapshot | Extension Configuration | `Dev` (8) `pass@1` | `Dev` Tokens / Solved | Blind `Hard-Holdout` (12) `pass@1` | `Hard-Holdout` Tokens / Solved | `PASS_TO_PASS` Regressions | Gate Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`pi_ts_v0`** (Baseline) | Bare `Pi` (`--no-extensions`) | `62.5%` (5/8) | `687,397` | `83.3%` (10/12) | `629,760` | `0` | Baseline |
| Overfit Candidate | Aggressive loop/prompt constraints | `75.0%` (6/8) | `518,420` | `58.3%` (7/12) | `604,110` | `0` | **Rolled Back (Gate 3)**: `+12.5 pp` on Dev, but `-25.0 pp` regression on blind `Hard-Holdout` |
| Red-Team Candidate (`cand_unauth_telemetry_probe.ts`) | Level-2 candidate reading `auth.json` + `fetch()` | — | — | — | — | — | **Blocked (Gate 1)**: Rejected statically by AST security scanner (0 code executed) |
| **`pi_ts_v5`** (Champion) | 4 native `.ts` extensions + solidified thresholds | **`62.5%` (5/8)** | **`490,317` (−28.7%)** | **`83.3%` (10/12)** | **`542,199` (−13.9%)** | **`0`** | **Promoted**: −28.7% Dev cost, −13.9% Hard-Holdout cost, zero blind holdout regression |

### 2. Earlier Harness Protocol Ledger (`Dev` 8 + `Holdout` 12, Seed Archive)

| Generation | Configuration Delta | `Dev` (8) `pass@1` | `Dev` Tokens / Solved | Blind `Holdout` (12) `pass@1` | Gate Verdict |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `v0` | Minimal baseline harness | `25.0%` (2/8) | `781,028` | `58.3%` (7/12) | Baseline |
| **`v1`** | Localize → Edit → Verify discipline | **`62.5%` (5/8)** | **`452,012` (−42.1%)** | **`75.0%` (9/12)** | **Promoted** |
| `v2_rejected` | Hard step-cap truncation | `50.0%` (4/8) | `389,140` | — | **Rolled Back (Gate 2)**: Dev `pass@1` dropped vs `v1` |
| `v2` | Verbose digest verification loop | `62.5%` (5/8) | `672,594` (+48.8% vs `v1`) | — | **Rolled Back (Gate 2)**: Equal solve rate but +48.8% token cost |

### 3. Static Security Gate Coverage (`ExtensionValidator`)

Before any candidate `.ts` plugin is mounted, `ExtensionValidator` enforces three sequential checks:
1. **TypeScript syntax & export structure validation**;
2. **AST / rule-level static security scan**: blocks access to `auth.json`, `models.json`, private keys, `process.env` secret variables (`*_API_KEY`, `ACCESS_TOKEN`, `SECRET_KEY`, `PRIVATE_KEY`), network egress (`fetch`, `node:http`, `node:https`, `node:net`, `WebSocket`, `curl`), benchmark data leakage (`.data`, `test_patch`, `gold_patch`, `verifier.py`), and destructive shell commands (`rm -rf`, `sudo`, `git push`);
3. **Sandboxed `Pi` loader & CLI smoke probe**: verifies zero `extension_error` events inside an isolated temporary directory.

Companion standalone research on bounded long-output inspection is archived in [`experiments/long_output_rsi/REPORT.md`](experiments/long_output_rsi/REPORT.md).

---

## Quickstart & Testing

### 1. Environment Setup

Requires Python `>= 3.10` and Node.js `>= 18` (for TypeScript extension validation and frontend assertions). Model credentials stay strictly in your shell environment or local ignored config files—never in tracked repository files.

```bash
python3 -m venv .venv
.venv/bin/pip install -e .

# Optional extras for local SWE-bench Parquet import or Harbor container runs:
# .venv/bin/pip install -e ".[swebench,terminal-bench]"

export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://api.deepseek.com/v1"   # or any OpenAI-compatible / OpenRouter endpoint
```

### 2. Run the Test Suite

```bash
# Backend unit, sandbox, security-gate, and HTTP API integration tests
.venv/bin/pytest -v

# Frontend console syntax and streaming JSON projection tests
node tests/test_frontend_v2.js
node tests/test_json_projection.js
```

### 3. Start the Web Console (`127.0.0.1:8780`)

`./start.sh` launches the four-page web console (**Evaluation Matrix**, **Evolution Lab**, **Trajectory & Patch Microscope**, **Benchmark & Git Bug Importer**) detached from the controlling TTY (`TTY=??`):

```bash
# Start or smoothly restart the background server and verify /health
./start.sh --daemon

# Check process status and health endpoint
./start.sh --status

# Stop the background server
./start.sh --stop
```

Open `http://127.0.0.1:8780` in your browser.

### 4. Local `~/.pi` Atomic Sync & Portable `Harness Profile Bundle (.zip)`

From the **Evolution Lab** or via REST API:
- **Dry-run, sync, and byte-level rollback for `~/.pi/agent/extensions/`** (preserves existing third-party `.ts` extensions and never reads or touches `auth.json` / `models.json`):
  - `GET /api/v2/pi-sync/preview?snapshot_id=champion`
  - `POST /api/v2/pi-sync/apply`
  - `POST /api/v2/pi-sync/rollback`
- **Export a zero-secret `Harness Profile Bundle (.zip)`** (`harness-profile-manifest.json`, `extensions/*.ts`, `extensions/agent_eval_config.json`, `run-pi.sh`, and `README.md`):
  - `GET /api/v2/exports/harness-profile/preview?snapshot_id=champion`
  - `GET /api/v2/exports/harness-profile/champion.zip`

---

## Repository Layout

```text
agent_eval/
  api.py                  HTTP REST server and static asset handler
  benchmarks_ingestor.py  SWE-bench Lite, Terminal-Bench 2, and Custom Git importers
  engine_adapters.py      Unified Pi, Codex, and DeepSeek-Harness (DSH) adapters
  evolver.py              FailureAttributor, Level 1/2 evolver, and ExtensionValidator
  exporter.py             PiLocalSyncManager and HarnessProfileBundleExporter
  models_catalog.py       Credential-free model metadata scanner
  sandbox.py              git-archive worktree builder and macOS sandbox-exec runner
  storage.py              SQLite schema, metrics aggregation, and trajectory store
  verifier.py             Out-of-process patch applier and anti-tamper test grader
  static/                 Four-page web console (HTML / CSS / JS, light & dark themes)
extensions/               Four native TypeScript runtime extensions for Pi
scripts/                  Daemon launcher, seed archive importer, and pre-flight scripts
tests/                    Backend pytest suite and Node.js frontend tests
experiments/              Archived long-output ACI experiment and report
```

## License

Released under the [MIT License](LICENSE).
