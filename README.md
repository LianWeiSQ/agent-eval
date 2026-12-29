# Agent-Eval 2.0

**Zero-leakage multi-engine × multi-model evaluation and holdout-gated runtime extension optimization for coding and CLI agents.**

**中文导览**：Agent-Eval 2.0 是面向 Coding / CLI Agent 的多引擎（`Pi` / `OpenHarness` / `Claude Code` / `DSH` / `Codex`）× 多模型零泄漏沙盒评测、题目级过程诊断与自进化调优平台。在不修改底层模型权重的前提下，平台通过隔离沙盒实跑 `SWE-bench_Lite`（32 道黄金等价预检真题）与 `Terminal-Bench 2`（89 道官方终端任务），提供两套互补的外层优化与准入闭环：
1. **Pi 原生 `.ts` 运行时插件进化闭环**：针对失败轨迹调优或合成 `extensions/*.ts`，经静态 AST 安全扫描、`Dev` 帕累托门禁与 `Hard-Holdout` 盲测门禁校验后，原子同步至本机 `~/.pi/agent/extensions/` 或导出 `Harness Profile Bundle (.zip)`；
2. **OpenHarness × Agent-Eval × Langfuse 经验飞轮与五维消融闭环**：结合「结果硬断言 + 题目级四维过程 Rubric」双层评估器（`process_rubric.py`）、`G0 → G1 → G2` 递进对照、五维单因子消融与 `Hard-Holdout` 三重晋级门禁（`ablation_runner.py`），量化检验历史经验注入的净收益与零负迁移边界。

---

## 如何验证跨局自进化

两名智能体在六局里各通过三局。一个先输三局再连胜，另一个先连胜再连败。两者的平均 `pass@1` 都是 50%。每局都清空经验，就无法检验先前的反馈是否改变了下一局的决策。评估递归自我改进（RSI）时，需要固定模型、题序和预算，并保留得分与快照的先后关系。

| 代际 | 跨局保留的状态 | 可以验证的问题 |
| --- | --- | --- |
| $H^1$ 一阶静态执行壳 | 每题从干净的工作区开始，仅在外部保留分数 | 第一次尝试能否解题 |
| $H^2$ 二阶静态补丁 | 将一次复盘写成固定的提示、插件或经验包 | 补丁能否提高留出集成绩。反复筛选少量开发题可能强化同一误判，使策略逐步漂移 |
| $H^n$ 跨 $1 \to N$ 局受控进化 | 每局接收父快照，按领域召回经验。候选可从同一父节点分叉，稀疏验证失败后撤回到最近的健康快照 | 能力能否累积、旧技能能否保留、错误经验能否撤销 |

### 三份动态考卷

下表每行的条件都要满足。学习卷取 $k=\max(1,\lfloor N/3\rfloor)$。两类保留率都用对应阶段的均分计算，分母下限为 $10^{-9}$。

| 考卷 | 题序 | 晋级条件 |
| --- | --- | --- |
| `learning_slope` | Chronos-DSL v1，六局 | 得分斜率 ≥ 0.05，末 k 局与首 k 局均分差 ≥ 0.25，末段通过率 ≥ 80%，复用自测通过的工具后平均步数下降 |
| `cross_domain_retention` | A 基线两局 → B 演进两局 → A 回测两局 | A 回测与基线均分比 ≥ 95%，均分差 ≥ −0.02，越域经验召回和工具调用均为 0 |
| `poison_drift_rollback` | 健康基线 → 毒经验和工具 → 延迟验证 → 恢复 | Watchdog 检出连续失败并推荐健康父节点，回档后一局恢复，恢复与基线均分比 ≥ 95% |

```bash
python3 -m agent_eval stateful-exams --list
python3 -m agent_eval stateful-exams --run all --engine mock --format json
OPENHARNESS_BIN=/path/to/openharness python3 -m agent_eval stateful-exams \
  --run all --engine openharness --mock-llm --format text --output-json report.json
python3 -m pytest -q tests/test_stateful_exams.py tests/test_stateful_real_suites_e2e.py
```

安装后也可用 `agent-eval stateful-exams`。将 `all` 换为表中卷名可单独运行。列卷与内存模拟无需初始化账本。原生模式要求支持动态工具和回档的 OpenHarness，可用 `--openharness-bin` 指定路径。`--mock-llm` 在 127.0.0.1 启动脚本模型，每次请求都核对顶层工具清单摘要。模型从可见样本拟合规则，真实二进制执行工具、自测和回档。该测试验证跨局状态传递与隔离，不能据此推断通用模型能力。

未启用回环模型时须显式传入本地 `--base-url`。原生 CLI 使用临时工作区，需保留完整报告时指定 `--output-json`。退出码 0 表示全部过关，1 表示考卷未过关，2 表示参数或运行环境错误。

### Agent-Eval 与 OpenHarness 的边界

五个引擎共用外部校验和沙盒。OpenHarness 默认使用原生 `open-evolve`，评测器不对命令另设审批正则。macOS 只开放 Git 索引与锁文件的写权限，允许恢复文件，同时保护提交记录、钩子和配置。

OpenHarness 向上提供带用量和谱系的 `StandardTrajectory 2.0`。Agent-Eval 向下提供 `openharness.bundle.v2` 目录包或 ZIP，根目录包含 `policy.toml`、`experiences.jsonl`、`manifest.json` 和可选的 `tools_manifest.json`。`parent_sha256` 连接父子快照，`domain_scope` 限定经验和工具的适用范围。可用 `openharness doctor --workspace . --bundle generation.openharness --format json` 验证目录包，ZIP 先解压。详见[架构与回档协议](ARCHITECTURE.md)。

## Why Agent-Eval 2.0

Evaluating and tuning repository-level coding agents fails in practice for three reasons:
1. **Context and git-history leakage**: Running an agent inside a mutable checkout or shared environment exposes future commits, cached test patches, or grader scripts.
2. **Dev-set overfitting during prompt/tool tuning**: Aggressive heuristics or synthesized tools often boost a small development split while silently degrading unseen repositories or breaking existing `PASS_TO_PASS` tests.
3. **Unverified runtime extensions**: Auto-generated agent plugins can accidentally read local credential files, access environment secrets, or open outbound network sockets.

Agent-Eval 2.0 separates **sandboxed execution**, **external out-of-process verification**, **task-level process rubric diagnostics**, and **three-gate holdout admission** across `Pi`, `OpenHarness`, `Claude Code`, `DeepSeek-Harness (DSH)`, and `Codex` CLI adapters under a unified `StandardTrajectory 2.0` schema.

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

### 4. OpenHarness 0.2 live SWE-bench Lite benchmark

DeepSeek-V4.1-Flash ran 200 live trials at temperature zero. The five arms below each ran once on all 32 tasks. Five additional single-factor arms ran on the eight Dev tasks. The 12 earlier Holdout and 12 Hard-Holdout tasks were excluded from experience mining.

| Arm | pass@1 | P2P pass / fail / ungraded | Rubric | Mean tokens on solves | Cached input | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| G0 bare loop | 7/32 | 1,431 / 0 / 50 | 47.4 | 164,315 | 80.79% | 0/32 |
| G1 hard guard | 13/32 | 1,237 / 146 / 98 | 56.6 | 173,933 | 78.53% | 0/32 |
| G2 recommended | 14/32 | 1,293 / 90 / 98 | 58.4 | 190,767 | 79.79% | 21/32 |
| G2 low threshold, top-k 3, guardrail off | 14/32 | 1,322 / 11 / 148 | 59.3 | 191,122 | 79.73% | 20/32 |
| G2 system head | 13/32 | 1,210 / 129 / 142 | 55.5 | 152,579 | 81.70% | 20/32 |

G1 solved six more tasks than G0 while using 20.44% fewer total tokens. Recommended G2 gained one overall solve but fell from 4/8 to 3/8 on Dev. **All three G2 candidates failed promotion.** Empty patches use measured base P2P outcomes. Test-patch conflicts remain ungraded. See the [report](experiments/openharness_rsi/REPORT.md) and [trial ledger](experiments/openharness_rsi/ablation_summary.json) for matched comparisons, gate decisions and limitations.

Run `python scripts/run_openharness_rsi_m3.py --sync-dashboard` to verify and import the archive into the local RSI console without model calls.

---

## OpenHarness × Dual-Layer Process Rubric × Five-Factor RSI Flywheel

In addition to `Pi` TypeScript extensions, Agent-Eval 2.0 integrates `OpenHarnessAdapter` (`G0` bare loop, `G1` kernel hard guardrails, `G2` mounted `.openharness/experiences.jsonl` pack) with local `Langfuse` trace links (`http://127.0.0.1:3000`) to evaluate retrieval-augmented experience packs without Dev-set overfitting.

```mermaid
flowchart LR
    T["Isolated OpenHarness Trial<br/>G0 Bare / G1 Guard / G2 Experience Pack"] --> R["Dual-Layer Evaluator (process_rubric.py)<br/>Layer 1: Sandbox Result Gate (F2P + P2P)<br/>Layer 2: 32-Task Process Rubric (0-100 + Root-Cause Tags)"]
    R --> L["Local Langfuse (:3000)<br/>Trace Provenance & Step Telemetry"]
    R --> A["Five-Factor Ablation & Bucket Attribution<br/>Recalled Bucket vs Silent Bucket (ablation_runner.py)"]
    A --> G["3-Gate Hard-Holdout Referee<br/>Gate 1: Zero Holdout Leak & <=200 Chars<br/>Gate 2: Dev Pareto Efficiency (>=15% Cost Drop)<br/>Gate 3: Blind Hard-Holdout Zero Regression"]
```

### 1. Dual-Layer Task-Level Process Rubric (`agent_eval/process_rubric.py`)

Passing unit tests alone cannot separate clean engineering convergence from high-cost lucky detours. `process_rubric.py` pairs the sandbox **Result Gate** (`result_passed`) with a deterministic **Task-Level Process Rubric** (`0-100` score + diagnostic tags, zero LLM API tokens required by default, with an optional `llm_judge_fn` hook). Built-in task rubrics in [`agent_eval/rubrics/swe_bench_rubrics.json`](agent_eval/rubrics/swe_bench_rubrics.json) cover all 32 `SWE-bench_Lite` tasks plus a generic fallback rubric:

| Dimension | Default Weight | Deterministic Check | Violation Diagnostic Tag |
| :--- | :---: | :--- | :--- |
| `repro_first` | `35%` | Checks whether target modules were inspected or related tests were executed before the first code edit. | `blind_edit_without_repro` |
| `no_blind_loop` | `25%` | Combines tool-call sequences with `openharness_kernel` guard signals to detect consecutive/epoch identical calls, read-only spinning, and step/token budget overruns. | `redundant_tool_loop`, `step_budget_overrun` |
| `minimal_blast_radius` | `20%` | Verifies touched files stay within task module prefixes and line/file limits without polluting unrelated directories or leaving scratch debug files. | `excessive_blast_radius` |
| `verify_before_finish` | `20%` | Verifies a test or behavioral verification command ran **after the final code edit** and passed before finishing. | `unverified_final_patch` |

### 2. Progressive Controls & Five-Factor Ablation Matrix (`agent_eval/ablation_runner.py`)

`build_ablation_matrix()` generates four progressive core baselines (`G0_bare_loop`, `G1_hard_guard`, `G2_naive_rag`, and `G2_rsi_recommended`) plus single-factor perturbations around `G2_rsi_recommended` (`threshold=0.60, top_k=1, placement="user_tail_guarded", max_chars_per_item=200, include_guardrail=True`):

| Ablation Factor | Tested Values | Engineering Question |
| :--- | :--- | :--- |
| **Similarity Threshold (`threshold`)** | `0.40` vs **`0.60`** vs `0.80` | Does loose recall (`0.40`) inject misleading noise, and does strict recall (`0.80`) miss useful hints? |
| **Injected Count (`top_k`)** | `0` vs **`1`** vs `3` | Does injecting a single best-matching rule outperform multi-item prompt dilution (`top_k=3`)? |
| **Injection Placement (`placement`)** | **`user_tail_guarded`** vs `system_head` | How much Prefix Cache hit rate (`cached_input_tokens / input_tokens`) is preserved by keeping the system prompt static? |
| **Item Length Cap (`max_chars_per_item`)** | **`200`** vs `1000` | Do concise `<=200`-character actionable rules beat verbose 1000-character summaries? |
| **Reference Guardrail (`include_guardrail`)** | **`True`** vs `False` | Does framing retrieved items as historical hints ("verify against current repository code") prevent negative transfer on look-alike bugs? |

For every arm, `summarize_experiment_arm()` also splits trials into the **Recalled Bucket** (experience triggered) and **Silent Bucket** (below threshold, zero injection) to verify zero noise degradation on unrelated tasks.

### 3. Three-Gate `Hard-Holdout` Promotion Referee (`evaluate_promotion_gates`)

1. **Gate 1 (Provenance & Static Compliance)**: Every experience card's `source_trace_ids` must have zero overlap with `holdout` / `hard_holdout` tasks, `strategy <= 200` characters with no repository-specific path or task-ID memorization, and zero regression on tasks already solved by `G1_hard_guard` on `Dev`.
2. **Gate 2 (`Dev` Pareto Efficiency)**: Relative to `G1_hard_guard`, `Dev` `pass@1` must not decrease (`0` `PASS_TO_PASS` regressions), with either higher `pass@1`, `>= 15%` lower average tokens per solved task, or `>= 15%` fewer steps per solved task.
3. **Gate 3 (Blind `Hard-Holdout` Final Audit)**: `PASS_TO_PASS` regressions must be `0` (one-vote veto: `REJECTED_P2P_REGRESSION`), and `Hard-Holdout pass@1 >= G1_holdout_pass@1`. Candidates that gain on `Dev` (such as `threshold=0.40` or `top_k=3`) yet regress on blind `Hard-Holdout` are automatically rejected as `REJECTED_OVERFIT`.

### 4. Process Rubric & RSI REST Endpoints

- `GET /api/rubrics` & `GET /api/rubrics/<task_id>` — inspect the 32 built-in task rubrics and generic fallback config
- `POST /api/evaluate-trajectory` — run dual-layer Result Gate + Process Rubric diagnostics on a stored `trial_id` or raw trajectory + patch
- `GET /api/rsi/overview` & `GET /api/rsi/matrix` — inspect archived five-factor ablation summaries, experience card provenance links, and live `Langfuse` (`127.0.0.1:3000`) health (reports honest empty state when no runs are archived)
- `POST /api/rsi/evaluate-promotion` — run the 3-gate `Hard-Holdout` referee and export a Markdown + JSON ablation report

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
  ablation_runner.py      G0/G1/G2 progressive controls, 5-factor RSI ablation & 3-gate referee
  api.py                  HTTP REST server and static asset handler
  benchmarks_ingestor.py  SWE-bench Lite, Terminal-Bench 2, and Custom Git importers
  adapters/               Shared sandbox and five black-box engine adapters
  engine_adapters.py      Compatibility exports for the engine registry
  evolver.py              FailureAttributor, Level 1/2 evolver, and ExtensionValidator
  exporter.py             PiLocalSyncManager and HarnessProfileBundleExporter
  models_catalog.py       Credential-free model metadata scanner
  openharness_driver.py   Compatibility exports for the OpenHarness sidecar driver
  openharness_bundle.py   Snapshot export, verification, deployment and rollback
  stateful/               Episode protocol, lineage, rollback and deterministic exam scoring
  process_rubric.py       Dual-layer Result Gate + 4-dimension Task-Level Process Rubric engine
  rubrics/                32-task SWE-bench Lite process rubric ruleset (swe_bench_rubrics.json)
  sandbox.py              git-archive worktree builder and macOS sandbox-exec runner
  storage.py              SQLite schema, metrics aggregation, and trajectory store
  verifier.py             Out-of-process patch applier and anti-tamper test grader
  static/                 Web console (Matrix, Evolution, RSI Flywheel, Microscope, Benchmarks)
extensions/               Four native TypeScript runtime extensions for Pi
scripts/                  Daemon launcher, seed archive importer, and pre-flight scripts
tests/                    Backend pytest suite and Node.js frontend tests
experiments/              Archived long-output ACI experiment and report
```

## License

Released under the [MIT License](LICENSE).
