# OpenHarness 0.2.0 on SWE-bench Lite

**Decision on 2026-12-24 — retain G1.** G1 solved 13 of 32 tasks, six more than G0, with 20.44% fewer total tokens. The recommended G2 solved 14. Its one additional solve came alongside a decline from 4/8 to 3/8 on Dev. All three full G2 configurations failed promotion. There is no approved deployment bundle.

[Trial ledger and referee output](ablation_summary.json) · [Live driver](../../scripts/run_openharness_rsi_m3.py) · [Replay tests](../../tests/test_openharness_rsi_m3.py)

## What ran

The experiment used **DeepSeek-V4.1-Flash** through an OpenAI-Compatible Endpoint. A loopback relay set temperature to zero, disabled thinking and requested non-streaming model responses. OpenHarness drove each turn through its native HTTP/SSE sidecar. The relay kept upstream credentials out of the evaluated process. All 200 trials used live completions. Each task and arm had one attempt with a 16-step, 180-second budget.

The [frozen rubrics](../../agent_eval/rubrics/swe_bench_rubrics.json) divide the 20 original tasks into **8 Dev and 12 Holdout**. The [Hard-Holdout manifest](../../agent_eval/hard_holdout_manifest.json) adds 12 disjoint tasks. We preserved all labels. Only the 16 G0/G1 trials on the eight Dev tasks could contribute to mining. The earlier Holdout serves as a separate evaluation cohort. The referee compares Dev and Hard-Holdout independently.

All six repository mirrors were available. All 32 pristine bases failed the target checks and passed the preservation checks. All 32 gold patches passed both sets of designated tests. One initial base preflight on `pytest-dev__pytest-5692` failed and passed on an isolated recheck before that task was scored. Every attempt used a fresh single-commit Git checkout, a separate sidecar and session root, and an independent verifier checkout. Jobs for a given task ran serially to protect its editable Python environment. Arm order alternated for baselines and rotated for G2. Independent cohorts ran concurrently.

| Arm | Dev /8 | Holdout /12 | Hard /12 | Overall pass@1 | F2P /42 | P2P pass / fail / ungraded | Rubric /100 | Steps | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G0 bare loop | 0 | 5 | 2 | 7/32 (21.875%) | 7 | 1,431 / 0 / 50 | 47.4 | 15.81 | 13.14 |
| G1 hard guard | 4 | 5 | 4 | 13/32 (40.625%) | 18 | 1,237 / 146 / 98 | 56.6 | 15.44 | 13.18 |
| G2 recommended | 3 | 7 | 4 | 14/32 (43.750%) | 18 | 1,293 / 90 / 98 | 58.4 | 15.62 | 14.15 |
| G2 noisy | 3 | 7 | 4 | 14/32 (43.750%) | 19 | 1,322 / 11 / 148 | 59.3 | 15.59 | 14.22 |
| G2 system head | 2 | 7 | 4 | 13/32 (40.625%) | 16 | 1,210 / 129 / 142 | 55.5 | 15.22 | 12.02 |

A solve requires the official FAIL_TO_PASS (F2P) and PASS_TO_PASS (P2P) checks. Each full arm has 1,481 P2P checks. Failures include required outcomes that the verifier could not observe after launching tests. Ungraded checks are listed separately when the official test patch could not be applied. Such trials remain unsolved. For an empty diff the verifier skips execution, so the unchanged base contributes its measured preflight P2P passes. These account for 1,005, 206, 71, 20 and 330 checks respectively in table order. G0 returned 19 empty diffs and G1 returned two. A low failure count alone can therefore reward inaction.

## Cost and kernel counters

| Arm | Total tokens | Mean tokens on solved tasks | Total tokens / solves | Cached input | Recalled | Folds | Repeat blocks | Compactions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G0 | 7,412,284 | 164,315 | 1,058,898 | 80.79% | 0/32 | 0 | 0 | 0 |
| G1 | 5,897,568 | 173,933 | 453,659 | 78.53% | 0/32 | 44 | 2 | 8 |
| G2 recommended | 6,310,847 | 190,767 | 450,775 | 79.79% | 21/32 | 45 | 1 | 9 |
| G2 noisy | 6,411,819 | 191,122 | 457,987 | 79.73% | 20/32 | 54 | 2 | 12 |
| G2 system head | 4,882,597 | 152,579 | 375,584 | 81.70% | 20/32 | 22 | 3 | 0 |

The referee uses the mean over solved trials. The amortized column also charges failed attempts. Steps and sidecar seconds are means across all attempts, excluding environment setup and grading. Cache rate divides summed cached input by summed input. Across all 200 trials the model used **38,745,288 tokens** (38,292,603 input including 30,877,120 cached, plus 452,685 output). No price assumptions are applied.

G0 raises the folding, repeat and context thresholds and turns off experience retrieval. G1 enables the 16 KiB / 200-line fold, 32,000-token context budget, repeat limit and convergence warnings. Workspace containment and lease fencing remain in all arms. All 200 trials recorded a fencing value. These comparisons measure the combined guard settings. They cannot isolate the effect of a lease or a workspace boundary.

## Candidate provenance and retrieval

The offline miner saw the real rubric tags, costs, pass states and tool-error signals from the 16 eligible trajectories. No solved Dev attempt reached the miner's 80-point winner threshold (maximum 70). The bank therefore contains **five single-trajectory anti-pattern cards from two failed G0 traces**. It contains no high-score contrastive pairs. The driver uses one generic trigger per diagnostic and leaves the strategy templates intact. Strategies passed the static sanitizer and range from 132 to 166 characters.

| Diagnostic | Trigger | Source trace ID |
| --- | --- | --- |
| Import environment | import | `9afb2cc1a0b842b9862c7fc0f564899f` |
| Large output | traceback | `f49247a84b2c4447aefee662ef05041a` |
| Repeated inspection | loop | `f49247a84b2c4447aefee662ef05041a` |
| Step budget | steps | `f49247a84b2c4447aefee662ef05041a` |
| Unverified patch | test | `f49247a84b2c4447aefee662ef05041a` |

The frozen JSONL bank has SHA-256 `5f0a01200ffce71217fe1c36303e1585c5316828af916fa278336b0a02635a3d`. The ledger embeds these rejected candidate records for audit. The driver checks the digest before dashboard import. Replay tests submit every recorded Holdout and Hard-Holdout trial under both its real split and a false Dev label and require `HoldoutLeakageError`.

| Recommended G2 bucket | G1 → G2 solves | Mean steps | Mean tokens | Net pass@1 |
| --- | ---: | ---: | ---: | ---: |
| Recalled, 21 matched tasks | 7 → 9 | 15.57 → 15.71 | 193,843 → 201,039 | +9.52 pp |
| Silent, 11 matched tasks | 6 → 5 | 15.18 → 15.45 | 166,079 → 189,911 | −9.09 pp |

The recalled subset gained three solves and lost one. Its token and step means increased. The silent subset lost one solve, so the zero-degradation hypothesis failed. Membership uses native recall events, including later tool errors. A silent trial has no recorded hit. The sidecar does not report the highest rejected similarity. These are matched observations, and a silent regression cannot by itself be attributed to injected text.

The recommended user-tail placement recorded 79.79% cached input versus 81.70% for system head. On the 20 tasks with recall in both arms the rates were 78.35% and 79.85%. Neither comparison establishes a cache advantage for user-tail placement. The provider cache was shared and could warm across arms.

## Single-factor checks

Recommended settings were threshold 0.60, top-k 1, user-tail placement, 200 characters and the reference guardrail enabled. The noisy control jointly used 0.40, top-k 3 and no guardrail. It recalled multiple items on nine of 32 tasks. System head changed only placement. Five additional arms ran on all eight Dev tasks, for 160 full-matrix trials plus 40 additional trials.

| Dev configuration | Solved /8 | P2P pass / fail / ungraded | Rubric | Steps | Mean tokens on solves | Cached input | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Recommended | 3 | 293 / 75 / 0 | 55.2 | 15.50 | 216,262 | 78.94% | 4/8 |
| Threshold 0.40 | 3 | 367 / 1 / 0 | 58.7 | 15.75 | 206,804 | 82.69% | 4/8 |
| Top-k 3 | 5 | 368 / 0 / 0 | 60.1 | 14.75 | 219,274 | 82.73% | 4/8 |
| System head | 2 | 307 / 11 / 50 | 58.4 | 14.88 | 172,436 | 82.72% | 4/8 |
| Cap 1,000 | 3 | 240 / 78 / 50 | 61.5 | 15.12 | 178,468 | 83.96% | 4/8 |
| Cap 80 | 5 | 318 / 0 / 50 | 56.2 | 15.12 | 181,308 | 81.28% | 4/8 |
| Guardrail off | 4 | 368 / 0 / 0 | 58.7 | 14.62 | 196,263 | 83.43% | 4/8 |

The 1,000-character cap is a repeat control because the sanitizer already bounds strategies at 200 characters. We added the exploratory 80-character cap to exercise actual truncation. The variation between the two nonbinding caps illustrates the risk of attributing a single run to one setting. The Dev-only arms have no blind promotion score. In total 153 of 200 trials reached the 16-step budget.

## Promotion decision

| Candidate | Gate 1, provenance and retained Dev solves | Gate 2, Dev Pareto | Gate 3, Hard-Holdout | Decision |
| --- | --- | --- | --- | --- |
| Recommended | Fail, lost 1 | Fail, 3/8 and 75 P2P failures | Pass, 4/12 and 0 recorded failures | Reject |
| Noisy | Fail, lost 1 | Fail, 3/8 and 9 P2P failures | Pass, 4/12 and 0 recorded failures | Reject |
| System head | Fail, lost 2 | Fail, 2/8 and 11 P2P failures | Fail, 4/12 and 118 P2P failures | Reject |

All three returned `REJECTED_P2P_REGRESSION`. The static provenance checks passed. Gate 1 also checks previously solved Dev tasks. G1 solved 4/8 Dev and 4/12 Hard-Holdout. On Dev, G1 and recommended G2 both missed the same 75 preservation checks on one task. The referee vetoes **absolute** failures even when the baseline also fails them. Earlier Holdout scores contribute to the overall table only.

Gate 3 uses the recorded failure count. In the recommended and noisy arms, 98 of 699 Hard-Holdout P2P checks remained ungraded after two test-patch conflicts. The reported Gate 3 pass therefore covers 601 confirmed passes and 98 unknown outcomes. No claim of 699/699 preservation is warranted. The two candidates each traded one previously solved blind task for one new solve. No configuration earned an export through `export_openharness_bundle`.

## Reproduction and audit

The run used Agent-Eval `3bf5083` and the [OpenHarness release source](https://github.com/LianWeiSQ/openharness/tree/f7129ccb8172ac462954bbbe062b370c54d99b80) built with `cargo build --release --bin openharness`. The ledger records the local executable digest. The live driver requires macOS sandbox support, Python 3.12 with PyArrow, uv, the official Lite parquet and the six bare mirrors under `.data/repos`. Set `OPENHARNESS_BIN` or put the release on PATH. Configure the matching Pi model or supply the compatible endpoint and credential in the environment. Live runs consume model quota.

```bash
python scripts/run_openharness_rsi_m3.py --workers 4
python scripts/run_openharness_rsi_m3.py --workers 4 --resume
```

Run the first command in a fresh worktree. The second resumes an interrupted run. To inspect the checked-in evidence without model calls, use the following commands.

```bash
python -m pytest -q tests/test_openharness_rsi_m3.py
python scripts/run_openharness_rsi_m3.py --sync-dashboard
```

The import recomputes scores and gates and writes the local RSI dashboard files. Open `/api/rsi/overview` in the console to inspect the summaries and source links. The live run sent scored metadata to a local Langfuse 3.182.0 instance under each sidecar trace ID. All 200 IDs, task and arm labels, outcomes, token totals and recalled IDs matched on API readback. The archive omits model messages, source patches and tool outputs. Trace links require the original local project. Without local Langfuse credentials the driver records ingestion events in the ignored run directory and reports zero remote verifications.
