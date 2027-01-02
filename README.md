# Agent-Eval

Agent-Eval is a **harness change gate for coding agents** that returns `SHIP`, `REJECT` or `INCONCLUSIVE` for a change to a prompt, guardrail, configuration or snapshot.

For Git tasks, a verifier tests each patch outside the agent process in an isolated workspace. The gate compares the candidate with the baseline on blind tasks, excludes environment failures and estimates how much of the difference could be noise.

## 5-Minute Offline Demo — No API Key Required

Use Python 3.12 and [prepare the local wheel](#prepare-the-offline-wheel). Start in an **empty directory** one level below the wheel and paste this block into an interactive POSIX shell. The built-in mock uses 32 packaged task IDs and synthetic outcomes. It makes no network requests and costs **¥0.00**.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --no-index ../agent_evaluation-3.0.0-py3-none-any.whl
agent-eval run --agent mock --suite swe-lite-32 --baseline mock:fail --candidate mock:pass --report ship --yes
agent-eval run --agent mock --suite swe-lite-32 --baseline mock:pass --candidate mock:fail --report reject --yes
agent-eval run --agent mock --suite swe-lite-32 --baseline mock:pass --candidate mock:pass --report tie --yes
head -n 6 ship/verdict.json
python -c 'from pathlib import Path; print(Path("ship/report.html").resolve().as_uri())'
```

Expect `SHIP` (0), `REJECT` (1) and `INCONCLUSIVE` (3), in that order. Both nonzero exits are intentional. Open the printed file URL in a browser. Each directory contains a self-contained offline `report.html` and the full `verdict.json`.

Without `--yes`, each run prints the estimated call count and token budget, then waits at `Proceed? [y/N]`. Here the 64 calls and 64,000 tokens per comparison are simulated. Real trials can take multiple model turns.

## The Three Verdicts

- **SHIP** — Adopt the candidate. It improves the blind pass rate or saves enough per solve within the allowed noise.
- **REJECT** — Keep the baseline. Investigate a regression or an unjustified cost increase before retrying.
- **INCONCLUSIVE** — Hold the change. A small apparent gain can disappear on a rerun. Check `reasons` and `suggested_additional_runs` in the JSON to repair missing evidence or plan another paired batch.

## Decision Rules Summary

Only blind tasks decide admission. Dev scores are diagnostic. Let **Δ** be candidate minus baseline pass rate and **L**, **U** the lower and upper bounds on Δ. Apply these [configurable defaults](agent_eval/verdict.py) in order.

| Step | Default rule |
| --- | --- |
| Check coverage | Exclude the whole task from both sides if a trial is missing, ungradable or attributed to `environment`. No valid blind pairs or **> 10%** of blind tasks excluded → `INCONCLUSIVE`. |
| Estimate noise | With **≥ 2** baseline runs, the A/A `noise_band` is the range of baseline pass rates. Use Δ ± that range. Otherwise use a paired bootstrap over tasks (95% confidence interval, 10,000 resamples, seed 42) with `noise_band = 0`. |
| REJECT if any holds | A confirmed new pass-to-pass (P2P) regression on a blind task, **U < 0**, or cost per solve up **> 20%** with **L ≤ 0**. |
| SHIP if either holds | **L > 0**, or cost per solve down **≥ 15%** with **L ≥ −noise_band**. |
| Otherwise | `INCONCLUSIVE` with `suggested_additional_runs`. |

P2P protects previously passing tests. By default a new failure must recur in every candidate run. Cost per solve includes failed attempts on valid pairs and uses tokens if prices are incomplete. Tune thresholds in Python with `VerdictConfig`. See [estimation and replay details](docs/replay-verdicts.md).

## Exit Codes

| `agent-eval run` | Meaning |
| ---: | --- |
| 0 | `SHIP` |
| 1 | `REJECT` |
| 3 | `INCONCLUSIVE` |
| 2 | Execution, argument or configuration error, or cancelled budget confirmation. No new verdict. |

## Chinese Overview · 中文导览

Agent-Eval 是面向编程智能体的 Harness 变更门禁。修改提示词、护栏、配置或快照后，用同一批盲测题比较基线和候选。独立判分器在干净工作区运行测试，剔除环境故障，再估计波动范围。结论分为可以合入、拒绝合入和证据不足。上面的离线示例无需密钥，三次运行即可看到全部结论。详见[运行指南](docs/run.md)和[历史回放](docs/replay-verdicts.md)。

## Bring your own agent

- **Run a script.** Pass `--agent script:./runner.py`. Your process reads one JSON task on stdin, edits a temporary checkout and returns JSON on stdout. The external verifier grades the patch. Start with the [18-line fixed-patch runner](examples/fixed_patch_runner.py) and the [offline Git example](docs/script-runner-and-import.md). Run only trusted scripts and tests.
- **Import traces.** `agent-eval import-trajectories` converts OTel GenAI JSON or generic JSONL into StandardTrajectory 2.1 JSONL. [Importing evidence](docs/script-runner-and-import.md) does not run tests or issue a verdict.
- **Gate a pull request.** Use `uses: LianWeiSQ/agent-eval@v3` once the `v3` tag is published, or pin a reviewed commit. The [GitHub Action](docs/ci-and-action.md) uploads reports and writes a job summary. Set `fail-on-inconclusive: "true"` to require an explicit `SHIP`.

## Adapters

| `--agent` | Evidence | Trajectory support |
| --- | --- | --- |
| `mock` | [Deterministic CLI tests](tests/test_gate_run_and_report.py) for all three verdicts | Synthetic observations. No model or Git execution. |
| `script:<path>` | [Fixed patches graded on local Git tasks](tests/test_script_runner_and_import.py) | Optional StandardTrajectory 2.0 or 2.1 JSON or JSONL. |
| `openharness` | [Sidecar tests](tests/test_openharness_adapter.py) and [historical OpenHarness 0.2.0 trials](docs/replay-verdicts.md) | The 2.0 adapter projection preserves kernel metadata. The gate reads 2.1 configuration and tool evidence when supplied. |

**OpenHarness v0.4.0** is the reference runtime for the StandardTrajectory 2.1 contract. The report compares effective settings in `harness_config_summary`. [Failure attribution](agent_eval/attribution.py) uses nine tool `error_class` values or their aggregate counts. Missing classifications fall back to low-confidence heuristics. See the [architecture](ARCHITECTURE.md) and [run options](docs/run.md).

## Replay historical decisions

In a source checkout, run `python3 -m scripts.replay_verdicts --check` to verify the [comparison tables](docs/replay-verdicts.md) offline. In one OpenHarness comparison the candidate solved twice as many valid blind tasks (4 vs 2), but 2 of 12 tasks could not be graded. That exceeds the 10% limit, so the verdict is `INCONCLUSIVE`.

## Prepare the offline wheel

From a v3.0.0 source checkout, use a build environment with Python 3.12, pip, setuptools ≥ 68 and wheel already installed. Build locally, then enter a new empty directory beside the wheel.

```sh
python3.12 -m pip wheel --no-index --no-build-isolation --no-deps --wheel-dir dist .
cd "$(mktemp -d dist/demo.XXXXXXXX)"
```

Run the [demo](#5-minute-offline-demo--no-api-key-required) there, or copy the wheel to the parent of an empty directory on another machine. The package supports Python 3.10+ and also needs `tomli` on 3.10. See the [v3.0.0 release notes](CHANGELOG.md) for migration details.

## Roadmap

These items are planned for later releases.

- **M3** — Gate OpenHarness’s own pull requests and manage a regression suite built from exported production failures.
- **M4–M5** — Draft deterministic guardrail or configuration changes from failed traces, then support controlled rollouts, observation and rollback.
