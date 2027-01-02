# Changelog

## [3.0.0] - 2027-01-02

Agent-Eval now gates changes to coding agent harnesses. Compare a candidate with a baseline using the [CLI](docs/run.md), or call the verdict engine from Python.

### Breaking Changes & Scope Convergence (AE-1)

The web console, local Pi plugin synchronization and stateful multi-episode exams have moved off the main branch. Their code and tests remain in [v2-archive](https://github.com/LianWeiSQ/agent-eval/tree/v2-archive). For new comparisons, use `agent-eval run` with separate baseline and candidate configurations. Existing trial data can go directly to the embeddable gate as `TrialRecord` objects.

### Verdict Engine & Historical Replay (AE-2)

The pure [`evaluate_verdict` function](agent_eval/verdict.py) returns `SHIP`, `REJECT` or `INCONCLUSIVE` with reasons and a suggested number of additional runs. It excludes incomplete blind pairs, measures A/A noise from repeated baselines and falls back to a seeded, task-paired bootstrap confidence interval. Once coverage is sufficient, a confirmed new pass-to-pass (P2P) regression vetoes admission. The [replay tables](docs/replay-verdicts.md) compare earlier decisions with the new rules and identify missing evidence.

### Trajectory Failure Attribution (AE-3)

[Attribution](agent_eval/attribution.py) reads nine tool `error_class` values from StandardTrajectory 2.0 and 2.1 evidence. It classifies failures as `environment`, `harness`, `model` or `unknown`. A single brief timeout followed by progress cannot by itself exclude an unsolved trial as an environment fault. Adapters without classified errors use low-confidence heuristics.

### CLI `run`, Budget Gate & Static HTML Report (AE-4)

[`agent-eval run`](docs/run.md) prints estimated calls and tokens and asks for confirmation before execution. `--yes` skips the prompt. Each completed comparison writes `verdict.json` and a self-contained `report.html` with no external links. The six sections cover the verdict, uncertainty, cost, task differences, failure attribution and changes in `harness_config_summary`.

CLI exit codes are 0 for `SHIP`, 1 for `REJECT`, 3 for `INCONCLUSIVE` and 2 for an error or cancelled confirmation.

### Custom Script Runner & Trajectory Import (AE-5)

Use `--agent script:./runner.py` to supply a local process that reads a task and returns a patch or edits its workspace. A separate verifier runs the tests. The [18-line example](examples/fixed_patch_runner.py) applies a fixed patch. [`agent-eval import-trajectories`](docs/script-runner-and-import.md) converts OTel GenAI JSON and generic JSONL to StandardTrajectory 2.1 JSONL.

### CI & Reusable GitHub Action (AE-6)

[CI](.github/workflows/ci.yml) runs the full pytest suite on Python 3.10 and 3.12 and checks the local action with a mock comparison. The root [composite action](action.yml) uploads report artifacts, writes `$GITHUB_STEP_SUMMARY` and creates or updates a single PR comment when permitted. The [nightly mock example](.github/workflows/nightly-mock-gate.yml) runs without model credentials at ¥0.00. See [CI and Action configuration](docs/ci-and-action.md) for exit policies.
