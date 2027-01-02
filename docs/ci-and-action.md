# 在 GitHub Actions 中使用 agent-eval

## 本仓检查

[CI](../.github/workflows/ci.yml) 在推送到 `main` 和收到 PR 时运行。两个 Ubuntu 作业分别用 Python 3.10 和 3.12 安装 `.[test]`，执行完整的 `pytest -q`。安装时会为 Git 判分器预下载 pytest 及依赖，测试期间由 uv 离线创建子环境。运行这些测试无需安装 Harbor 或下载 Parquet 题库。

独立的 `action-smoke` 作业用 `uses: ./` 比较 `mock:fail` 和 `mock:pass`。它要求结果为 `SHIP`、退出码为 0，并检查两份报告。Action 在写入摘要的步骤内检查摘要非空，上传缺失文件会让作业失败。两个工作流都只申请 `contents: read`。

[Nightly mock gate](../.github/workflows/nightly-mock-gate.yml) 每天 UTC 02:17（北京时间 10:17）运行，也可在 **Actions → Nightly mock gate → Run workflow** 手动触发。打开运行摘要查看判定，从 Artifacts 下载 `nightly-mock-gate`，解压后可离线打开 `report.html`。示例使用内置的确定性模拟配置，模型费用为 **¥0.00**，无需模型密钥。合成观测仅用于验证门禁流程。

## 在其他仓库接入

在 OpenHarness 等调用仓库中添加以下工作流。`v3` 标签发布后可直接引用，也可固定到已审查的提交 SHA。示例使用 mock 并要求明确的 `SHIP` 才能通过。

```yaml
name: Harness gate
on: pull_request

permissions:
  contents: read
  pull-requests: write

jobs:
  gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v6
        with:
          persist-credentials: false
      - uses: LianWeiSQ/agent-eval@v3
        id: gate
        with:
          agent: mock
          baseline: "mock:fail"
          candidate: "mock:pass"
          fail-on-inconclusive: "true"
      - name: Read the verdict even if the gate failed
        if: always()
        env:
          DECISION: ${{ steps.gate.outputs.decision }}
        run: echo "$DECISION"
```

仅需摘要和产物时，移除 `pull-requests: write` 并设 `comment-on-pr: "false"`。允许评论时，Action 会在 `pull_request` 事件中通过 [GitHub REST API](https://docs.github.com/en/rest/issues/comments) 创建或更新带 `<!-- agent-eval-gate-verdict -->` 标记的评论。只读令牌、fork PR 或网络错误不会改变判定，结果仍可在 [作业摘要](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-commands#adding-a-job-summary) 查看。

**真实运行会自动确认预算。** 切换到 `agent: openharness` 前，按[运行说明](run.md)准备可执行文件、可信的基线和候选快照、Git 仓库与题集，评估费用。只在可信环境运行需要凭据的配置。Action 从自身检出目录安装 CLI，调用方的配置、题集与报告相对路径以 `GITHUB_WORKSPACE` 为准。默认题库目录为调用仓库下的 `.data`，可通过 `AGENT_EVAL_DATA_DIR` 覆盖。

## 输入

| 名称 | 默认值 | 用途 |
| --- | --- | --- |
| `baseline` | 必填 | 基线配置、JSON、bundle 路径或 mock 引用 |
| `candidate` | 必填 | 候选配置，格式同基线 |
| `suite` | `swe-lite-32` | 题集名称或任务 JSON 路径 |
| `runs` | `3` | 每题配对轮数，至少 1 |
| `aa-runs` | `2` | 每题额外基线轮数，至少 0 |
| `agent` | `openharness` | 直接传给 CLI，支持 `mock` 及安装版本提供的其他引擎（如支持时的 `script:…`） |
| `report-dir` | `agent-eval-report` | 工作区内的报告子目录，不能包含通配符或换行 |
| `artifact-name` | `agent-eval-report` | 同一次工作流内的每次调用应使用不同名称 |
| `comment-on-pr` | `auto` | `auto` 和 `true` 在有令牌的 PR 上尝试写评论，`false` 禁用 |
| `github-token` | `${{ github.token }}` | 写入 PR 评论的令牌 |
| `fail-on-inconclusive` | `false` | 设为 `"true"` 时证据不足也阻止合入 |
| `python-version` | `3.12` | 设为 `""` 时使用 PATH 中已有的 Python 3.10+ 与 pip |

## 输出与退出策略

| 输出 | 含义 |
| --- | --- |
| `decision` | 门禁结论，见下表 |
| `exit-code` | 应用 CI 策略前的原始退出码 |
| `report-dir` | 输出目录的绝对路径 |
| `report-html` | 自包含 `report.html` 的绝对路径 |
| `verdict-json` | `verdict.json` 的绝对路径 |

| 结论 | 退出码 | 默认行为 | 严格模式 |
| --- | --- | --- | --- |
| `SHIP` | 0 | 通过 | 通过 |
| `REJECT` | 1 | 失败 | 失败 |
| `INCONCLUSIVE` | 3 | 通过 | 失败 |
| `ERROR` | 2 | 失败 | 失败 |

Action 先写摘要并上传本次的 HTML 和 JSON，再按退出策略结束。运行错误时两个文件输出为空，只上传本次的 Markdown 错误摘要，避免使用旧报告。下游步骤若需读取失败结论，请使用 `if: always()`。
