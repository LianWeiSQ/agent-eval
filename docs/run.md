# 一条命令比较两份 Harness 配置

安装后可直接运行离线示例。mock 只生成确定性观测，不连接模型，也不需要本地题库或凭据。

```sh
agent-eval run --agent mock --baseline mock:fail --candidate mock:pass \
  --suite swe-lite-32 --runs 3 --aa-runs 2 --report reports/demo --yes
```

此例会得到 `SHIP`。交换两份配置可观察 `REJECT`，两边都使用 `mock:pass` 可观察 `INCONCLUSIVE`。这些是合成结果，仅用于验证门禁流程。

| 退出码 | 含义 |
| --- | --- |
| 0 | `SHIP`，允许合入 |
| 1 | `REJECT`，拒绝 |
| 3 | `INCONCLUSIVE`，证据不足 |
| 2 | 参数、配置、题集或执行出错，或用户取消。不要使用输出目录里上次的判定 |

## 轮次和预算确认

- `--runs N` 为每题的配对轮数，默认 1，至少 1。`--aa-runs M` 为每题额外的基线轮数，默认 0，不能为负。基线共 N + M 轮，候选 N 轮。基线至少两轮时用 A/A 测噪，否则对题目做配对 bootstrap。无有效盲测对时无法估计。
- 运行前先打印场次和 Token 估算。示例为 32 × (5 + 3) = 256 场，合成用量为 256000 Token。真实适配器每场可能多次调用模型，估算按各快照的 `budget.estimated_tokens` 计算，缺省每场 120000 Token。该估算不限制实际消费。
- 所有引擎都要求确认 `Proceed? [y/N]`。输入 `y` 或 `yes` 才启动，忽略大小写。回车、EOF 或其他输入均取消。只有 `--yes` 可跳过确认，仍会打印预算。CI 使用 mock。

## 输入

`--suite swe-lite-32` 使用包内的 32 道 SWE-bench Lite 题目 ID 和分组。8 道 dev 只作参考。12 道 holdout 与 12 道 hard_holdout 统一计入盲测，原分组保留在 JSON 的 `tasks[].source_split`。注册适配器须事先在 `--data-dir` 对应的 `swebench-lite` 题库中备齐这些题目和本地 Git 仓库。

也可指定已有题库 ID（选取 dev、holdout 和 hard_holdout）或本地 JSON 任务数组。数组中每题的 `id` 唯一，也可写作 `task_id`。以下内容足够 mock 使用。

```json
[{"id":"example-a","split":"dev"},{"id":"example-b","split":"holdout"}]
```

`--baseline` 和 `--candidate` 接受配置文件路径。mock 还可直接用 `mock:pass` 和 `mock:fail`。mock 文件用 JSON 描述实际观测，不指定判定。必填布尔值 `solved`，默认每题 1000 Token、1 秒。可按任务覆盖，若使用数组需按执行顺序为该臂提供每一轮的数据。

```json
{
  "solved": true,
  "tokens": 800,
  "duration": 1.5,
  "harness_config_summary": {"max_steps": 32},
  "tasks": {
    "example-a": {"solved": false, "failure_category": "harness", "attribution_confidence": "high"},
    "example-b": [{"solved": false, "p2p_failed_tests": ["existing_test"]}, {"solved": true}]
  }
}
```

注册适配器使用已有的快照 JSON 和外层 Git 判分器。请只使用可信的本地配置与 Git 题目，准备好题目的仓库路径、基准提交、任务说明及验收条件。OpenHarness 还接受通过仓库校验的 v1/v2 bundle 目录或 ZIP 包（`.bundle`、`.openharness`、`.zip`），通过已有适配器挂载。此入口默认启用 strict，关闭 Langfuse。与 strict 冲突的旧预设会在试验前报错。真实运行须先评估预算。

```sh
agent-eval run --agent openharness --baseline ./a.bundle --candidate ./b.bundle \
  --suite swe-lite-32 --runs 3 --aa-runs 2 --report ./out
```

## 自带脚本和历史轨迹

本地可执行程序或 Python 脚本可直接接收任务 JSON。示例脚本从两份配置中读取固定补丁，由外层判分器执行真实测试。

```sh
agent-eval run --agent script:examples/fixed_patch_runner.py --baseline base.json \
  --candidate new.json --suite suite.json --runs 1 --report reports/script
agent-eval import-trajectories --input events.jsonl --output trajectories.jsonl
```

参见[完整的离线示例、脚本协议与 OTel/JSONL 字段映射](script-runner-and-import.md)。

## 产物

- `<报告目录>/verdict.json` 顶层保留 [AE-2](replay-verdicts.md) 的完整判定，另含运行参数、原始试验数值、逐题汇总、消耗、失败分布和配置差异。环境失败与不可判分按题排除。归因优先读取已有标签，缺失时调用可用的 AE-3 归因模块，未安装时以低置信度降级。
- `<报告目录>/report.html` 单文件可离线打开。按 split 和解题率变化联合筛选。P2P 展示累计数，Token 与耗时比较每轮均值。总量含全部试验，每解成本只统计有效盲测对，缺少统一价格时以 Token 计。配置优先取轨迹中的 `harness_config_summary`，其次取快照摘要或 bundle 的公开标识与预设。缺失时会显示提示。
