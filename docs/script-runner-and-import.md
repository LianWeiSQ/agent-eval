# 用脚本接入外部 Agent，导入历史轨迹

`agent-eval run --agent script:./runner.py` 每轮启动一次本地程序，并在另一个工作区运行验收测试。已有日志可用 `import-trajectories` 转成 StandardTrajectory 2.1 JSONL。导入只转换证据，不运行 Agent 或测试，也不生成门禁结论。

## 离线跑通一对配置

在已安装 `agent-eval` 的项目根目录中执行。需有 Git、tar、uv 和供本地判分器使用的 pytest（离线运行前应已缓存）。示例使用新建的临时题库，不调用模型。两份配置分别把 0 改成 1 和 42。

```sh
demo=$(mktemp -d)
git init -q "$demo/repo"
printf '%s\n' 'answer = 0' > "$demo/repo/calc.py"
printf '%s\n' 'from calc import answer' 'def test_fix(): assert answer == 42' 'def test_keep(): assert answer >= 0' > "$demo/repo/test_calc.py"
git -C "$demo/repo" add .
git -C "$demo/repo" -c user.name=demo -c user.email=demo@local commit -qm initial --no-gpg-sign
python -c '
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
task = {"id": "calc", "split": "holdout", "repo_path": str(root / "repo"), "base_commit": "HEAD",
        "problem_statement": "Correct the answer.", "fail_to_pass": ["test_calc.py::test_fix"],
        "pass_to_pass": ["test_calc.py::test_keep"], "test_command": "pytest -q"}
(root / "suite.json").write_text(json.dumps([task]))
for variant, n in [("base", 1), ("new", 42)]:
    patch = f"diff --git a/calc.py b/calc.py\n--- a/calc.py\n+++ b/calc.py\n@@ -1 +1 @@\n-answer = 0\n+answer = {n}\n"
    (root / (variant + ".json")).write_text(json.dumps({"variant": variant, "patch": patch}))
' "$demo"
agent-eval run --agent script:examples/fixed_patch_runner.py \
  --baseline "$demo/base.json" --candidate "$demo/new.json" \
  --suite "$demo/suite.json" --runs 1 --report "$demo/out" --yes
```

预期 `SHIP`（退出码 0）。交换两份配置得到 `REJECT`（1）。打开 `$demo/out/report.html` 查看 F2P、P2P 和 `variant` 的变化。`verdict.json` 提供逐轮数值和归因。示例只演示接入流程，实际门禁应使用足够的盲测题和重复轮次。轮次、预算确认、退出码和题集规则见[运行说明](run.md)。

### 完整示例脚本

[examples/fixed_patch_runner.py](../examples/fixed_patch_runner.py) 从配置中读取统一 diff。把应用固定补丁的部分替换为外部 Agent 的调用即可。

```python
"""Offline example. Apply a fixed unified diff from the arm's JSON config."""
import json
import subprocess
import sys
from pathlib import Path

task = json.load(sys.stdin)
config = task["config"]
if config.get("patch"):
    subprocess.run(["git", "apply", "-"], input=config["patch"].encode(), check=True)
trace = {
    "schema_version": "2.1", "task_id": task["task_id"], "stop_reason": "completed",
    "usage": {"total_tokens": 0}, "steps": [],
    "kernel_protection": {"harness_config_sha256": "", "tool_error_classes": {},
                          "harness_config_summary": {"variant": config.get("variant")}},
}
Path("trace.json").write_text(json.dumps(trace), encoding="utf-8")
print(json.dumps({"status": "completed", "trajectory_path": "trace.json"}))
```

## 脚本协议

- 先检查脚本路径、两臂预算和题集。可执行文件直接启动，需可用的解释器声明或本机二进制格式。没有执行权限的 `.py` 文件用当前 Python 解释器启动。
- 先打印预算，再询问 `Proceed? [y/N]`。可加 `--yes` 跳过询问。确认前不会执行脚本或创建报告目录。`--aa-runs M` 为每题再增加 M 轮基线。
- 每轮从题目的 `base_commit` 导出一个临时 Git 工作区，脚本的当前目录与 `workspace` 一致。脚本使用精简环境、独立 HOME 和临时目录。工作区隔离用于保护源仓和分离判分，程序仍有宿主进程的系统权限。请只运行可信的程序、配置和题目。
- 标准输入是一份 UTF-8 JSON，任务只提供 ID 和 `problem_statement` 或 `prompt` 描述。隐藏补丁、答案、验收命令和用例清单不会随任务发送。不要自行在描述或配置中放入凭据或判分材料。

```json
{
  "task_id": "calc",
  "workspace": "/tmp/ae-script-example/work",
  "description": "Correct the answer.",
  "budget": {"max_steps": 18, "max_tokens": 120000, "timeout_sec": 240},
  "arm": "candidate",
  "config_path": "./new.json",
  "config": {"variant": "new", "budget": {"timeout_sec": 240}}
}
```

`config_path` 原样保留该臂的参数，可以是外部程序识别的名称。若指向启动门禁时可读的本地 JSON 对象，`config` 提供其内容。脚本工作目录不同，建议直接读取 `config`，或传入绝对路径。配置的 `budget` 可覆盖上例中的默认值，题目自己的 `budget` 优先。每轮估算按 `estimated_tokens`，缺省按 `max_tokens`。脚本负责遵守步数与 Token 限制，AE 强制执行墙钟超时，支持小数秒。

标准输出可以是一个 JSON 对象，或在日志之后用最后一行输出完整对象。例如

```json
{"status":"completed","trajectory_path":"trace.jsonl","tokens":70,"cost":0,"duration_sec":1.5}
```

- 必填 `status`，可取 `completed`、`failed`、`timeout`、`error`。失败可附简短的 `error`。非零退出、非法输出和无效轨迹会记录在该轮的 `runner_status`、`runner_exit_code`、`runner_error` 中，后续轮次继续执行。超时标记 `env.timeout`，归入 `environment`。
- 直接编辑工作区中的文件。AE 提取 `git diff HEAD`，新文件需先 `git add`，不要提交。没有工作区差异时可在输出中提供 `patch` 或 `model_patch` 统一 diff 字符串。外层判分器在另一份干净检出上应用补丁、执行测试、统计 F2P/P2P。脚本声称的 `solved` 无效。空补丁判失败，存在无法判分的 P2P 时整题排除。
- 可选 `trajectory_path` 支持工作区相对路径或临时目录内的路径，拒绝凭据路径及其符号链接。使用 StandardTrajectory 2.0/2.1 JSON 或按轮 JSONL。AE 按顺序归因，读取 `tool_results`、`steps` 和 `kernel_protection.tool_error_classes`，从 `kernel_protection.harness_config_summary` 比较两臂配置。同臂应提供一致的脱敏摘要。
- 显式 `tokens`、`cost`、`duration_sec` 优先，否则汇总轨迹中的 `usage.total_tokens`（或输入与输出之和）、`usage.cost` 或 `estimated_cost`、`usage.duration_s`。无耗时数据时使用实际耗时，无价格时留空。门禁数值记录要求整数 Token，脚本无用量时按 0 计，真实对比请提供完整用量。

## 导入历史轨迹

```sh
agent-eval import-trajectories --input traces.json --output normalized.jsonl --format otel
agent-eval import-trajectories --input events.jsonl --output turns.jsonl --format jsonl
```

默认 `--format auto` 按文件内容识别。输入与输出应为不同文件。成功时输出 UTF-8 JSONL，并打印记录数、字段映射及缺失项计数。输入无效时退出码为 2，保留原输出。

| 来源 | 映射规则 |
| --- | --- |
| OTLP JSON | 读取 `resourceSpans → scopeSpans → spans`，也接受扁平 span 数组和单对象。按 `traceId` 或会话分组，按纳秒时间排序，耗时取最早开始到最晚结束的区间。 |
| GenAI 属性 | `gen_ai.provider.name` 或 `gen_ai.system` 映射为 `provider`。优先用响应模型，其次用请求模型。操作名进入 `steps[].operation`。兼容输入/输出及 prompt/completion 两套 Token 名称。 |
| 工具 span 和事件 | `gen_ai.tool.name`、`gen_ai.tool.call.id` 对应工具名和调用 ID。结合 `status.code` 与 `error.type` 识别失败。同一调用的请求和结果按 ID 合并。 |
| 通用 JSONL | 每行一个对象。相同 `session_id`、`task_id`、`turn_id` 的行按原顺序合并，没有标识时逐行导入。可给 `messages`、`steps`、`tool_calls`、`tool_results` 或逐条事件。`tokens`、`usage` 和秒数 `duration` 按增量汇总。 |

通用 JSONL 示例

```jsonl
{"session_id":"s","task_id":"calc","messages":[{"role":"assistant","content":"Checking."}],"tokens":12}
{"session_id":"s","task_id":"calc","tool_results":[{"call_id":"1","name":"read","error_class":"usage.path_not_found"}],"duration":0.5,"status":"failed"}
```

未提供有效配置时，`kernel_protection.harness_config_sha256` 保持 `""`，`harness_config_summary` 保持 `{}`。没有记录的用量字段为 `null`。工具成功时 `error_class` 为空，明确失败但无法精确分类时使用 `unknown` 并提示。输出只使用 AE-3 的九个错误码。导出前仍请检查原日志是否含敏感业务内容。
