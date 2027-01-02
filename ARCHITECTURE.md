# Agent-Eval 3.0 架构

给定同一批盲测题和相同的判分标准，候选配置是否值得替换基线？可以用[命令行门禁](docs/run.md)直接运行两份配置，也可以把已有的配对试验记录交给 Python 判定函数。

## 执行与判分

1. [运行器](agent_eval/gate_runner.py)加载题集和两份配置。每题执行 `--runs` 轮配对试验，基线额外执行 `--aa-runs` 轮。确认预算后才运行。内置 `mock` 直接生成观测值，跳过 Git 和模型调用。
2. [试验执行器](agent_eval/gate_trials.py)通过适配器或[外部脚本](docs/script-runner-and-import.md)运行 Git 任务。脚本从基准提交导出的临时工作区开始。题目描述随请求发送，验收条件留给外层判分器。工作区隔离仍要求脚本、配置和测试来自可信来源。
3. [独立判分器](agent_eval/verifier.py)在另一份干净工作区应用补丁并运行测试。FAIL_TO_PASS 检查目标故障是否修复，PASS_TO_PASS 检查原有行为是否保留。缺失或跳过的测试不能作为新增回归的证据。

## 轨迹与归因

OpenHarness v0.4.0 使用 StandardTrajectory 2.1 契约。[OpenHarness 适配器](agent_eval/adapters/openharness.py)的 2.0 投影把内核字段保存在 `metadata.openharness_kernel`。门禁也直接读取 `kernel_protection`。报告优先使用轨迹提供的 `harness_config_summary` 比较两臂有效配置，同一臂的摘要必须一致。轨迹缺少摘要时可使用配置或快照包提供的摘要。

[失败归因](agent_eval/attribution.py)读取工具结果中的九类 `error_class` 或 `tool_error_classes` 汇总。失败分为 `environment`、`harness`、`model` 和 `unknown`。一次短超时后仍能继续工作，不能仅据此把解题失败归咎于环境。缺少分类证据时，启发式结果标为低置信度。[轨迹导入器](agent_eval/trajectory_importer.py)只转换证据，导入日志本身不会触发判分。

## 判定与产物

[判定引擎](agent_eval/verdict.py)接收 `TrialRecord` 和可选的 `VerdictConfig`。CLI 将 holdout 和 hard_holdout 合并为盲测集，在报告中保留原始分组。Dev 只供诊断。环境故障、缺轮或不可判分会让两臂同时剔除整题。覆盖率达标后，先检查回归及成本风险，再检查收益。判定细节和历史案例见[回放对照表](docs/replay-verdicts.md)。

`verdict.json` 保存逐轮证据、逐题差异和判定理由。[离线报告](agent_eval/html_report.py)从同一份数据生成。门禁只给出结论和退出码，是否部署由调用方决定。[GitHub Action](docs/ci-and-action.md)允许调用方指定证据不足时的处理方式。

## OpenHarness 快照包

[快照导出器](agent_eval/openharness_bundle.py)接受目标路径，默认生成目录包。传入 `archive=True` 或使用 `.zip` 后缀可生成 ZIP 文件。基础包包含策略、经验和清单，可按需附带工具、钩子和路由清单。

| 包内文件 | 文件角色与内容 | 部署到工作区 |
| --- | --- | --- |
| `policy.toml` | 角色为 `policy`，包含 `preset`、`[experience]` 和可选的 `[runtime]` | `.openharness.toml`，部署时可附加 `[telemetry]` |
| `experiences.jsonl` | 角色为 `experiences`，每行一条经验 | `.openharness/experiences.jsonl` |
| `manifest.json` | 记录版本、谱系、准入证据和文件摘要 | `.openharness/manifest.json` |
| `tools_manifest.json`（可选） | 角色为 `tools_manifest`，封装工具源码、摘要、作用域和自测记录 | `.openharness/tools/manifest.json` 和对应的 Python 或 Shell 脚本，权限均为 0644 |
| `hooks_manifest.json`（可选） | 钩子源码、触发阶段、优先级和超时 | `.openharness/hooks/` 中的清单和脚本 |
| `routing_manifest.json`（可选） | 快照库的选择规则 | 由快照库读取，单包部署时不写入工作区 |

`openharness doctor --bundle generation.openharness --format json` 和 `openharness serve --bundle generation.openharness` 直接读取目录包。ZIP 交给这两个命令前需先解压。v2 清单顶层只含以下 12 个字段。

| 字段 | 约束 |
| --- | --- |
| `schema_version` | 新写入 `openharness.bundle.v2`。旧 `openharness.bundle.v1` 缺少父摘要时视为创世，缺少作用域时用 `domain` |
| `bundle_id`、`version`、`domain`、`preset`、`issuer`、`created_at_ms` | 标识包、版本、应用领域、预设、发布方与毫秒时间戳。Agent-Eval 写入 `issuer = "agent-eval"` |
| `parent_sha256` | 必填，初始快照取 JSON null，其他值为 64 位小写十六进制 |
| `domain_scope` | 必填，匹配 `^[a-z0-9][a-z0-9/_-]{0,63}$`，例如 `coding/python` |
| `gate_summary` | 记录晋级结果与聚合指标。导出器将 Dev 与 Hard-Holdout 的 `scorecards`、来源 `source_trace_ids`、经验数 `experience_count`、扫描结果 `zero_secret_scan` 和工作区遥测地址 `langfuse_host` 保存在这里 |
| `files` | 有序数组。每项含相对路径 `path`、角色 `role`、字节数 `bytes` 和文件内容的 `sha256` |
| `bundle_sha256` | 对 `files` 做规范 JSON 编码后取 SHA-256。对象键排序、UTF-8、无额外空白与尾换行，保持数组顺序 |

`files` 按顺序列出策略、经验库和可选的清单。`bundle_sha256` 只覆盖这些文件描述符，清单中的谱系和准入信息需通过可信来源确认。Dev 经验先经 [提炼与清洗](agent_eval/experience_miner.py)，留出题不得作为来源。

`openharness.tools_manifest.v1` 最多容纳 32 个具名工具。导入与导出都核对每份源码的 SHA-256、32 KiB 上限、自测标志并扫描密钥。包内禁止裸脚本和可执行文件。部署时备份整个工具目录，在目录锁内切换已暂存的工具集。回档重建原有目录，删除子代新增或改写的脚本。

部署先验包并备份工作区原字节。持有目录锁时按顺序用临时文件和 `os.replace` 更新 `.openharness/experiences.jsonl`、`.openharness/manifest.json` 和 `.openharness.toml`，发生异常则逆序恢复。原子性是单文件替换和协作方加锁的事务边界。无锁读者跨多个文件读取时须避开切换窗口。不会覆盖项目根目录自己的 `manifest.json`。

```python
from agent_eval.openharness_bundle import deploy_openharness_bundle, rollback_openharness_bundle, verify_openharness_bundle

manifest = verify_openharness_bundle("generation.openharness")
backup = deploy_openharness_bundle("generation.openharness", "workspace")
# 当外层验证判定需要撤销这次部署时执行
rollback_openharness_bundle("workspace", backup)
```

## 历史模块

Web 控制台、Pi 本地插件同步与跨局考卷的实现和协议保留在 [v2-archive](https://github.com/LianWeiSQ/agent-eval/tree/v2-archive)。[早期服务架构](docs/ARCHITECTURE.md)记录旧的批量任务和审核流程。
