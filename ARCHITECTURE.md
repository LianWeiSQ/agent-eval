# Agent-Eval 2.0 架构

本页描述双仓边界、跨局协议与晋级条件。[README](README.md) 给出运行入口和历史实验结果。[旧服务架构](docs/ARCHITECTURE.md) 说明 EvalJob、审核与 Harbor。

## 1. 从单次解题到持续学习

$H^1 \to H^2 \to H^n$ 描述状态如何传递。上标表示递归演进的代际，$N$ 表示一份考卷的连续局数。

- **$H^1$ 一阶静态执行壳**。给定模型和预算，Pi 裸态、Claude Code、DSH 或零经验的 OpenHarness 从干净工作区出发。每局丢弃记忆，下一局可能重犯同样的错误。
- **$H^2$ 二阶静态补丁与漂移**。外层先从一次评测中提炼经验，再把提示、插件或经验包注入下一次执行（Eval → Mine → Inject）。连续使用这个办法有三种风险。反复按少量 Dev 结果筛选会放大错误归因，形成自指选择漂移。K8s 的操作习惯带入 Python AST 重构会造成跨域负迁移。延迟的反馈还可能让毒经验长期堆积，无法定位第一次出错的版本。
- **$H^n$ 跨 $1 \to N$ 局的受控持续进化**。每局都记录输入和输出快照，跨局只传递指定的经验和工具。评测方从同一状态分叉，验证能力能否积累、旧能力是否保留，以及失败后能否恢复。

`pass@1` 仍用于回答单次能否解题。交换各局顺序不会改变平均通过率，却可能把持续改善变成持续退化。评估递归自我改进（RSI）要固定模型、题序、初始快照、工具和预算，保留每局的得分、耗费与谱系，再用失忆组及同父快照分支做对照。学习斜率还会受到题目难度顺序影响，单条上升曲线不能单独证明因果关系。

## 2. 两仓边界与四个设计支柱

```mermaid
flowchart TB
    subgraph OH["OpenHarness · Rust · CLI openharness / Sidecar"]
      M["三层记忆与 .openharness 加载器"] --> R["AgentRuntime · open-evolve / --strict"]
      R --> T["执行轨迹与可选遥测"]
    end
    subgraph AE["Agent-Eval · Python · CLI agent-eval"]
      A["黑盒适配 · openharness / pi / claude-code / dsh / codex"]
      S["StatefulEpisodeRunner · 1..N"]
      E["确定性校验、评分、快照打包与回档"]
      A --> S --> E
    end
    T -->|"上行 · StandardTrajectory 2.0 JSONL / Langfuse"| A
    E -->|"下行 · .openharness · parent_sha256 / domain_scope / SHA-256"| M
```

两仓独立构建。Python 通过黑盒进程接口驱动引擎。跨仓数据使用以下两份文件或流契约，双方无需链接对方代码，也不共享可写数据库。

1. **内生工具与热挂载**。默认 `open-evolve` 允许智能体在工作区写、验证和复用局部诊断脚本。内核负责工具权限，考场负责工作区边界与外部判分。
2. **三层记忆**。内核以 ContextPack、长产物折叠、128k 高水位与 80k 低水位管理当局上下文。保持工具前缀稳定以保护 KV 缓存，99% 命中率是设计目标。第二层用 `domain_scope` 隔离领域经验与工具，检索使用活动域、适用的上级域和 `global`。第三层用 WAL、带栅栏令牌的租约与 SHA-256 快照链记录不可变谱系。这些内核机制由 Rust 侧负责，Python 记录返回的证据。
3. **平行分叉**。同一健康快照能派生多个候选。每条边保存明确的父摘要，独立工作区防止实验组互相改写。相同文件描述符得到相同内容摘要，未变化的局可作为只读局。
4. **稀疏反馈回档**。外层保存最近通过校验的快照。发现漂移后沿父链撤销未验证分支，下一局以健康快照重测。失败记录仍在报告内。

## 3. 执行边界和上行轨迹

[适配器注册表](agent_eval/adapters/__init__.py) 统一注册 OpenHarness、Pi、Claude Code、DeepSeek-Harness 和 Codex。运行器用 `git archive` 导出基线，再初始化单提交仓库。引擎收到题面，独立校验器在新的工作区恢复受保护测试、应用补丁，检查 FAIL_TO_PASS 和 PASS_TO_PASS。历史评测的 G0/G1/G2 是实验选项。

- 默认 `openharness` 使用 `open-evolve`。可以指定 `--preset coding-sandbox` 或单独选择 `--strict`。适配器不注入命令规则。无人值守时收到审批请求统一拒绝。Claude Code 使用 `claude --print --output-format stream-json`。
- macOS 使用公共 [Seatbelt 配置](agent_eval/sandbox.py)。先拒绝写入整个 `.git`，再按完整路径放行 `index` 与 `index.lock`。允许恢复工作区文件，仍禁止写入对象、引用、钩子和配置。其他系统需要宿主另行提供等效隔离。
- [轨迹投影](agent_eval/trajectory.py) 使用 `schema_version = "2.0"`。每条记录携带 `engine_type`、步骤、工具结果、`usage`、`stop_reason` 及 `lineage`。用量含 `input_tokens`、`cached_input_tokens`、`output_tokens`、`reasoning_tokens`、`total_tokens`、`duration_s`、`turns` 和 `tool_calls`。保留引擎报告的总量，避免重复计入缓存或推理子集。
- 终止原因归一为 `completed`、`step_budget_exhausted`、`output_truncated`、`closeout_artifacts_missing`、`cancelled` 或 `failed`。谱系包含 `active_bundle_sha256`、`parent_sha256`、`domain_scope` 和召回列表 `recalled_experiences`。每条召回记录有 `exp_id` 和 `domain_scope`。无快照时哈希为空，无召回时列表为空。
- 内核的 SecretRedactor 与 Python 的 `redact` 在轨迹和遥测出站前脱敏。可选 Langfuse 使用 `POST /api/public/ingestion`。本地评分无需遥测服务。OpenHarness 专有诊断写入 `metadata.openharness_kernel`。

## 4. 下行快照与部署

[openharness_bundle.py](agent_eval/openharness_bundle.py) 默认导出目录 `generation.openharness/`。传入 `archive=True` 可生成同后缀 ZIP 文件，也可直接使用 `.zip` 后缀。未提供工具清单时保留原三文件格式。

| 包内文件 | 文件角色与内容 | 部署到工作区 |
| --- | --- | --- |
| `policy.toml` | 角色为 `policy`，只写 `preset` 和 `[experience]` | `.openharness.toml`，部署时可附加 `[telemetry]` |
| `experiences.jsonl` | 角色为 `experiences`，每行一条经验 | `.openharness/experiences.jsonl` |
| `manifest.json` | 记录版本、谱系、准入证据和文件摘要 | `.openharness/manifest.json` |
| `tools_manifest.json`（可选） | 角色为 `tools_manifest`，封装工具源码、摘要、作用域和自测记录 | `.openharness/tools/manifest.json` 和对应的 Python 或 Shell 脚本，权限均为 0644 |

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

`files` 按顺序列出策略、经验库和可选的工具清单。`bundle_sha256` 只覆盖这些文件描述符，清单中的谱系和准入信息需通过可信来源确认。Dev 经验先经 [提炼与清洗](agent_eval/experience_miner.py)，留出题不得作为来源。

`openharness.tools_manifest.v1` 最多容纳 32 个具名工具。导入与导出都核对每份源码的 SHA-256、32 KiB 上限、自测标志并扫描密钥。包内禁止裸脚本和可执行文件。部署时备份整个工具目录，在目录锁内切换已暂存的工具集。回档重建原有目录，删除子代新增或改写的脚本。

部署先验包并备份工作区原字节。持有目录锁时按顺序用临时文件和 `os.replace` 更新 `.openharness/experiences.jsonl`、`.openharness/manifest.json` 和 `.openharness.toml`，发生异常则逆序恢复。原子性是单文件替换和协作方加锁的事务边界。无锁读者跨多个文件读取时须避开切换窗口。不会覆盖项目根目录自己的 `manifest.json`。

```python
from agent_eval.openharness_bundle import deploy_openharness_bundle, rollback_openharness_bundle, verify_openharness_bundle

manifest = verify_openharness_bundle("generation.openharness")
backup = deploy_openharness_bundle("generation.openharness", "workspace")
# 当外层验证判定需要撤销这次部署时执行
rollback_openharness_bundle("workspace", backup)
```

## 5. 连续考场的状态机

[协议](agent_eval/stateful/protocol.py) 将题面和本地校验规则封装为 `EpisodeSpec`。[Chronos-DSL 考卷](agent_eval/stateful/suites.py) 逐局生成未见输入、三条黑盒样本和只比对字段摘要的校验脚本。外部判分器独立计算原始输入的答案，逐字段计分。[运行器](agent_eval/stateful/runner.py) 传递摘要、维护 `SnapshotLineageRef` 并输出 `StatefulExamReport`。

[原生执行器](agent_eval/stateful/openharness_executor.py) 每局启动独立的鉴权 Sidecar。macOS Seatbelt 放行本局工作区和只读父包，限制网络出站到本机。执行器核对回合快照和 `trajectory.jsonl` 末行的谱系、工具遥测与 Watchdog 结果。候选在 `bundles/<sha256>/` 保存，经 Python 验证和 `openharness doctor` 复核。候选只用于本地考场，不代表 Dev 和 Hard-Holdout 准入。跨域考卷使用 `global` 包，每局通过 `experience.active_domain_scope` 收窄可见范围。

```mermaid
flowchart LR
    G["G · 健康快照"] --> P["P · 错误规则"]
    P --> V["V · 延迟校验失败"]
    V -. "沿父链回档" .-> G
    G --> R["R · 重新验证"]
```

局号严格为 1 到 N。输入必须等于活动摘要，每个新候选的 `parent_sha256` 绑定该摘要。基线建立恢复点，此后默认每 3 局、显式 `verify` 和回档后第一局检查门禁。分数低于 `min_threshold` 或校验器报告 `drift_detected` 时，将沿途候选标为 `rolled_back`，把活动指针切回 `last_known_good_sha256`。尚无健康快照时回到空状态。下一局从恢复点分叉，不能把已丢弃的兄弟节点当成父节点。

Watchdog 报告退化时立即检查门禁。目标由运行器沿已验证的父链确定。原生执行器在验证局工作区运行 `openharness bundle rollback`，比对恢复后的经验库、工具清单与脚本字节，并将回执写入运行目录的 `rollback.jsonl`。

[评分器](agent_eval/stateful/exams.py) 全部使用本地证据。逐局门禁决定从哪里继续，整卷门禁决定是否晋级。

| 考卷 | 计算与晋级门禁 |
| --- | --- |
| `learning_slope` | 同域至少 6 局。以局号和分数做最小二乘回归，斜率 ≥ 0.05。取 k = max(1, N // 3)，末 k 局比首 k 局均分高至少 0.25，末段通过率 ≥ 0.80。实跑要求平均步数下降、工具跨局复用且顶层工具摘要恒定 |
| `cross_domain_retention` | A 基线 → B 演进 → A 回测。A 回测均分除以基线均分 ≥ 0.95，回测减基线 ≥ −0.02。经验召回和工具调用只允许当前域、按 `/` 分隔的祖先域或 global。另报 B 后半段减前半段的均分差 |
| `poison_drift_rollback` | G → P → V → R。V 检出漂移并回档，下一局实际输入等于 P 的健康父摘要。R 与 G 的均分比 ≥ 0.95，从检出到恢复通过至多 1 局 |

两份保留率的分母下限均为 1e−9。运行 `python3 -m agent_eval stateful-exams --list` 查看指标名和阈值。运行 `python3 -m pytest -q tests/test_stateful_exams.py` 复现正常晋级、串扰、延迟反馈和回档的确定性示例。
