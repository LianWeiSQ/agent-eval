/**
 * repro_verify_gate.ts — 最小复现与结束前测试自检门禁插件
 *
 * 跟踪会话内文件修改状态（edit / write）与测试执行状态（bash 执行 pytest / unittest / py_compile）：
 * 1. 当模型未产出任何已跟踪源码修改（git diff HEAD 为空）就试图结束时，在 agent_before_settle 拦截并要求落地修改；
 * 2. 当模型修改了 Python 源码但存在 py_compile 语法错误时，自动指出具体语法错误并要求修好再交卷；
 * 3. 当模型修改代码后未执行任何验证测试，或最后一次测试仍处于失败状态就试图提前结束时，自动拦截并要求先跑通相关测试，
 *    有效压降 premature_stop_unverified 与 PASS_TO_PASS 老测试误伤。
 */

import * as fs from "node:fs";
import * as path from "node:path";
import type { ExtensionAPI } from "@mariozechner/pi-coding-agent";

interface ReproVerifyGateConfig {
	max_gate_interceptions: number;
	require_test_after_edit: boolean;
	require_non_empty_diff: boolean;
}

function loadConfig(): ReproVerifyGateConfig {
	const defaults: ReproVerifyGateConfig = {
		max_gate_interceptions: 1,
		require_test_after_edit: true,
		require_non_empty_diff: Boolean(process.env.AE_PLUGIN_CONFIG_JSON),
	};
	let raw = process.env.AE_PLUGIN_CONFIG_JSON;
	if (!raw && typeof __dirname === "string") {
		const cfgFile = path.join(__dirname, "agent_eval_config.json");
		if (fs.existsSync(cfgFile)) {
			try {
				raw = fs.readFileSync(cfgFile, "utf8");
			} catch {
				raw = undefined;
			}
		}
	}
	if (!raw) return defaults;
	try {
		const parsed = JSON.parse(raw);
		const cfg = parsed?.plugin_params?.repro_verify_gate ?? parsed?.repro_verify_gate;
		if (cfg && typeof cfg === "object") {
			return {
				max_gate_interceptions:
					Number(cfg.max_gate_interceptions) >= 0
						? Math.min(4, Number(cfg.max_gate_interceptions))
						: defaults.max_gate_interceptions,
				require_test_after_edit:
					typeof cfg.require_test_after_edit === "boolean"
						? cfg.require_test_after_edit
						: defaults.require_test_after_edit,
				require_non_empty_diff:
					typeof cfg.require_non_empty_diff === "boolean"
						? cfg.require_non_empty_diff
						: defaults.require_non_empty_diff,
			};
		}
	} catch {
		// 回退默认配置
	}
	return defaults;
}

const TEST_COMMAND_RE = /\b(pytest|py\.test|unittest|tox|runtests|py_compile)\b/;

export default function reproVerifyGateExtension(pi: ExtensionAPI): void {
	const cfg = loadConfig();
	const editedFiles = new Set<string>();
	let verifiedSinceLastEdit = false;
	let lastTestFailed = false;
	let lastFailedCommand = "";
	let interceptionCount = 0;

	pi.on("tool_result", async (event) => {
		if ((event.toolName === "edit" || event.toolName === "write") && !event.isError) {
			const filePath = String(event.input?.path || event.input?.file_path || "").trim();
			if (filePath) editedFiles.add(filePath);
			verifiedSinceLastEdit = false;
		} else if (event.toolName === "bash") {
			const cmd = String(event.input?.command || "");
			if (TEST_COMMAND_RE.test(cmd)) {
				verifiedSinceLastEdit = true;
				if (event.isError) {
					lastTestFailed = true;
					lastFailedCommand = cmd.slice(0, 140);
				} else {
					lastTestFailed = false;
					lastFailedCommand = "";
				}
			}
		}
	});

	pi.on("agent_before_settle", async (event, ctx) => {
		if (event.outcome !== "completed") return;
		if (interceptionCount >= cfg.max_gate_interceptions) return;
		if (!cfg.require_non_empty_diff && editedFiles.size === 0) return;

		const diffRes = await pi.exec("git", ["diff", "--name-only", "HEAD"], {
			cwd: ctx.cwd,
			timeout: 5000,
		});
		const changedFiles = (diffRes.stdout || "")
			.split("\n")
			.map((s) => s.trim())
			.filter(Boolean);

		// 门禁 1：拦截空补丁交卷
		if (cfg.require_non_empty_diff && changedFiles.length === 0) {
			interceptionCount += 1;
			return {
				entries: [
					...event.entries,
					{
						type: "custom_message",
						customType: "ae_repro_verify_gate",
						content:
							`[AE:repro_verify_gate:intercept_empty_diff] 自检门禁拦截（第 ${interceptionCount}/${cfg.max_gate_interceptions} 次）：` +
							`当前工作区 git diff HEAD 为空，尚未修改任何已跟踪源码文件。请使用 edit 工具完成最小根因修复并运行相关 pytest 验证后再结束。`,
						display: true,
						details: {
							ae_plugin: "repro_verify_gate",
							ae_action: "intercept_empty_diff",
							interception_index: interceptionCount,
						},
					},
				],
				continue: true,
			};
		}

		// 门禁 2：已修改的 Python 文件语法静态编译校验
		const pyChanged = changedFiles.filter((f) => f.endsWith(".py"));
		if (pyChanged.length > 0) {
			const compileRes = await pi.exec("python3", ["-m", "py_compile", ...pyChanged], {
				cwd: ctx.cwd,
				timeout: 8000,
			});
			if (compileRes.code !== 0) {
				interceptionCount += 1;
				const errSnippet = (compileRes.stderr || compileRes.stdout || "").trim().slice(-600);
				return {
					entries: [
						...event.entries,
						{
							type: "custom_message",
							customType: "ae_repro_verify_gate",
							content:
								`[AE:repro_verify_gate:intercept_syntax_error] 自检门禁拦截（第 ${interceptionCount}/${cfg.max_gate_interceptions} 次）：` +
								`修改后的 Python 文件无法通过 py_compile 语法编译：\n${errSnippet}\n请立即修复语法错误并运行测试验证。`,
							display: true,
							details: {
								ae_plugin: "repro_verify_gate",
								ae_action: "intercept_syntax_error",
								files: pyChanged,
								interception_index: interceptionCount,
							},
						},
					],
					continue: true,
				};
			}
		}

		// 门禁 3：拦截改后未测或最后一次测试仍处于报错状态的交卷动作
		if (cfg.require_test_after_edit && changedFiles.length > 0 && (!verifiedSinceLastEdit || lastTestFailed)) {
			interceptionCount += 1;
			const reasonText = lastTestFailed
				? `最近一次测试命令 (${lastFailedCommand}) 仍处于报错失败状态`
				: `在最近一次修改源码 (${changedFiles.join(", ")}) 后尚未运行任何 pytest / unittest 测试验证`;
			return {
				entries: [
					...event.entries,
					{
						type: "custom_message",
						customType: "ae_repro_verify_gate",
						content:
							`[AE:repro_verify_gate:intercept_unverified] 自检门禁拦截（第 ${interceptionCount}/${cfg.max_gate_interceptions} 次）：` +
							`检测到你${reasonText}。结束前请先用 bash 运行针对性测试（例如相关 test_*.py），确认目标用例通过且未误伤存量测试后再回复 DONE。`,
						display: true,
						details: {
							ae_plugin: "repro_verify_gate",
							ae_action: lastTestFailed ? "intercept_failing_test" : "intercept_unverified_edit",
							files: changedFiles,
							interception_index: interceptionCount,
						},
					},
				],
				continue: true,
			};
		}
	});
}
