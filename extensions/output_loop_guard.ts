/**
 * output_loop_guard.ts — 长输出智能折叠与重复失败熔断插件
 *
 * 1. 超长工具输出智能折叠（阈值可配）：
 *    当工具返回超过 max_output_lines 或 max_output_chars 时，保留头部、尾部及包含
 *    Traceback / Error / FAILED / AssertionError / assert 的关键诊断行，折叠中间低信噪比内容，
 *    并提示通过 read(path, offset, limit) 或 file_outline 精确读取。
 * 2. 连续重复失败熔断与全盘扫描拦截（阈值可配）：
 *    监测相同命令/相同编辑参数的重复报错，达到 repeat_failure_limit 时直接在 tool_call 阶段熔断拦截，
 *    强制模型切换排查路径，避免原地死循环烧光轮次与 Token。
 */

import * as fs from "node:fs";
import * as path from "node:path";
import type { ExtensionAPI } from "@mariozechner/pi-coding-agent";

interface OutputLoopGuardConfig {
	max_output_lines: number;
	max_output_chars: number;
	head_lines: number;
	tail_lines: number;
	max_diag_lines: number;
	repeat_failure_limit: number;
	no_edit_explore_limit: number;
}

function loadConfig(): OutputLoopGuardConfig {
	const defaults: OutputLoopGuardConfig = {
		max_output_lines: 95,
		max_output_chars: 5600,
		head_lines: 20,
		tail_lines: 25,
		max_diag_lines: 25,
		repeat_failure_limit: 2,
		no_edit_explore_limit: 999,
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
		const cfg = parsed?.plugin_params?.output_loop_guard ?? parsed?.output_loop_guard;
		if (cfg && typeof cfg === "object") {
			return {
				max_output_lines: Number(cfg.max_output_lines) > 20 ? Number(cfg.max_output_lines) : defaults.max_output_lines,
				max_output_chars: Number(cfg.max_output_chars) > 800 ? Number(cfg.max_output_chars) : defaults.max_output_chars,
				head_lines: Number(cfg.head_lines) > 0 ? Number(cfg.head_lines) : defaults.head_lines,
				tail_lines: Number(cfg.tail_lines) > 0 ? Number(cfg.tail_lines) : defaults.tail_lines,
				max_diag_lines: Number(cfg.max_diag_lines) > 0 ? Number(cfg.max_diag_lines) : defaults.max_diag_lines,
				repeat_failure_limit:
					Number(cfg.repeat_failure_limit) >= 1 ? Number(cfg.repeat_failure_limit) : defaults.repeat_failure_limit,
				no_edit_explore_limit:
					Number(cfg.no_edit_explore_limit) >= 4 ? Number(cfg.no_edit_explore_limit) : defaults.no_edit_explore_limit,
			};
		}
	} catch {
		// 回退默认配置
	}
	return defaults;
}

const DIAG_LINE_RE =
	/(Traceback|Error:|Exception:|AssertionError|FAILED|ERROR\b|\bassert\b|short test summary|^\s*E\s+|File ".*", line \d+)/;

const ROOT_SCAN_RE = /^\s*(find\s+\/(\s|$)|grep\s+-r.*\s\/(\s|$)|ls\s+-R\s+\/)/;

function callSignature(toolName: string, input: Record<string, unknown> | undefined): string {
	const obj = input || {};
	if (toolName === "bash") {
		const cmd = String(obj.command || "").trim().replace(/\s+/g, " ");
		return `bash:${cmd}`;
	}
	if (toolName === "edit" || toolName === "write" || toolName === "read") {
		const p = String(obj.path || obj.file_path || "");
		const offset = obj.offset ?? "";
		const limit = obj.limit ?? "";
		const oldHead = String(obj.oldText || "").slice(0, 80);
		return `${toolName}:${p}:${offset}:${limit}:${oldHead}`;
	}
	return `${toolName}:${JSON.stringify(obj).slice(0, 160)}`;
}

function foldLongOutput(text: string, cfg: OutputLoopGuardConfig): {
	folded: boolean;
	output: string;
	originalLines: number;
	keptLines: number;
	savedChars: number;
} {
	const lines = text.split("\n");
	const overLines = lines.length > cfg.max_output_lines;
	const overChars = text.length > cfg.max_output_chars;
	if (!overLines && !overChars) {
		return {
			folded: false,
			output: text,
			originalLines: lines.length,
			keptLines: lines.length,
			savedChars: 0,
		};
	}

	const head = lines.slice(0, cfg.head_lines);
	const tailStart = Math.max(cfg.head_lines, lines.length - cfg.tail_lines);
	const middle = lines.slice(cfg.head_lines, tailStart);
	const tail = lines.slice(tailStart);

	const diagPicked: string[] = [];
	for (let i = 0; i < middle.length; i++) {
		const ln = middle[i];
		if (DIAG_LINE_RE.test(ln)) {
			const lineNo = cfg.head_lines + i + 1;
			const formatted = `L${lineNo}: ${ln.slice(0, 220)}`;
			if (diagPicked[diagPicked.length - 1] !== formatted) {
				diagPicked.push(formatted);
			}
			if (diagPicked.length >= cfg.max_diag_lines) break;
		}
	}

	const omittedCount = Math.max(0, middle.length - diagPicked.length);
	const sections: string[] = [];
	sections.push(...head.map((l) => l.slice(0, 260)));
	if (omittedCount > 0 || diagPicked.length > 0) {
		sections.push(
			`\n... [AE:output_loop_guard:fold 已折叠中间 ${omittedCount} 行低信噪比输出，提取 ${diagPicked.length} 行关键报错/断言诊断] ...`,
		);
		if (diagPicked.length > 0) {
			sections.push(...diagPicked);
			sections.push("... [关键诊断提取结束，以下为输出尾部] ...\n");
		}
	}
	sections.push(...tail.map((l) => l.slice(0, 260)));

	let joined = sections.join("\n");
	if (joined.length > cfg.max_output_chars) {
		const half = Math.floor(cfg.max_output_chars / 2) - 90;
		joined =
			joined.slice(0, half) +
			`\n... [AE:output_loop_guard:fold 超长单行二次截断，共省去 ${text.length - cfg.max_output_chars} 字符] ...\n` +
			joined.slice(-half);
	}
	joined +=
		`\n[output_loop_guard 提示] 原输出 ${lines.length} 行 (${text.length} 字符)。如需精读特定源码段，请用 file_outline 查看行号后调用 read(path, offset, limit)。`;

	const saved = Math.max(0, text.length - joined.length);
	return {
		folded: saved > 0,
		output: joined,
		originalLines: lines.length,
		keptLines: head.length + diagPicked.length + tail.length,
		savedChars: saved,
	};
}

export default function outputLoopGuardExtension(pi: ExtensionAPI): void {
	const cfg = loadConfig();
	const failureCounts = new Map<string, number>();
	let lastSig = "";
	let consecutiveSameCall = 0;
	let consecutiveExploreWithoutEdit = 0;

	pi.on("tool_call", async (event) => {
		if (event.toolName === "bash") {
			const cmd = String((event.input as Record<string, unknown>)?.command || "");
			if (ROOT_SCAN_RE.test(cmd)) {
				return {
					block: true,
					reason:
						"[AE:output_loop_guard:circuit_break] 已拦截根目录全盘扫描命令。请仅在当前仓库相对路径下使用 locate_symbol / find_callers / grep。",
				};
			}
		}

		const sig = callSignature(event.toolName, event.input as Record<string, unknown>);
		if (sig === lastSig) {
			consecutiveSameCall += 1;
		} else {
			lastSig = sig;
			consecutiveSameCall = 1;
		}

		const priorFailures = failureCounts.get(sig) || 0;
		if (priorFailures >= cfg.repeat_failure_limit) {
			return {
				block: true,
				reason: `[AE:output_loop_guard:circuit_break] 相同调用已连续报错 ${priorFailures} 次被熔断拦截。请停止重复执行同一命令/补丁，改用 locate_symbol / file_outline 重新核实定义位置或缩减测试范围。`,
			};
		}
		if (consecutiveSameCall > cfg.repeat_failure_limit + 1) {
			return {
				block: true,
				reason: `[AE:output_loop_guard:circuit_break] 检测到完全相同的工具调用连续重复 ${consecutiveSameCall} 次（原地打转）。请立即切换排查假设或直接对目标源码进行最小修改。`,
			};
		}
	});

	pi.on("tool_result", async (event) => {
		const sig = callSignature(event.toolName, event.input);
		if (event.isError) {
			failureCounts.set(sig, (failureCounts.get(sig) || 0) + 1);
		} else {
			failureCounts.delete(sig);
		}

		if (event.toolName === "edit" || event.toolName === "write") {
			if (!event.isError) {
				consecutiveExploreWithoutEdit = 0;
			}
		} else {
			consecutiveExploreWithoutEdit += 1;
		}

		const textBlocks = (event.content || []).filter((c) => c.type === "text");
		if (textBlocks.length === 0) return;
		const fullText = textBlocks.map((b) => ("text" in b ? b.text : "")).join("\n");

		// 对 read 工具保持更高窗口（3 倍行数与字符上限），绝不截断模型为准备 edit 而精确读取的函数源码段
		const effectiveCfg =
			event.toolName === "read"
				? {
						...cfg,
						max_output_lines: cfg.max_output_lines * 3,
						max_output_chars: cfg.max_output_chars * 3,
						head_lines: cfg.head_lines * 2,
						tail_lines: cfg.tail_lines * 2,
					}
				: cfg;

		const foldRes = foldLongOutput(fullText, effectiveCfg);
		const curFails = failureCounts.get(sig) || 0;

		const extraNotices: string[] = [];
		let actionTag: string | undefined = foldRes.folded ? "fold_output" : undefined;

		if (event.isError && curFails >= cfg.repeat_failure_limit) {
			extraNotices.push(
				`\n[AE:output_loop_guard:loop_warning] 警告：该调用已连续失败 ${curFails} 次，下一次相同调用将被直接熔断！请立即更换排查路径。`,
			);
			actionTag = actionTag ? `${actionTag}+loop_warning` : "loop_warning";
		} else if (consecutiveExploreWithoutEdit === cfg.no_edit_explore_limit) {
			extraNotices.push(
				`\n[AE:output_loop_guard:explore_budget] 提示：已连续执行 ${consecutiveExploreWithoutEdit} 次只读探索仍未修改源码。请收敛定位并尽早对根因文件执行最小 edit，再运行针对性测试验证。`,
			);
			actionTag = actionTag ? `${actionTag}+explore_nudge` : "explore_nudge";
		}

		if (!foldRes.folded && extraNotices.length === 0) {
			return;
		}

		const finalText = foldRes.output + extraNotices.join("");
		const prevDetails =
			event.details && typeof event.details === "object" ? (event.details as Record<string, unknown>) : {};

		return {
			content: [{ type: "text", text: finalText }],
			details: {
				...prevDetails,
				ae_plugin: "output_loop_guard",
				ae_action: actionTag || "guard",
				original_lines: foldRes.originalLines,
				kept_lines: foldRes.keptLines,
				saved_chars: foldRes.savedChars,
			},
		};
	});
}
