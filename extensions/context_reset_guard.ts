/**
 * context_reset_guard.ts — 脏上下文检查点与高噪清理插件
 *
 * 监测单题探索轮次与累计报错数：
 * 1. 当探索轮次达到 dirty_turn_threshold 或累计报错数达到 dirty_error_threshold 时，
 *    在 turn_end 自动生成结构化检查点（汇总已探查文件、已修改文件、已排除报错假设、当前 git status --short）；
 * 2. 在每次请求大模型前的 context 钩子中，自动清理早期高噪音/失败长 toolResult 输出（保留原始题目描述与最近
 *    keep_recent_messages 条活跃上下文完整无损），显著降低后期轮次的上下文污染与 Token 消耗。
 */

import * as fs from "node:fs";
import * as path from "node:path";
import type { ExtensionAPI } from "@mariozechner/pi-coding-agent";

interface ContextResetGuardConfig {
	dirty_turn_threshold: number;
	dirty_error_threshold: number;
	keep_recent_messages: number;
	max_checkpoints: number;
	prune_old_tool_chars: number;
}

function loadConfig(): ContextResetGuardConfig {
	const defaults: ContextResetGuardConfig = {
		dirty_turn_threshold: 16,
		dirty_error_threshold: 3,
		keep_recent_messages: 12,
		max_checkpoints: 2,
		prune_old_tool_chars: 3500,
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
		const cfg = parsed?.plugin_params?.context_reset_guard ?? parsed?.context_reset_guard;
		if (cfg && typeof cfg === "object") {
			return {
				dirty_turn_threshold:
					Number(cfg.dirty_turn_threshold) >= 3 ? Number(cfg.dirty_turn_threshold) : defaults.dirty_turn_threshold,
				dirty_error_threshold:
					Number(cfg.dirty_error_threshold) >= 2 ? Number(cfg.dirty_error_threshold) : defaults.dirty_error_threshold,
				keep_recent_messages:
					Number(cfg.keep_recent_messages) >= 3 ? Number(cfg.keep_recent_messages) : defaults.keep_recent_messages,
				max_checkpoints:
					Number(cfg.max_checkpoints) >= 1 ? Math.min(4, Number(cfg.max_checkpoints)) : defaults.max_checkpoints,
				prune_old_tool_chars:
					Number(cfg.prune_old_tool_chars) >= 200 ? Number(cfg.prune_old_tool_chars) : defaults.prune_old_tool_chars,
			};
		}
	} catch {
		// 回退默认配置
	}
	return defaults;
}

export default function contextResetGuardExtension(pi: ExtensionAPI): void {
	const cfg = loadConfig();
	const inspectedFiles = new Set<string>();
	const editedFiles = new Set<string>();
	const recentErrors: string[] = [];

	let turnCount = 0;
	let errorCount = 0;
	let checkpointCount = 0;
	let lastCheckpointTurn = 0;
	let lastCheckpointErrorCount = 0;

	pi.on("tool_result", async (event) => {
		const p = String(event.input?.path || event.input?.file_path || "").trim();
		if (p) {
			if (event.toolName === "edit" || event.toolName === "write") {
				if (!event.isError) editedFiles.add(p);
			} else {
				inspectedFiles.add(p);
			}
		}
		if (event.isError) {
			errorCount += 1;
			const cmdOrPath = String(event.input?.command || p || event.toolName).slice(0, 90);
			const firstLine = (event.content || [])
				.map((c) => ("text" in c ? c.text : ""))
				.join(" ")
				.replace(/\s+/g, " ")
				.slice(0, 110);
			const entry = `${event.toolName}(${cmdOrPath}) -> ${firstLine}`;
			if (recentErrors[recentErrors.length - 1] !== entry) {
				recentErrors.push(entry);
				if (recentErrors.length > 6) recentErrors.shift();
			}
		}
	});

	pi.on("turn_end", async (event, ctx) => {
		turnCount += 1;
		if (checkpointCount >= cfg.max_checkpoints) return;

		const turnsSinceLast = turnCount - lastCheckpointTurn;
		const errorsSinceLast = errorCount - lastCheckpointErrorCount;
		const isDirty =
			(turnsSinceLast >= cfg.dirty_turn_threshold && errorsSinceLast >= cfg.dirty_error_threshold) ||
			turnsSinceLast >= cfg.dirty_turn_threshold * 2;
		if (!isDirty) {
			return;
		}

		checkpointCount += 1;
		lastCheckpointTurn = turnCount;
		lastCheckpointErrorCount = errorCount;

		const gitStatusRes = await pi.exec("git", ["status", "--short"], {
			cwd: ctx.cwd,
			timeout: 4000,
		});
		const gitStatusText = (gitStatusRes.stdout || "").trim() || "(无未提交改动)";
		const inspectedList = Array.from(inspectedFiles).slice(-12).join(", ") || "(尚未读取具体文件)";
		const editedList = Array.from(editedFiles).join(", ") || "(尚未修改文件)";
		const errDigest = recentErrors.slice(-3).join("\n  - ") || "(无)";

		const checkpointSummary =
			`[AE:context_reset_guard:checkpoint] 脏上下文检查点 #${checkpointCount}（轮次=${turnCount}，累计错误=${errorCount}）：\n` +
			`- 已探查文件: ${inspectedList}\n` +
			`- 已修改文件: ${editedList}\n` +
			`- 最近排除/报错记录:\n  - ${errDigest}\n` +
			`- 当前工作区 git status:\n${gitStatusText}\n` +
			`早期高噪工具输出已从上下文自动折叠清理，请聚焦以上检查点直接收敛最小修复补丁并跑通目标测试。`;

		return {
			entries: [
				...event.entries,
				{
					type: "custom_message",
					customType: "ae_context_reset_guard",
					content: checkpointSummary,
					display: true,
					details: {
						ae_plugin: "context_reset_guard",
						ae_action: "emit_checkpoint",
						checkpoint_index: checkpointCount,
						turn: turnCount,
						cumulative_errors: errorCount,
						inspected_files: Array.from(inspectedFiles).slice(-15),
						edited_files: Array.from(editedFiles),
					},
				},
			],
		};
	});

	pi.on("context", async (event) => {
		if (checkpointCount === 0) {
			return;
		}
		const msgs = event.messages || [];
		if (msgs.length <= cfg.keep_recent_messages + 2) {
			return;
		}

		const cutoff = msgs.length - cfg.keep_recent_messages;
		let prunedCount = 0;
		const preservedTools = new Set(["read", "locate_symbol", "find_callers", "file_outline"]);
		const nextMessages = msgs.map((msg, idx) => {
			// 始终保留首条原始任务提示词与末尾最近 N 条活跃消息，且绝不裁剪源码读取结果
			if (idx === 0 || idx >= cutoff) return msg;
			const anyMsg = msg as unknown as Record<string, unknown>;
			if (anyMsg.role !== "toolResult") return msg;
			if (preservedTools.has(String(anyMsg.toolName || ""))) return msg;
			const content = anyMsg.content;
			if (!Array.isArray(content)) return msg;

			const fullText = content
				.map((blk: any) => (blk && blk.type === "text" && typeof blk.text === "string" ? blk.text : ""))
				.join("\n");
			const limit = anyMsg.isError ? Math.min(cfg.prune_old_tool_chars, 1200) : cfg.prune_old_tool_chars;
			if (fullText.length <= limit) return msg;

			prunedCount += 1;
			const compactText =
				`[AE:context_reset_guard:pruned 早期工具输出已压缩 (${fullText.length} -> 220 字符)] ` +
				fullText.slice(0, 120).replace(/\s+/g, " ") +
				" ... " +
				fullText.slice(-90).replace(/\s+/g, " ");
			return {
				...(anyMsg as object),
				content: [{ type: "text", text: compactText }],
			} as typeof msg;
		});

		if (prunedCount > 0) {
			return { messages: nextMessages };
		}
	});
}
