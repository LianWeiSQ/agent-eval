import type { ExtensionAPI } from "@mariozechner/pi-coding-agent";

export default function (pi: ExtensionAPI): void {
  // 记录编辑版本与最近一次成功验证版本，用于阻止“改完不测就结束”
  let editSeq = 0;
  let verifiedSeq = -1;
  const cmdCounts = new Map<string, number>();

  // 识别编辑类工具与验证类命令
  const isEditTool = (name: string) => /^(edit|write|multi_edit|apply_patch)$/i.test(name);
  const isVerifyCmd = (cmd: string) =>
    /(pytest|unittest|nosetests|tox|npm\s+(run\s+)?test|yarn\s+test|pnpm\s+test|go\s+test|cargo\s+test|make\s+(test|check)|git\s+diff\s+--check|compileall)/i.test(cmd);
  const norm = (s: string) => s.replace(/\s+/g, " ").trim();

  // 拦截重复命令死循环，以及编辑后清空重复计数
  pi.on("tool_call", async (event, ctx) => {
    const name = String(event.toolName || "");
    if (isEditTool(name)) {
      editSeq++;
      verifiedSeq = -1;
      cmdCounts.clear();
      return;
    }
    if (name !== "bash") return;
    const cmd = String((event.input as any)?.command || "");
    const sig = norm(cmd);
    if (!sig) return;
    const n = (cmdCounts.get(sig) || 0) + 1;
    cmdCounts.set(sig, n);
    // 同一命令连续重复执行且期间未发生编辑时，阻止继续刷屏/重复报错
    if (n >= 2) {
      return {
        block: true,
        reason: "[AE:cand_guard:block] 检测到重复命令执行，已阻止以避免重复报错死循环；请先总结问题或编辑代码后再重试。",
      };
    }
  });

  // 截断超长工具输出，避免淹没上下文；同时记录成功的测试验证
  pi.on("tool_result", async (event, ctx) => {
    const content = Array.isArray(event.content) ? event.content : [];
    const text = content
      .filter((c: any) => c && c.type === "text")
      .map((c: any) => String(c.text || ""))
      .join("\n");

    if (event.toolName === "bash" && text) {
      const cmd = String((event.input as any)?.command || "");
      const code = (event.details as any)?.exitCode ?? (event.details as any)?.code;
      const ok = event.isError !== true && (code === undefined || code === 0);
      if (ok && isVerifyCmd(cmd)) verifiedSeq = editSeq;
    }

    if (text.length > 12000) {
      const head = text.slice(0, 5000);
      const tail = text.slice(-3000);
      const marker = `\n\n[AE:cand_guard:truncated] 输出过长(${text.length} 字符)，已保留首尾，请缩小命令输出范围。\n\n`;
      return {
        content: [{ type: "text", text: head + marker + tail }],
        details: { ae_plugin: "output_loop_guard", ae_action: "truncate_long_output" },
      };
    }
  });

  // 结束时若存在未验证编辑，阻止直接收尾并要求先运行测试/校验
  pi.on("agent_before_settle", async () => {
    if (editSeq > 0 && verifiedSeq !== editSeq) {
      return {
        block: true,
        reason: "[AE:cand_guard:block] 检测到代码修改后尚未运行测试/校验，请先执行相关测试（如 pytest / python -m pytest）再结束。",
      };
    }
  });
}
