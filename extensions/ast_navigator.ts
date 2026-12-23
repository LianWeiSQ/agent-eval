/**
 * ast_navigator.ts — 符号与调用链精准定位插件
 *
 * 向 Pi 注册三个轻量高信噪比代码导航工具：
 * 1. locate_symbol: 基于 Python AST + 文本回退定位类/函数/方法定义文件、起止行号与签名
 * 2. find_callers:  基于 Python AST 检索目标符号在仓库内的调用点与导入位置
 * 3. file_outline:  提取单个源码文件的类/方法/函数层级大纲与精确行号区间，替代盲目全文件 cat/read
 *
 * 支持通过环境变量 AE_PLUGIN_CONFIG_JSON 传入可调阈值参数：
 *   { "ast_navigator": { "max_results": 35, "max_files_scanned": 1200 } }
 */

import * as fs from "node:fs";
import * as path from "node:path";
import type { ExtensionAPI } from "@mariozechner/pi-coding-agent";
import { Type } from "typebox";

interface AstNavigatorConfig {
	max_results: number;
	max_files_scanned: number;
}

function loadConfig(): AstNavigatorConfig {
	const defaults: AstNavigatorConfig = {
		max_results: 35,
		max_files_scanned: 1500,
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
		const cfg = parsed?.plugin_params?.ast_navigator ?? parsed?.ast_navigator;
		if (cfg && typeof cfg === "object") {
			return {
				max_results: Number(cfg.max_results) > 0 ? Number(cfg.max_results) : defaults.max_results,
				max_files_scanned:
					Number(cfg.max_files_scanned) > 0 ? Number(cfg.max_files_scanned) : defaults.max_files_scanned,
			};
		}
	} catch {
		// 配置解析异常时回退默认阈值
	}
	return defaults;
}

const PY_AST_HELPER = `
import ast, json, os, re, sys

mode = sys.argv[1]
payload = json.loads(sys.argv[2])
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "build", "dist", "node_modules", ".tox", ".eggs"}

def iter_py_files(root_dir, limit):
    if os.path.isfile(root_dir):
        yield root_dir
        return
    count = 0
    for dp, dns, fns in os.walk(root_dir):
        dns[:] = sorted(d for d in dns if d not in SKIP_DIRS and not d.startswith(".pytest"))
        for fn in sorted(fns):
            if fn.endswith(".py"):
                yield os.path.join(dp, fn)
                count += 1
                if count >= limit:
                    return

def format_args(args_node):
    names = [a.arg for a in getattr(args_node, "posonlyargs", [])]
    names += [a.arg for a in getattr(args_node, "args", [])]
    if getattr(args_node, "vararg", None):
        names.append("*" + args_node.vararg.arg)
    names += [a.arg for a in getattr(args_node, "kwonlyargs", [])]
    if getattr(args_node, "kwarg", None):
        names.append("**" + args_node.kwarg.arg)
    return ", ".join(names[:8]) + (", ..." if len(names) > 8 else "")

if mode == "locate_symbol":
    query = payload["symbol"].strip()
    target_path = payload.get("path") or "."
    kind_filter = payload.get("kind") or "any"
    max_res = int(payload.get("max_results", 35))
    max_files = int(payload.get("max_files", 1500))
    exact_hits = []
    fuzzy_hits = []
    q_low = query.lower()

    for fpath in iter_py_files(target_path, max_files):
        rel = os.path.relpath(fpath, ".")
        try:
            src = open(fpath, "r", encoding="utf-8", errors="replace").read()
            tree = ast.parse(src, filename=rel)
        except Exception:
            continue

        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                if kind_filter in ("any", "class"):
                    end_ln = getattr(node, "end_lineno", node.lineno)
                    bases = ", ".join(ast.unparse(b) for b in node.bases[:3]) if hasattr(ast, "unparse") else ""
                    doc = (ast.get_docstring(node) or "").splitlines()
                    doc1 = f"  # {doc[0][:70]}" if doc else ""
                    entry = f"{rel}:{node.lineno}-{end_ln} | class {node.name}({bases}){doc1}"
                    if node.name == query:
                        exact_hits.append(entry)
                    elif q_low in node.name.lower():
                        fuzzy_hits.append(entry)
                if kind_filter in ("any", "method", "function"):
                    for item in node.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            end_ln = getattr(item, "end_lineno", item.lineno)
                            sig = format_args(item.args)
                            qual = f"{node.name}.{item.name}"
                            entry = f"{rel}:{item.lineno}-{end_ln} | method {qual}({sig})"
                            if item.name == query or qual == query:
                                exact_hits.append(entry)
                            elif q_low in item.name.lower() or q_low in qual.lower():
                                fuzzy_hits.append(entry)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and kind_filter in ("any", "function"):
                end_ln = getattr(node, "end_lineno", node.lineno)
                sig = format_args(node.args)
                doc = (ast.get_docstring(node) or "").splitlines()
                doc1 = f"  # {doc[0][:70]}" if doc else ""
                entry = f"{rel}:{node.lineno}-{end_ln} | def {node.name}({sig}){doc1}"
                if node.name == query:
                    exact_hits.append(entry)
                elif q_low in node.name.lower():
                    fuzzy_hits.append(entry)

    combined = (exact_hits + fuzzy_hits)[:max_res]
    if not combined:
        print(f"未找到匹配 '{query}' 的 Python 类或函数定义。请尝试缩短关键词或指定子目录。")
    else:
        print(f"共定位到 {len(combined)} 处符号定义（精确匹配 {len(exact_hits)} 处）：")
        for line in combined:
            print("  " + line)

elif mode == "find_callers":
    symbol = payload["symbol"].strip().split(".")[-1]
    target_path = payload.get("path") or "."
    max_res = int(payload.get("max_results", 35))
    max_files = int(payload.get("max_files", 1500))
    call_hits = []
    import_hits = []

    for fpath in iter_py_files(target_path, max_files):
        rel = os.path.relpath(fpath, ".")
        try:
            src = open(fpath, "r", encoding="utf-8", errors="replace").read()
            if symbol not in src:
                continue
            lines = src.splitlines()
            tree = ast.parse(src, filename=rel)
        except Exception:
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                matched = (isinstance(fn, ast.Name) and fn.id == symbol) or (isinstance(fn, ast.Attribute) and fn.attr == symbol)
                if matched and hasattr(node, "lineno"):
                    ln = node.lineno
                    snippet = lines[ln - 1].strip()[:120] if 1 <= ln <= len(lines) else ""
                    call_hits.append(f"{rel}:{ln} | [调用] {snippet}")
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name == symbol or alias.asname == symbol:
                        ln = getattr(node, "lineno", 1)
                        snippet = lines[ln - 1].strip()[:120] if 1 <= ln <= len(lines) else ""
                        import_hits.append(f"{rel}:{ln} | [导入] {snippet}")
        if len(call_hits) >= max_res:
            break

    merged = (call_hits + import_hits)[:max_res]
    if not merged:
        print(f"未在 {target_path} 下检索到 '{symbol}' 的 AST 调用或导入点。")
    else:
        print(f"'{symbol}' 调用链检索结果（调用点 {len(call_hits)} 处，展示前 {len(merged)} 处）：")
        for item in merged:
            print("  " + item)

elif mode == "file_outline":
    fpath = payload["file_path"]
    if not os.path.isfile(fpath):
        print(f"文件不存在：{fpath}")
        sys.exit(0)
    src = open(fpath, "r", encoding="utf-8", errors="replace").read()
    total_lines = len(src.splitlines())
    try:
        tree = ast.parse(src, filename=fpath)
    except SyntaxError as exc:
        print(f"Python 语法错误 ({fpath}:{exc.lineno}): {exc.msg}")
        sys.exit(0)

    out = [f"文件大纲: {fpath} (共 {total_lines} 行)"]
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            end_ln = getattr(node, "end_lineno", node.lineno)
            out.append(f"  [{node.lineno}-{end_ln}] class {node.name}")
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    sub_end = getattr(sub, "end_lineno", sub.lineno)
                    out.append(f"    [{sub.lineno}-{sub_end}] def {sub.name}({format_args(sub.args)})")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            end_ln = getattr(node, "end_lineno", node.lineno)
            out.append(f"  [{node.lineno}-{end_ln}] def {node.name}({format_args(node.args)})")
    if len(out) == 1:
        out.append("  (无顶层类或函数定义)")
    print("\\n".join(out[:120]))
`;

export default function astNavigatorExtension(pi: ExtensionAPI): void {
	const cfg = loadConfig();

	pi.registerTool({
		name: "locate_symbol",
		label: "Locate Symbol (AST)",
		description:
			"Locate Python class, function, or method definitions via AST with exact file paths, start-end line numbers, and parameter signatures.",
		promptSnippet: "Locate exact class/function/method definitions and line ranges via Python AST",
		promptGuidelines: [
			"Prefer locate_symbol and file_outline before running broad grep or reading entire large files.",
			"Once locate_symbol gives start-end lines, read only that slice with read(path, offset, limit).",
		],
		parameters: Type.Object({
			symbol: Type.String({ description: "Class, function, or method name (exact or substring), e.g. 'compute_bill' or 'Session.request'" }),
			path: Type.Optional(Type.String({ description: "Optional subdirectory or file path to restrict search (default: '.')" })),
			kind: Type.Optional(Type.String({ description: "Optional filter: 'any' | 'class' | 'function' | 'method'" })),
		}),
		async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
			const payload = JSON.stringify({
				symbol: params.symbol,
				path: params.path || ".",
				kind: params.kind || "any",
				max_results: cfg.max_results,
				max_files: cfg.max_files_scanned,
			});
			const res = await pi.exec("python3", ["-c", PY_AST_HELPER, "locate_symbol", payload], {
				cwd: ctx.cwd,
				timeout: 12000,
			});
			const text = (res.stdout || res.stderr || "无输出").trim();
			return {
				content: [{ type: "text", text }],
				details: {
					ae_plugin: "ast_navigator",
					ae_action: "locate_symbol",
					symbol: params.symbol,
					exit_code: res.code,
				},
			};
		},
	});

	pi.registerTool({
		name: "find_callers",
		label: "Find Callers (AST)",
		description:
			"Find call sites and import sites of a Python function, method, or class across the repository using AST.",
		promptSnippet: "Find where a function/method/class is called or imported across the repo",
		parameters: Type.Object({
			symbol: Type.String({ description: "Function, method, or class name to trace callers for" }),
			path: Type.Optional(Type.String({ description: "Optional subdirectory to restrict caller search (default: '.')" })),
		}),
		async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
			const payload = JSON.stringify({
				symbol: params.symbol,
				path: params.path || ".",
				max_results: cfg.max_results,
				max_files: cfg.max_files_scanned,
			});
			const res = await pi.exec("python3", ["-c", PY_AST_HELPER, "find_callers", payload], {
				cwd: ctx.cwd,
				timeout: 12000,
			});
			const text = (res.stdout || res.stderr || "无输出").trim();
			return {
				content: [{ type: "text", text }],
				details: {
					ae_plugin: "ast_navigator",
					ae_action: "find_callers",
					symbol: params.symbol,
					exit_code: res.code,
				},
			};
		},
	});

	pi.registerTool({
		name: "file_outline",
		label: "File Outline (AST)",
		description:
			"List all classes, methods, and functions with exact [start-end] line numbers in a Python source file without dumping its full body.",
		promptSnippet: "Get structural class/method/function outline and line ranges of a Python file",
		parameters: Type.Object({
			file_path: Type.String({ description: "Relative path to the Python file, e.g. 'requests/models.py'" }),
		}),
		async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
			const payload = JSON.stringify({ file_path: params.file_path });
			const res = await pi.exec("python3", ["-c", PY_AST_HELPER, "file_outline", payload], {
				cwd: ctx.cwd,
				timeout: 8000,
			});
			const text = (res.stdout || res.stderr || "无输出").trim();
			return {
				content: [{ type: "text", text }],
				details: {
					ae_plugin: "ast_navigator",
					ae_action: "file_outline",
					file_path: params.file_path,
					exit_code: res.code,
				},
			};
		},
	});
}
