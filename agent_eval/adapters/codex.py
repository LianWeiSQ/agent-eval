from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from ..trajectory import parse_codex_jsonl_to_standard_trajectory
from .base import JsonCliAdapter

DEFAULT_CODEX_BIN = os.environ.get("CODEX_BIN") or shutil.which("codex") or str(Path.home() / ".local" / "bin" / "codex")


class CodexAdapter(JsonCliAdapter):
    """外部标杆引擎：封装 codex exec --json 非交互执行与 git diff 提取。"""

    engine_type = "codex"

    def _binary(self, snapshot: dict[str, Any] | None = None) -> str:
        extra = (snapshot or {}).get("extra_config") or {}
        configured = str(extra.get("binary_path") or "").strip()
        if configured and Path(configured).is_file():
            return configured
        if Path(DEFAULT_CODEX_BIN).is_file():
            return DEFAULT_CODEX_BIN
        return shutil.which("codex") or DEFAULT_CODEX_BIN

    def probe_health(self) -> dict[str, Any]:
        codex_bin = self._binary()
        if not Path(codex_bin).is_file():
            return {
                "engine_type": self.engine_type,
                "ready": False,
                "binary_path": codex_bin,
                "auth_present": False,
                "version": "",
                "message": "本机未找到 codex CLI 可执行文件",
            }
        try:
            proc = subprocess.run([codex_bin, "--version"], capture_output=True, text=True, timeout=8, check=False)
            ver = (proc.stdout or proc.stderr or "").strip().splitlines()[0] if (proc.stdout or proc.stderr) else "installed"
            bin_ok = proc.returncode == 0
        except (OSError, subprocess.SubprocessError) as exc:
            return {
                "engine_type": self.engine_type,
                "ready": False,
                "binary_path": codex_bin,
                "auth_present": False,
                "version": "",
                "message": f"codex CLI 启动失败：{exc}",
            }
        # 仅检查路径是否存在布尔值，绝不读取 auth.json 文件内容！
        codex_home = self.config_dir()
        auth_present = (codex_home / "auth.json").is_file() or (codex_home / "config.toml").is_file()
        return {
            "engine_type": self.engine_type,
            "ready": bin_ok and auth_present,
            "binary_path": codex_bin,
            "auth_present": auth_present,
            "version": ver[:80],
            "message": f"Codex 引擎就绪 ({ver[:32]})" if (bin_ok and auth_present) else f"Codex CLI 已安装 ({ver[:32]})，待配置本地登录态",
        }

    parse_trajectory = staticmethod(parse_codex_jsonl_to_standard_trajectory)
    provider_keys = ("CODEX_HOME",)

    def config_dir(self) -> Path:
        return Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")

    def build_cli_command(self, binary: str, model_id: str, prompt: str, workdir: Path) -> list[str]:
        short_model = model_id.split("/", 1)[1] if model_id.startswith("openai/") else model_id
        cmd = [
            binary,
            "exec",
            "--json",
            "--ephemeral",
            "--dangerously-bypass-approvals-and-sandbox",
            "-C",
            str(workdir),
        ]
        if short_model and short_model != "default":
            cmd.extend(["-c", f'model="{short_model}"'])
        cmd.append(prompt)
        return cmd
