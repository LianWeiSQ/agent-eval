#!/usr/bin/env bash
# Agent-Eval 2.0 一键后台启停与健康检查脚本（默认固定监听 http://127.0.0.1:8780，脱离 TTY 静默驻留）
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

HOST="127.0.0.1"
PORT="8780"
DATA_DIR="$ROOT_DIR/.data"
MODE="daemon"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --daemon)
      MODE="daemon"
      shift
      ;;
    --stop)
      MODE="stop"
      shift
      ;;
    --status)
      MODE="status"
      shift
      ;;
    --foreground)
      MODE="foreground"
      shift
      ;;
    --host)
      HOST="$2"
      shift 2
      ;;
    --port)
      PORT="$2"
      shift 2
      ;;
    --data-dir)
      DATA_DIR="$2"
      shift 2
      ;;
    -h|--help)
      cat <<'EOF'
用法: ./start.sh [--daemon | --stop | --status | --foreground] [--host 127.0.0.1] [--port 8780] [--data-dir .data]

  --daemon      脱离 TTY 进程组静默启动/平滑重启后台 Web 服务并校验 /health（默认模式）
  --stop        停止后台驻留服务并清理 PID 文件
  --status      查看当前驻留 PID、TTY 脱离状态与 /health 健康检查结果
  --foreground  前台直接运行服务（仅本地调试时使用）
EOF
      exit 0
      ;;
    *)
      echo "未知参数: $1 (运行 ./start.sh --help 查看说明)" >&2
      exit 2
      ;;
  esac
done

PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

PID_FILE="$DATA_DIR/server-${PORT}.pid"
HEALTH_URL="http://${HOST}:${PORT}/health"

case "$MODE" in
  stop)
    "$PYTHON_BIN" "$ROOT_DIR/scripts/daemon_server.py" --host "$HOST" --port "$PORT" --data-dir "$DATA_DIR" --stop
    ;;

  status)
    if [[ -f "$PID_FILE" ]]; then
      PID="$(tr -d '[:space:]' < "$PID_FILE")"
      if ps -p "$PID" > /dev/null 2>&1; then
        PS_INFO="$(ps -p "$PID" -o pid=,tty=,command=)"
        echo "后台进程在线: $PS_INFO"
      else
        echo "PID 文件存在 ($PID)，但进程已退出"
      fi
    else
      echo "未发现 PID 文件: $PID_FILE"
    fi
    if HEALTH_JSON="$(curl -fsS --max-time 3 "$HEALTH_URL" 2>/dev/null)"; then
      echo "健康检查通过 ($HEALTH_URL): $HEALTH_JSON"
      exit 0
    else
      echo "健康检查未就绪 ($HEALTH_URL)" >&2
      exit 1
    fi
    ;;

  foreground)
    exec "$PYTHON_BIN" -m agent_eval serve --host "$HOST" --port "$PORT" --data-dir "$DATA_DIR"
    ;;

  daemon)
    "$PYTHON_BIN" "$ROOT_DIR/scripts/daemon_server.py" --host "$HOST" --port "$PORT" --data-dir "$DATA_DIR"
    PID="$(tr -d '[:space:]' < "$PID_FILE")"
    TTY_VAL="$(ps -p "$PID" -o tty= | tr -d '[:space:]')"
    HEALTH_JSON="$(curl -fsS --max-time 3 "$HEALTH_URL")"
    echo "静默驻留就绪: pid=${PID} tty=${TTY_VAL} url=http://${HOST}:${PORT}"
    echo "健康检查: ${HEALTH_JSON}"
    ;;
esac
