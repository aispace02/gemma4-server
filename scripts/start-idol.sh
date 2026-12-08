#!/usr/bin/env bash
# Idol (speridlabs/idol) 单图转 3D Gaussian Splat 一键启动与管理脚本
# 默认以后台模式启动官方 Gradio Web UI (0.0.0.0:7860)，同时支持 CLI 批量推理、预下载与状态检查。
set -euo pipefail

SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "$SCRIPT_PATH")"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
IDOL_DIR="$REPO_ROOT/idol-sdk"
VENV_PY="$IDOL_DIR/.venv/bin/python"
RUNNER_PY="$SCRIPT_DIR/idol_runner.py"
ENV_FILE="$IDOL_DIR/.env"
LOG_DIR="$IDOL_DIR/logs"
LOG_FILE="$LOG_DIR/webui.log"
PID_FILE="$LOG_DIR/webui.pid"
OUT_DIR="$IDOL_DIR/outputs"
TMP_DIR="$OUT_DIR/.tmp"

mkdir -p "$LOG_DIR" "$OUT_DIR/webui" "$TMP_DIR"

# 加载本地 .env（保存 HF_TOKEN / HF_HOME，不进入 git）
if [[ -f "$ENV_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$ENV_FILE"
  set +a
fi

export HF_HOME="${HF_HOME:-/mnt/ssd/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TMPDIR="$TMP_DIR"
export TEMP="$TMP_DIR"
export TMP="$TMP_DIR"
export GRADIO_TEMP_DIR="$TMP_DIR"
export PYTHONUNBUFFERED=1

# 避免经由本地代理访问 hf-mirror.com 返回 HTTP 308
if [[ -n "${IDOL_HF_ENDPOINT:-}" ]]; then
  export HF_ENDPOINT="$IDOL_HF_ENDPOINT"
elif [[ -n "${https_proxy:-}${HTTPS_PROXY:-}" ]]; then
  export HF_ENDPOINT="https://huggingface.co"
else
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
fi

# 确保 CUDA 13.2 动态库在搜索路径中
if [[ -d /usr/local/cuda-13.2/lib64 ]]; then
  case ":${LD_LIBRARY_PATH:-}:" in
    *:/usr/local/cuda-13.2/lib64:*) ;;
    *) export LD_LIBRARY_PATH="/usr/local/cuda-13.2/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
  esac
fi

HOST="${IDOL_HOST:-0.0.0.0}"
PORT="${IDOL_PORT:-7860}"
START_TIMEOUT="${IDOL_START_TIMEOUT:-300}"
NO_OPTIMIZE=""
MODE="bg"
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Idol (speridlabs/idol) 一键启动与管理脚本

用法:
  scripts/start-idol.sh [选项]                后台启动 Gradio Web UI (默认 0.0.0.0:7860)
  scripts/start-idol.sh --fg [选项]           前台启动 Gradio Web UI（实时输出日志，Ctrl+C 停止）
  scripts/start-idol.sh --cli [CLI参数...]    运行命令行推理（生成 .ply / _input.png / _camera.json）
  scripts/start-idol.sh --prefetch [参数...]  预下载 Idol 主权重与 FLUX.2 VAE（ModelScope 镜像加速）
  scripts/start-idol.sh --status | --check    查看 Web UI 状态、内存余量与模型/Token 权限检查
  scripts/start-idol.sh --logs                跟踪查看 Web UI 运行日志
  scripts/start-idol.sh --stop                停止后台 Web UI
  scripts/start-idol.sh --restart [选项]      重启后台 Web UI
  scripts/start-idol.sh -h | --help           显示此帮助信息

Web UI 常用选项:
  --host <IP>        监听地址（默认 0.0.0.0）
  --port <PORT>      监听端口（默认 7860）
  --no-optimize      关闭 torch.compile / cuDNN SDPA 优化（改用 eager 模式）

CLI 常用示例:
  scripts/start-idol.sh --cli --image photo.jpg --mode real
  scripts/start-idol.sh --cli --image idol-sdk/demo/examples/obj-backpack.webp --steps 50 --num_gaussians 262144
  scripts/start-idol.sh --cli --image ./renders/ --mode synthetic --out idol-sdk/outputs/batch

其他常用示例:
  scripts/start-idol.sh --prefetch --source auto
  scripts/start-idol.sh --port 7861
  idol-sdk/start.sh --status
EOF
}

require_env() {
  if [[ ! -x "$VENV_PY" ]]; then
    echo "错误: 未找到虚拟环境 Python: $VENV_PY" >&2
    exit 1
  fi
  if [[ ! -f "$RUNNER_PY" ]]; then
    echo "错误: 未找到运行器脚本: $RUNNER_PY" >&2
    exit 1
  fi
}

is_running() {
  if [[ -f "$PID_FILE" ]]; then
    local pid
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      echo "$pid"
      return 0
    fi
  fi
  return 1
}

mem_available_gib() {
  awk '/^MemAvailable:/ { printf "%.1f", $2 / 1024 / 1024 }' /proc/meminfo 2>/dev/null || echo "?"
}

warn_memory_headroom() {
  local avail_kb
  avail_kb="$(awk '/^MemAvailable:/ { print $2 }' /proc/meminfo 2>/dev/null || echo 0)"
  if (( avail_kb > 0 && avail_kb < 10485760 )); then
    local avail_gib
    avail_gib="$(mem_available_gib)"
    echo "警告: 当前系统可用内存仅 ${avail_gib} GiB（低于 10 GiB 建议余量），Idol 峰值约需 7.2 GiB。" >&2
  fi
  if command -v docker >/dev/null 2>&1; then
    local running_llms
    running_llms="$(docker ps --format '{{.Names}}' 2>/dev/null | grep -E '^(qwen38-27b|qwen4-35b-a3b|qwen-image)$' | tr '\n' ' ' || true)"
    if [[ -n "$running_llms" ]]; then
      echo "提示: 检测到同机正在运行推理容器: ${running_llms}(64GB 统一内存共享，请注意内存余量)" >&2
    fi
  fi
}

stop_webui() {
  local pid
  if pid="$(is_running)"; then
    echo "正在停止 Idol Web UI (PID: $pid)..."
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 20); do
      if ! kill -0 "$pid" 2>/dev/null; then
        rm -f "$PID_FILE"
        echo "Idol Web UI 已停止。"
        return 0
      fi
      sleep 0.5
    done
    echo "进程未在 10s 内退出，发送 SIGKILL..."
    kill -KILL "$pid" 2>/dev/null || true
    rm -f "$PID_FILE"
    echo "Idol Web UI 已强制停止。"
  else
    rm -f "$PID_FILE"
    echo "Idol Web UI 当前未运行。"
  fi
}

print_urls() {
  local lan_ip
  lan_ip="$(hostname -I 2>/dev/null | awk '{print $1}')"
  echo "访问地址:"
  echo "  本机:   http://127.0.0.1:${PORT}"
  if [[ -n "$lan_ip" ]]; then
    echo "  局域网: http://${lan_ip}:${PORT}"
  fi
  echo "输出目录: $OUT_DIR/webui"
  echo "查看日志: scripts/start-idol.sh --logs"
  echo "停止服务: scripts/start-idol.sh --stop"
}

show_status() {
  require_env
  local pid avail_gib
  avail_gib="$(mem_available_gib)"
  if pid="$(is_running)"; then
    echo "Web UI 状态: 运行中 (PID: $pid, 端口: ${PORT})"
    print_urls
  else
    echo "Web UI 状态: 未运行"
  fi
  echo "系统可用内存 (MemAvailable): ${avail_gib} GiB"
  echo "---"
  "$VENV_PY" "$RUNNER_PY" check
}

start_webui() {
  require_env
  local existing_pid
  if existing_pid="$(is_running)"; then
    echo "Idol Web UI 已在运行中 (PID: $existing_pid)。如需重启请执行: scripts/start-idol.sh --restart"
    print_urls
    return 0
  fi

  warn_memory_headroom
  echo "正在执行启动前环境与模型权限检查..."
  if ! "$VENV_PY" "$RUNNER_PY" check; then
    return $?
  fi

  local cmd=("$VENV_PY" "$RUNNER_PY" webui --host "$HOST" --port "$PORT")
  if [[ -n "$NO_OPTIMIZE" ]]; then
    cmd+=(--no_optimize)
  fi
  if ((${#EXTRA_ARGS[@]} > 0)); then
    cmd+=("${EXTRA_ARGS[@]}")
  fi

  if [[ "$MODE" == "fg" ]]; then
    echo "以前台模式启动 Idol Web UI (${HOST}:${PORT})，按 Ctrl+C 停止..."
    exec "${cmd[@]}"
  fi

  echo "正在后台启动 Idol Web UI (${HOST}:${PORT})..."
  nohup "${cmd[@]}" >"$LOG_FILE" 2>&1 </dev/null &
  local pid=$!
  echo "$pid" >"$PID_FILE"

  echo "等待服务就绪 http://127.0.0.1:${PORT}/ (最长 ${START_TIMEOUT}s)..."
  local deadline=$((SECONDS + START_TIMEOUT))
  until curl -fs -o /dev/null --noproxy '*' "http://127.0.0.1:${PORT}/"; do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "错误: Idol Web UI 启动失败，进程已退出。最近日志:" >&2
      tail -n 40 "$LOG_FILE" >&2 || true
      rm -f "$PID_FILE"
      return 1
    fi
    if ((SECONDS >= deadline)); then
      echo "错误: 等待 Web UI 就绪超时 (${START_TIMEOUT}s)。请查看日志: $LOG_FILE" >&2
      return 1
    fi
    sleep 2
  done

  echo "Idol Web UI 启动成功 (PID: $pid)！"
  print_urls
}

# 解析子命令与参数
case "${1:-}" in
  -h|--help)
    usage
    exit 0
    ;;
  --stop)
    stop_webui
    exit 0
    ;;
  --logs)
    touch "$LOG_FILE"
    exec tail -n 100 -f "$LOG_FILE"
    ;;
  --status|--check)
    show_status
    exit $?
    ;;
  --prefetch)
    require_env
    shift
    exec "$VENV_PY" "$RUNNER_PY" prefetch "$@"
    ;;
  --cli)
    require_env
    shift
    exec "$VENV_PY" "$RUNNER_PY" cli "$@"
    ;;
  --restart)
    shift
    MODE="restart"
    ;;
  --fg)
    shift
    MODE="fg"
    ;;
esac

while (($# > 0)); do
  case "$1" in
    --fg)
      MODE="fg"
      shift
      ;;
    --host)
      HOST="${2:?--host 需要指定 IP}"
      shift 2
      ;;
    --port)
      PORT="${2:?--port 需要指定端口}"
      shift 2
      ;;
    --no-optimize|--no_optimize)
      NO_OPTIMIZE="1"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ "$MODE" == "restart" ]]; then
  stop_webui
  MODE="bg"
fi

start_webui
