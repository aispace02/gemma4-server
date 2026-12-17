#!/usr/bin/env bash
# Qwen-Image-2.1 (qwen-image / stable-diffusion.cpp) 一键启动与管理脚本
# 默认以后台模式启动 Docker 服务 (0.0.0.0:8083) 并等待 /sdcpp/v1/models/status 就绪，
# 同时支持前台日志、状态/模型检查、重启停止以及宿主机 sd-cli 快捷推理。
set -euo pipefail

CALLER_PWD="$PWD"
SCRIPT_PATH="$(readlink -f "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(dirname "$SCRIPT_PATH")"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

SERVICE="qwen-image"
SD_BIN_DIR="/opt/sdcpp/bin"
SD_SERVER="$SD_BIN_DIR/sd-server"
SD_CLI="$SD_BIN_DIR/sd-cli"
HEALTH_TIMEOUT="${QWEN_IMAGE_START_TIMEOUT:-120}"

dc() {
  (cd "$REPO_ROOT" && docker compose "$@")
}

# 从 docker-compose.yml 的 qwen-image 服务解析运行时配置，保持单一事实来源
load_compose_config() {
  local cfg_line
  cfg_line="$(
    dc config --format json | python3 -c '
import json, sys

cfg = json.load(sys.stdin)
svc = cfg.get("services", {}).get("qwen-image")
if not svc:
    sys.exit(1)

cmd = svc.get("command", "")
if isinstance(cmd, list):
    toks = [str(x) for x in cmd]
else:
    toks = str(cmd).split()

def opt_val(flag, default=""):
    for i, t in enumerate(toks):
        if t == flag and i + 1 < len(toks):
            return toks[i + 1]
    return default

def host_path(p):
    return p.replace("/root/.cache/huggingface", "/mnt/ssd/huggingface", 1)

port = opt_val("--listen-port", "8083")
diffusion_model = host_path(opt_val("--diffusion-model"))
vae_model = host_path(opt_val("--vae"))
llm_model = host_path(opt_val("--llm"))
llm_vision_model = host_path(opt_val("--llm_vision"))
cfg_scale = opt_val("--cfg-scale", "6.0")
use_sage_attn = "1" if "--sage-attn" in toks else "0"

print("\t".join((port, diffusion_model, vae_model, llm_model, llm_vision_model, cfg_scale, use_sage_attn)))
'
  )" || {
    echo "错误: 未能在 docker-compose.yml 中找到服务 $SERVICE" >&2
    exit 1
  }

  IFS=$'\t' read -r PORT DIFFUSION_MODEL VAE_MODEL LLM_MODEL LLM_VISION_MODEL CFG_SCALE USE_SAGE_ATTN <<<"$cfg_line"
}

usage() {
  cat <<'EOF'
Qwen-Image-2.1 (qwen-image) 一键启动与管理脚本

用法:
  scripts/start-qwen-image.sh                 后台启动 qwen-image 服务并等待就绪（关闭终端不影响服务）
  scripts/start-qwen-image.sh --fg            前台启动服务，实时输出日志，Ctrl+C 停止
  scripts/start-qwen-image.sh --status        查看容器运行状态、接口就绪、内存余量与模型/二进制检查
  scripts/start-qwen-image.sh --check         严格检查宿主机二进制与四件套权重（缺失时返回非零退出码）
  scripts/start-qwen-image.sh --logs          实时跟踪查看容器日志
  scripts/start-qwen-image.sh --restart       重启服务并等待接口就绪
  scripts/start-qwen-image.sh --stop          停止服务并释放 64GB 统一内存
  scripts/start-qwen-image.sh --cli [参数...] 宿主机直连 sd-cli 快捷推理（自动带入四件套权重与默认参数）
  scripts/start-qwen-image.sh -h | --help     显示此帮助信息

CLI 快捷推理示例:
  scripts/start-qwen-image.sh --cli -W 1024 -H 1024 --steps 20 -p "雨夜重庆老街巷口的霓虹灯咖啡馆" -o out.png
  scripts/start-qwen-image.sh --cli -r in.png --steps 40 -p "change 'A' to 'B'" -o edited.png
  scripts/start-qwen-image.sh --cli --help

环境变量:
  QWEN_IMAGE_START_TIMEOUT  等待 /sdcpp/v1/models/status 就绪的超时秒数（默认 120）
EOF
}

cli_examples() {
  cat <<'EOF'
宿主机 sd-cli 快捷推理用法（已自动带入四件套权重、--cfg-scale 与 --sage-attn）:

  文生图示例:
    scripts/start-qwen-image.sh --cli -W 1024 -H 1024 --steps 20 \
      -p "雨夜重庆老街巷口的霓虹灯咖啡馆，招牌写着'深夜咖啡馆'" -o out.png

  参考图编辑示例:
    scripts/start-qwen-image.sh --cli -r in.png --steps 40 \
      -p "change 'A' to 'B'" -o edited.png

  查看 sd-cli 全部参数:
    scripts/start-qwen-image.sh --cli --help
EOF
}

is_container_running() {
  dc ps --status running --services 2>/dev/null | grep -qx "$SERVICE"
}

check_http_ready() {
  local resp
  resp="$(curl -fsS --noproxy '*' --max-time 5 "http://127.0.0.1:${PORT}/sdcpp/v1/models/status" 2>/dev/null || true)"
  grep -Eq '"state"[[:space:]]*:[[:space:]]*"configured"' <<<"$resp"
}

mem_available_gib() {
  awk '/^MemAvailable:/ { printf "%.1f", $2 / 1024 / 1024 }' /proc/meminfo 2>/dev/null || echo "?"
}

warn_memory_headroom() {
  local avail_kb
  avail_kb="$(awk '/^MemAvailable:/ { print $2 }' /proc/meminfo 2>/dev/null || echo 0)"
  if (( avail_kb > 0 && avail_kb < 16777216 )); then
    local avail_gib
    avail_gib="$(mem_available_gib)"
    echo "警告: 当前系统可用内存仅 ${avail_gib} GiB（低于 16 GiB 建议余量），qwen-image 推理常驻约需 14–15 GiB。" >&2
  fi
  if command -v docker >/dev/null 2>&1; then
    local running_llms
    running_llms="$(docker ps --format '{{.Names}}' 2>/dev/null | grep -E '^(qwen38-27b|qwen4-35b-a3b)$' | tr '\n' ' ' || true)"
    if [[ -n "$running_llms" ]]; then
      echo "提示: 检测到同机正在运行 LLM 容器: ${running_llms}(64GB 统一内存共享，共存请留意内存余量，必要时可配置 Swap)" >&2
    fi
  fi
}

check_host_binaries() {
  local mode="${1:-server}" # server | cli | all
  local missing=0

  if [[ "$mode" == "server" || "$mode" == "all" ]]; then
    if [[ ! -x "$SD_SERVER" ]]; then
      echo "错误: 未找到可执行的宿主机服务端二进制: $SD_SERVER" >&2
      missing=1
    fi
  fi
  if [[ "$mode" == "cli" || "$mode" == "all" ]]; then
    if [[ ! -x "$SD_CLI" ]]; then
      echo "错误: 未找到可执行的宿主机命令行二进制: $SD_CLI" >&2
      missing=1
    fi
  fi

  if (( missing )); then
    echo "请先参考 README.md §4.2 编译安装 stable-diffusion.cpp 到 /opt/sdcpp" >&2
    return 1
  fi
  return 0
}

check_model_files() {
  local missing=0
  local -a paths=("$DIFFUSION_MODEL" "$VAE_MODEL" "$LLM_MODEL")
  local -a labels=("扩散模型" "专用 VAE" "文本编码器")

  if [[ -n "$LLM_VISION_MODEL" ]]; then
    paths+=("$LLM_VISION_MODEL")
    labels+=("视觉投影")
  fi

  local i
  for i in "${!paths[@]}"; do
    if [[ -z "${paths[$i]}" || ! -f "${paths[$i]}" ]]; then
      echo "错误: 缺少${labels[$i]}权重文件: ${paths[$i]:-<未配置>}" >&2
      missing=1
    fi
  done

  if (( missing )); then
    echo "请先下载四件套权重: python3 scripts/update-models.py qwen-image" >&2
    return 1
  fi
  return 0
}

print_urls() {
  local lan_ip
  lan_ip="$(hostname -I 2>/dev/null | awk '{print $1}')"
  echo "访问地址:"
  echo "  Web UI / 本机:   http://127.0.0.1:${PORT}/"
  if [[ -n "$lan_ip" ]]; then
    echo "  Web UI / 局域网: http://${lan_ip}:${PORT}/"
  fi
  echo "  OpenAI 兼容 API: http://127.0.0.1:${PORT}/v1"
  echo "  原生异步 API:    http://127.0.0.1:${PORT}/sdcpp/v1/img_gen"
  echo "查看日志: scripts/start-qwen-image.sh --logs"
  echo "停止服务: scripts/start-qwen-image.sh --stop"
}

wait_ready() {
  echo "等待 http://127.0.0.1:${PORT}/sdcpp/v1/models/status 就绪（最长 ${HEALTH_TIMEOUT}s）..."
  local deadline=$((SECONDS + HEALTH_TIMEOUT))
  until check_http_ready; do
    if ! is_container_running; then
      echo "错误: $SERVICE 容器未在运行，最近日志:" >&2
      dc logs --tail=40 "$SERVICE" >&2 || true
      exit 1
    fi
    if (( SECONDS >= deadline )); then
      echo "错误: 等待 $SERVICE 就绪超时 (${HEALTH_TIMEOUT}s)，查看日志: scripts/start-qwen-image.sh --logs" >&2
      exit 1
    fi
    sleep 2
  done
  echo "$SERVICE 已就绪！"
  print_urls
}

show_status() {
  local strict="${1:-0}"
  local has_missing=0
  local avail_gib
  avail_gib="$(mem_available_gib)"

  if is_container_running; then
    if check_http_ready; then
      echo "服务状态: 运行中（端口 ${PORT}，接口已就绪）"
    else
      echo "服务状态: 运行中（端口 ${PORT}，等待接口就绪或未响应）"
    fi
    print_urls
  else
    echo "服务状态: 已停止（端口 ${PORT}）"
  fi

  echo "系统可用内存 (MemAvailable): ${avail_gib} GiB"
  if command -v docker >/dev/null 2>&1; then
    local running_llms
    running_llms="$(docker ps --format '{{.Names}}' 2>/dev/null | grep -E '^(qwen38-27b|qwen4-35b-a3b)$' | tr '\n' ' ' || true)"
    if [[ -n "$running_llms" ]]; then
      echo "同机运行中 LLM 容器: ${running_llms}"
    else
      echo "同机运行中 LLM 容器: 无"
    fi
  fi

  echo "---"
  echo "宿主机引擎 (/opt/sdcpp/bin):"
  local bin_name bin_path
  for bin_name in sd-server sd-cli; do
    bin_path="$SD_BIN_DIR/$bin_name"
    if [[ -x "$bin_path" ]]; then
      echo "  [就绪] $bin_path"
    else
      echo "  [缺失] $bin_path"
      has_missing=1
    fi
  done

  echo "模型权重四件套:"
  local -a paths=("$DIFFUSION_MODEL" "$VAE_MODEL" "$LLM_MODEL")
  local -a labels=("扩散模型" "专用 VAE" "文本编码器")
  if [[ -n "$LLM_VISION_MODEL" ]]; then
    paths+=("$LLM_VISION_MODEL")
    labels+=("视觉投影")
  fi

  local i size_str
  for i in "${!paths[@]}"; do
    if [[ -n "${paths[$i]}" && -f "${paths[$i]}" ]]; then
      size_str="$(ls -lh "${paths[$i]}" 2>/dev/null | awk '{print $5}')"
      echo "  [就绪] ${labels[$i]} (${size_str:-?}): ${paths[$i]}"
    else
      echo "  [缺失] ${labels[$i]}: ${paths[$i]:-<未配置>}"
      has_missing=1
    fi
  done

  if (( has_missing )); then
    echo "提示: 若缺失模型权重请执行 python3 scripts/update-models.py qwen-image；若缺失引擎请参考 README.md §4.2 编译安装 /opt/sdcpp。" >&2
    if (( strict )); then
      return 1
    fi
  fi
  return 0
}

run_cli() {
  if (($# == 0)); then
    cli_examples
    return 0
  fi

  if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    check_host_binaries cli
    exec "$SD_CLI" --help
  fi

  check_host_binaries cli
  check_model_files
  warn_memory_headroom

  export GGML_CUDA_ENABLE_UNIFIED_MEMORY=1

  local has_diffusion_fa=0 arg
  for arg in "$@"; do
    if [[ "$arg" == "--diffusion-fa" ]]; then
      has_diffusion_fa=1
      break
    fi
  done

  local -a cmd=(
    "$SD_CLI"
    --diffusion-model "$DIFFUSION_MODEL"
    --vae "$VAE_MODEL"
    --llm "$LLM_MODEL"
  )
  if [[ -n "$LLM_VISION_MODEL" ]]; then
    cmd+=(--llm_vision "$LLM_VISION_MODEL")
  fi
  cmd+=(--cfg-scale "$CFG_SCALE")
  if [[ "$USE_SAGE_ATTN" == "1" ]] && (( ! has_diffusion_fa )); then
    cmd+=(--sage-attn)
  fi
  cmd+=("$@")

  cd "$CALLER_PWD"
  exec "${cmd[@]}"
}

load_compose_config

case "${1:-}" in
  -h|--help)
    usage
    exit 0
    ;;
  --status)
    if (($# > 1)); then
      echo "未知参数: $2" >&2
      usage >&2
      exit 1
    fi
    show_status 0
    exit $?
    ;;
  --check)
    if (($# > 1)); then
      echo "未知参数: $2" >&2
      usage >&2
      exit 1
    fi
    show_status 1
    exit $?
    ;;
  --logs)
    if (($# > 1)); then
      echo "未知参数: $2" >&2
      usage >&2
      exit 1
    fi
    cd "$REPO_ROOT"
    exec docker compose logs -f --tail=100 "$SERVICE"
    ;;
  --stop)
    if (($# > 1)); then
      echo "未知参数: $2" >&2
      usage >&2
      exit 1
    fi
    if is_container_running; then
      echo "正在停止 $SERVICE ..."
      dc stop "$SERVICE"
      echo "$SERVICE 已停止。"
    else
      echo "$SERVICE 当前未运行。"
    fi
    exit 0
    ;;
  --restart)
    if (($# > 1)); then
      echo "未知参数: $2" >&2
      usage >&2
      exit 1
    fi
    check_host_binaries server
    check_model_files
    warn_memory_headroom
    if is_container_running; then
      echo "正在重启 $SERVICE ..."
      dc restart "$SERVICE"
    else
      echo "$SERVICE 当前未运行，正在启动..."
      dc up -d "$SERVICE"
    fi
    wait_ready
    exit 0
    ;;
  --fg)
    if (($# > 1)); then
      echo "未知参数: $2" >&2
      usage >&2
      exit 1
    fi
    check_host_binaries server
    check_model_files
    warn_memory_headroom
    echo "前台启动 $SERVICE（实时日志，Ctrl+C 停止服务）..."
    cd "$REPO_ROOT"
    exec docker compose up "$SERVICE"
    ;;
  --cli)
    shift
    run_cli "$@"
    ;;
  "")
    check_host_binaries server
    check_model_files
    warn_memory_headroom
    echo "启动 $SERVICE ..."
    dc up -d "$SERVICE"
    wait_ready
    exit 0
    ;;
  *)
    echo "未知参数: $1" >&2
    usage >&2
    exit 1
    ;;
esac
