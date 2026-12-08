#!/usr/bin/env bash
# 启动指定 LLM 服务（llama-server）。
# 64GB 统一内存不允许两个 LLM 同时运行，启动前会自动停止其他运行中的 LLM；
# qwen-image 不受影响（共存时请自行确认内存余量，见 README 1.4 节）。
#
# 用法:
#   scripts/start-llm.sh --list           列出 LLM 服务及运行状态
#   scripts/start-llm.sh qwen38-27b       后台启动并等待 /health 就绪（关闭终端不影响服务）
#   scripts/start-llm.sh --fg qwen38-27b  前台启动，实时打印日志，Ctrl+C 停止服务
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

HEALTH_TIMEOUT=600 # 秒；大模型加载（mlock/多分片）可能需要数分钟

fg=0
if [[ ${1:-} == --fg ]]; then
  fg=1
  shift
fi

# 从 compose 配置识别 LLM 服务（command 以 llama-server 开头），
# 每行输出: 服务名\t端口\t宿主机模型路径
llm_rows() {
  docker compose config --format json | python3 -c '
import json, sys

cfg = json.load(sys.stdin)
for name, svc in sorted(cfg["services"].items()):
    cmd = svc.get("command", "")
    if isinstance(cmd, list):
        cmd = " ".join(cmd)
    toks = cmd.split()
    if not toks or toks[0] != "llama-server":
        continue
    port = next((toks[i + 1] for i, t in enumerate(toks) if t == "--port"), "8080")
    model = next((toks[i + 1] for i, t in enumerate(toks) if t in ("-m", "--model")), "")
    # 容器内 /root/.cache/huggingface 即宿主机 /mnt/ssd/huggingface（见 docker-compose.yml volumes）
    model = model.replace("/root/.cache/huggingface", "/mnt/ssd/huggingface", 1)
    print("\t".join((name, port, model)))
'
}

mapfile -t rows < <(llm_rows)
if ((${#rows[@]} == 0)); then
  echo "未在 docker-compose.yml 中找到 LLM 服务" >&2
  exit 1
fi
running=$(docker compose ps --status running --services)

list_services() {
  echo "可用 LLM 服务:"
  local row name port model state
  for row in "${rows[@]}"; do
    IFS=$'\t' read -r name port model <<<"$row"
    state=已停止
    grep -qx "$name" <<<"$running" && state=运行中
    printf '  %-16s 端口 %-6s %s\n' "$name" "$port" "$state"
  done
}

usage() {
  echo "用法: scripts/start-llm.sh [--fg] <服务名|--list>"
  echo "  --fg  前台运行: 实时打印日志，Ctrl+C 停止服务（默认后台运行）"
  list_services
}

case "${1:-}" in
--list)
  list_services
  exit 0
  ;;
"" | -h | --help)
  usage
  exit 0
  ;;
esac

target=$1
row=""
for r in "${rows[@]}"; do
  [[ ${r%%$'\t'*} == "$target" ]] && row=$r
done
if [[ -z $row ]]; then
  echo "未知 LLM 服务: $target" >&2
  usage >&2
  exit 1
fi
IFS=$'\t' read -r name port model <<<"$row"

if [[ -n $model && ! -e $model ]]; then
  echo "模型文件不存在: $model" >&2
  echo "请先下载: python3 scripts/update-models.py $name" >&2
  exit 1
fi

for r in "${rows[@]}"; do
  other=${r%%$'\t'*}
  [[ $other == "$name" ]] && continue
  if grep -qx "$other" <<<"$running"; then
    echo "停止其他 LLM 服务: $other"
    docker compose stop "$other"
  fi
done

if ((fg)); then
  echo "前台启动 $name（实时日志，Ctrl+C 停止服务）..."
  exec docker compose up "$name"
fi

echo "启动 $name ..."
docker compose up -d "$name"

echo "等待 http://127.0.0.1:$port/health 就绪（最长 ${HEALTH_TIMEOUT}s）..."
deadline=$((SECONDS + HEALTH_TIMEOUT))
until curl -fs -o /dev/null "http://127.0.0.1:$port/health"; do
  if ! docker compose ps --status running --services | grep -qx "$name"; then
    echo "容器未在运行，查看日志: docker compose logs --tail=100 $name" >&2
    exit 1
  fi
  if ((SECONDS >= deadline)); then
    echo "等待超时，查看日志: docker compose logs --tail=100 $name" >&2
    exit 1
  fi
  sleep 5
done
echo "$name 已就绪: http://127.0.0.1:$port/v1"
