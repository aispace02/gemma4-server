# Agent 配置备份

以下文件是可提交到仓库的脱敏模型定义，不包含可用 API key、`auth.json`、会话或 MCP 配置。

- [Pi Agent 配置](pi-agent/models.json)：Pi 直连 Jetson `192.168.137.240:8085` 的 `qwen38-27b`（Qwen3.8 27B）与 `192.168.137.240:8086` 的 `qwen4-35b-a3b`（Qwen4 35B-A3B）。
- [Prime Agent 配置](prime-agent/models.json)：Prime 通过本机 Headroom `127.0.0.1:8787` 访问 Jetson `qwen38-27b (:8085)`，直连 `192.168.137.240:8086` 访问 `qwen4-35b-a3b`（避免未切换代理上游时误发到 `:8085`；如需让 Qwen4 走 Headroom，可修改 `headroom-proxy.service` 上游端口或单开代理端口），并保留 NVIDIA Kimi K3.1 Pro 的直连定义。

`127.0.0.1:8787` 是固定指向 Jetson Qwen 的单上游代理，不可用于 NVIDIA 等其他上游。外部模型需要单独的 Headroom 实例和端口；配置方法见仓库根目录 README 的“7.4 Prime Agent 通过 Headroom 使用外部上游”。
