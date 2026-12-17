# Qwen-Image-2.1 (`qwen-image`) 部署与使用指南

> 本指南总结了 **Qwen-Image-2.1** 的模型架构、本仓库基于 `stable-diffusion.cpp`（`sd-server` / `sd-cli`）在 **NVIDIA Jetson AGX Orin 64GB（JetPack 7.2 / CUDA 13.2.1 / Ubuntu 24.04）** 上的部署启停、Web UI 操作避坑、HTTP API / 命令行示例脚本、采样与提示词调优，以及 Agent / Unsloth 接入方法。

---

## 1. 模型简介与本机组件

**Qwen-Image-2.1** 是阿里通义千问开源的统一文生图与图像编辑基础模型：

- **轻量单流 DiT 骨干**：图像生成主干为 **7B** 参数（32 层单流 DiT），支持混合粒度注意力与 Prefix KV Cache 复用，在保持画质的同时降低多参考图编辑的显存与延迟。
- **视觉-语言条件编码器**：采用 **`Qwen3-VL-8B-Instruct`** 处理中英文提示词与输入参考图（执行图像编辑时需配套加载 `mmproj` 视觉投影权重）。
- **专属 64 通道 VAE 与原生透明通道**：采用 2.1 专用 VAE（**不兼容**旧版 Qwen-Image 或 Wan 2.2 VAE），支持直接生成及编辑带 Alpha 通道的 **RGBA 透明背景图**。
- **全能双语与多图编辑**：原生支持中英双语文字渲染（招牌、海报排版、信息图等），支持最多 **10 张参考图** 进行人物/产品/风格融合与局部修改。
- **许可协议**：遵循 *Qwen Research License Agreement*（仅限非商业研究与评估用途；任何商业使用需另行联系通义实验室授权）。

### 本仓库组件权重映射（`qwen-image`）

本仓库通过 [`scripts/update-models.py`](../scripts/update-models.py) 从 ModelScope 拉取以下四件套到 `/mnt/ssd/huggingface/`（容器内挂载为 `/root/.cache/huggingface/`）：

| 组件 | 仓库来源 | 本地相对路径 | 体积 | `sd-server` / `sd-cli` 参数 | 说明 |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **扩散模型主干** | `unsloth/Qwen-Image-2.1-GGUF` | `qwen-image-2.1-Q4_K_M.gguf` | ~4.0 GB | `--diffusion-model` | Unsloth Dynamic 量化版 |
| **专用 VAE** | `unsloth/Qwen-Image-2.1-FP8` | `vae/qwen_image_2.1_vae_bf16.safetensors` | ~645 MB | `--vae` | 2.1 专用（不兼容旧版 VAE） |
| **文本编码器** | `unsloth/Qwen3-VL-8B-Instruct-GGUF` | `Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf` | ~4.8 GB | `--llm` | 中英双语 VLM 条件编码器 |
| **视觉投影（编辑必需）** | `unsloth/Qwen3-VL-8B-Instruct-GGUF` | `mmproj-BF16.gguf` | ~1.1 GB | `--llm_vision` | 参考图编辑必需；勿与其它模型同名文件混放 |

---

## 2. 部署、启停与内存管理

### 2.1 前置准备

1. **宿主机引擎**：已在宿主机编译安装最新版 `stable-diffusion.cpp` 到 `/opt/sdcpp`（含 `sd-server` 与 `sd-cli`；如需开启 Web UI 前端，编译时需安装 `pnpm` 并启用 `-DSD_SERVER_BUILD_FRONTEND=ON`）。详见 [主 README §4.2](../README.md#42-更新-stable-diffusioncppoptsdcpp)。
2. **下载四件套权重**：

```bash
python3 scripts/update-models.py qwen-image
```

### 2.2 一键启停与 Docker Compose 管理

推荐直接使用仓库提供的一键管理脚本 [`scripts/start-qwen-image.sh`](../scripts/start-qwen-image.sh)（自动从 [`docker-compose.yml`](../docker-compose.yml) 解析配置，启动前校验宿主机引擎与四件套权重、检查 64GB 统一内存余量，并轮询 `/sdcpp/v1/models/status` 等待就绪）：

```bash
# 后台启动并等待接口就绪（关闭终端不影响服务；首次无镜像会自动触发 build）
scripts/start-qwen-image.sh

# 查看运行状态、接口就绪、内存余量与四件套权重检查
scripts/start-qwen-image.sh --status

# 前台启动，实时输出日志，Ctrl+C 停止服务
scripts/start-qwen-image.sh --fg

# 查看实时日志 / 重启 / 停止并释放统一内存
scripts/start-qwen-image.sh --logs
scripts/start-qwen-image.sh --restart
scripts/start-qwen-image.sh --stop
```

服务定义在 [`docker-compose.yml`](../docker-compose.yml) 的 `qwen-image` 中，默认开启 `--cfg-scale 6.0 --sage-attn`，使用 `network_mode: host` 监听 **`0.0.0.0:8083`**。等价的手动 `docker compose` 命令如下：

```bash
# 后台启动
docker compose up -d qwen-image

# 查看运行状态与实时日志
docker compose ps qwen-image
docker compose logs -f --tail=100 qwen-image

# 更新模型或宿主机 /opt/sdcpp 后重启生效
docker compose restart qwen-image

# 停止服务并释放统一内存
docker compose stop qwen-image
```

### 2.3 64GB UMA 统一内存共存提示

- `qwen-image` 四件套权重合计约 **10.4 GiB**，实际推理运行期常驻内存约 **14–15 GiB**。
- 与本仓库文本 LLM（`qwen38-27b` 常驻约 28–29 GiB，`qwen4-35b-a3b` 常驻约 31 GiB）同时运行时，务必先通过 `jtop` 或 `docker stats` 确认可用内存余量，必要时先配置 [16GB Swap](../README.md#61-扩大-swap)。
- **避免覆盖同名文件**：若未来为其他模型单独启用视觉能力，切勿将其它来源的 `mmproj-BF16.gguf` 直接放入 `/mnt/ssd/huggingface/` 根目录，以免覆盖 `qwen-image` 所用权重。

---

## 3. Web UI 使用指南（`sd-server` 内置前端）

当 `/opt/sdcpp/bin/sd-server` 启用了前端编译（`HAVE_INDEX_HTML enabled`）后，启动 `qwen-image` 容器即可在局域网浏览器打开：

```text
http://<JETSON_IP>:8083/
```

### 3.1 文生图流程

1. 确认顶部/左侧已自动识别当前服务模型（`qwen-image-2.1-Q4_K_M`）。
2. 输入自然语言提示词（中文、英文或中英混写均可）。
3. 设置输出宽高（**必须为 32 的倍数**，如 `832 × 832`、`1024 × 1024`）、步数（默认 20，推荐高质量设 35–40）和 CFG Scale（默认 `6.0`），点击生成即可。

### 3.2 图片编辑流程与避坑（重要）

1. **保存原图**：在生成结果底部点击 **`Download`** 保存到本地（当前前端暂无“一键发送至编辑区”按钮）。
2. **上传到 `Reference Images`（切勿用 `Init Image`）**：
   - 展开输入面板，找到 **`Reference media` → `Reference Images`**，点击上传图片（可上传多张），并确保上方 **`Initial images and masks` → `Init Image`** 保持为空。
   - **不要将图片直接拖进中间的大预览画布**：在当前前端中，当模型同时支持 `init_image` 与 `ref_images` 时，拖入主画布会默认优先填进 `Init Image`。`Init Image` 走的是传统 img2img 加噪重绘逻辑，且与 `Reference Images` 互斥，容易破坏构图或导致编辑指令失效；而 `Reference Images` 才会触发 Qwen-Image-2.1 的 `Qwen3-VL + mmproj` 原生指令编辑管线。
3. **改写编辑提示词并验证**：
   - 将提示词改为“明确要改哪里 + 保留什么不变”的编辑指令，并更换一个新的 `Seed`。
   - 生成完成后，底部栏会出现 **`Compare`** 按钮，可拖动中线对比前后效果；点击 **`Details`** 或 **`Script`** 可核对提交的 Prompt 以及脚本里是否包含 `ref_latents`（后端日志也会出现 `mmproj-BF16.gguf` 加载记录）。

---

## 4. HTTP API 调用示例

`qwen-image` 容器由 `sd-server` 提供服务，同时暴露三套接口（返回图片均为 base64）：

- **OpenAI 兼容**：`/v1/images/*`
- **A1111 WebUI 兼容**：`/sdapi/v1/*`
- **原生异步任务**：`/sdcpp/v1/*`

### 4.1 文生图（OpenAI 兼容端点）

```bash
curl -s http://localhost:8083/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{
    "prompt": "a cartoon sloth mascot waving, flat vector illustration",
    "size": "1024x1024",
    "output_format": "png"
  }' | python3 -c 'import json,base64,sys; d=json.load(sys.stdin)["data"][0]["b64_json"]; open("out.png","wb").write(base64.b64decode(d))'
```

### 4.2 图片编辑（原生异步端点 `/sdcpp/v1/img_gen` + `ref_images`）

> **注意：编辑勿用 `/v1/images/edits`**。OpenAI 兼容编辑端点会把第一张上传图同时当作 `init_image`（img2img 语义），实测会导致 Qwen-Image-2.1 编辑指令不生效；文生图端点 `/v1/images/generations` 不受影响。

```python
python3 - <<'EOF'
import base64, json, time, urllib.request

b64 = base64.b64encode(open("<输入图.png>", "rb").read()).decode()
body = {
    "prompt": "change 'IF' to 'ID'",          # 编辑指令
    "ref_images": ["data:image/png;base64," + b64],
    # "width"/"height" 可省略，默认沿用参考图尺寸
}
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
req = urllib.request.Request("http://localhost:8083/sdcpp/v1/img_gen",
    data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
job = json.load(opener.open(req, timeout=30))              # 提交任务
while True:                                                # 轮询直到完成
    time.sleep(5)
    st = json.load(opener.open(urllib.request.Request(
        f"http://localhost:8083/sdcpp/v1/jobs/{job['id']}"), timeout=30))
    if st["status"] == "completed":
        open("out.png", "wb").write(base64.b64decode(st["result"]["images"][0]["b64_json"]))
        print("saved out.png"); break
    if st["status"] in ("failed", "cancelled"):
        raise SystemExit(st)
EOF
```

### 4.3 扩展采样参数（`sd_cpp_extra_args`）

- 在 OpenAI `/v1/images/generations` 或 A1111 `/sdapi/v1/*` 端点中，可将额外参数内嵌在 `prompt` 内：

```text
<sd_cpp_extra_args>{"sample_params":{"sample_steps":28}}</sd_cpp_extra_args>
```

- 在原生 `/sdcpp/v1/*` 端点中，直接作为 JSON 请求体字段传递。完整字段参考 [`stable-diffusion.cpp/examples/server/api.md`](../stable-diffusion.cpp/examples/server/api.md)。

---

## 5. 宿主机命令行（`sd-cli`）用法

无需启动 Docker 容器时，也可在宿主机直接调用 `/opt/sdcpp/bin/sd-cli` 进行批量生图或编辑（与容器一致默认启用 `--sage-attn`）。

### 5.1 使用 `start-qwen-image.sh --cli` 快捷调用（推荐）

[`scripts/start-qwen-image.sh`](../scripts/start-qwen-image.sh) `--cli` 会自动从 `docker-compose.yml` 读取四件套权重路径、默认 `--cfg-scale 6.0` 与 `--sage-attn`，并自动设置 `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1`：

```bash
# 文生图（在当前目录输出 out.png）
scripts/start-qwen-image.sh --cli -W 1024 -H 1024 --steps 20 \
  -p "雨夜重庆老街巷口的霓虹灯咖啡馆，招牌写着'深夜咖啡馆'" -o out.png

# 参考图编辑（多图按顺序重复传入 -r）
scripts/start-qwen-image.sh --cli -r in.png --steps 40 \
  -p "change 'A' to 'B'" -o edited.png

# 查看示例或 sd-cli 完整参数
scripts/start-qwen-image.sh --cli
scripts/start-qwen-image.sh --cli --help
```

### 5.2 直接调用 `sd-cli`（完整参数参考）

#### 文生图

```bash
/opt/sdcpp/bin/sd-cli \
  --diffusion-model /mnt/ssd/huggingface/qwen-image-2.1-Q4_K_M.gguf \
  --vae /mnt/ssd/huggingface/vae/qwen_image_2.1_vae_bf16.safetensors \
  --llm /mnt/ssd/huggingface/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf \
  --cfg-scale 6.0 --sampling-method euler --sage-attn \
  --steps 20 -W 1024 -H 1024 \
  -p "雨夜重庆老街巷口的霓虹灯咖啡馆，招牌写着'深夜咖啡馆'" \
  -o out.png
```

#### 参考图编辑

```bash
/opt/sdcpp/bin/sd-cli \
  --diffusion-model /mnt/ssd/huggingface/qwen-image-2.1-Q4_K_M.gguf \
  --vae /mnt/ssd/huggingface/vae/qwen_image_2.1_vae_bf16.safetensors \
  --llm /mnt/ssd/huggingface/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf \
  --llm_vision /mnt/ssd/huggingface/mmproj-BF16.gguf \
  --cfg-scale 6.0 --sage-attn \
  -r <输入图.png> -p "change 'A' to 'B'" -o <输出图.png>
```

多图参考时按顺序重复传入 `-r`（如 `-r first.png -r second.png`）。

---

## 6. 采样参数、分辨率、RGBA 透明图与提示词技巧

### 6.1 分辨率与 Jetson AGX Orin 实测耗时

- **尺寸限制**：输出宽度和高度都必须能被 **32 整除**（常见推荐：`832×832`、`1024×1024`、`1152×864`、`1536×864`、`2048×2048`、`2528×1696`、`2752×1536`）。
- **AGX Orin 实测耗时（`Q4_K_M`，`832×832`）**：
  - 文生图 12 步约 **2.5 分钟**；20 步约 **3.3 分钟**；
  - 参考图编辑（默认步数）约 **4 分钟**。

### 6.2 步数（Steps）与 CFG 取舍

- **标准版官方默认值为 40 步**；调高步数可提升细节锐度、色彩渐变平滑度及参考图编辑的构图稳定性。
- **不建议超过 `50 ~ 60` 步**：Flow-Matching 采样在 35–45 步已基本收敛，步数过高配合高 CFG 容易出现过饱和、边缘发硬或局部漂移。

| 场景 | 推荐步数 | 推荐 `CFG Scale` | 备注 |
| :--- | :---: | :---: | :--- |
| 快速草图 / 试提示词 | `12 ~ 20` | `5.0 ~ 6.0` | `euler` 采样器 |
| 高画质甜点区（推荐） | `35 ~ 40` | `5.0 ~ 6.0` | 对齐官方默认质量表现 |
| 终稿精修上限 | `45 ~ 50` | `4.0 ~ 5.0` | 步数拉高时适当降 CFG 更自然 |
| Turbo 蒸馏权重（若换用） | 固定 `8` | `1.0` | 需配合 `--sigmas qwen-image-2.1-turbo` |

### 6.3 原生 RGBA 透明背景输出

在 `prompt` 中加入官方固定句式（仅 `png` / `webp` 格式会保留 Alpha 透明通道，`jpeg` 会丢失）：

```text
This is an RGBA image with transparency. <图像内容或编辑描述>. The image has alpha channel and the background is transparent.
```

### 6.4 中英文提示词与编辑要点

- **语言特性**：Qwen-Image-2.1 使用双语 `Qwen3-VL` 编码器，**日常中文直接可用且效果扎实**，中英混写也表现良好。中文在**图内中文文字、本土文化场景**上更准；英文则在**专业摄影参数与西方画风媒材词**（如 `cold-press watercolor paper`、`shallow depth of field`）上更稳定。
- **编辑指令写法**：
  - 明确写出要修改的局部以及希望保留的不变项（参考风格：`change 'A' to 'B'`，或同时写明保持构图和主体位置不变）。
  - 避免自相矛盾的修饰词（例如同时要求“大幅提高反差/浓度”又要求“保持原图淡雅色调不变”，模型保真倾向强时会偏向保守而不明显改动）。

### 6.5 可直接复制的常用测试提示词

- **中英双语霓虹街景（文生图）**：
  `A rainy night at a cozy corner café in a historic alley, wet cobblestone streets reflecting warm neon lights. A glowing wooden signboard above the entrance clearly reads "深夜咖啡馆" with a small glowing neon sign beside it reading "OPEN 24H". Inside the foggy glass window, a barista is pouring pour-over coffee with rising steam, while a fluffy ginger cat shelters under the awning outside. Cinematic lighting, shallow depth of field, 35mm film photography.`
- **手绘水彩插画（文生图）**：
  `A delicate hand-painted watercolor illustration of a sunlit flower market along a quiet European canal in spring morning, wooden boats overflowing with tulips and lavender, soft pastel colors, visible cold-press watercolor paper grain, loose expressive brushstrokes, whimsical and serene atmosphere.`
- **RGBA 透明贴纸（文生图，选 PNG）**：
  `This is an RGBA image with transparency. A cute chubby cyberpunk shiba inu wearing glowing cyan goggles and a tiny orange jacket, holding a steaming cup of ramen, clean die-cut vinyl sticker style with bold crisp outlines and vibrant colors. The image has alpha channel and the background is transparent.`
- **拉高前景与背景反差（参考图编辑）**：
  `Change the background sky and distant canal buildings to a deep dramatic twilight indigo and dark slate blue, while making the foreground wooden boats, tulips, and lavender intensely vibrant, saturated crimson, bright golden yellow, and deep purple with rich warm lighting and strong contrast, so the bright foreground pops sharply against the darker cool background. Keep the composition and subjects in the same positions.`

---

## 7. Agent 与外部客户端接入说明

### 7.1 Pi Agent / Prime Agent 接入原则

`qwen-image` 是图像生成/编辑服务，**不具备对话与工具调用能力，无需注册为 Pi / Prime Agent 的聊天主模型**（见 [主 README §7](../README.md#7-pi-agent--prime-agent-接入)）。

如需让 Agent 自动生图或修图，推荐按以下方式接入 `http://<JETSON_IP>:8083`：

1. **Skill + 客户端小脚本（推荐，最轻量）**：将第 4 节的 `/v1/images/generations` 与 `/sdcpp/v1/img_gen` 调用封装为本地 CLI 脚本并配一份 `SKILL.md`，由 Agent 通过 shell 工具调用并仅向模型返回保存后的图片路径（不占平时 Tool Schema 上下文）。
2. **客户端本地 stdio MCP**：若偏好标准 Tool Schema 校验，在客户端侧运行极薄的本地 MCP Server，将本地参考图路径发往 `:8083` 并将输出写入本地磁盘后返回路径；**切忌把大段 base64 图像内容直接塞回 LLM 上下文**。

### 7.2 Unsloth Studio / Desktop 连接说明

在 Windows 主机安装的 Unsloth Studio 中，可在 **Settings → Connections** 添加 Custom / OpenAI-compatible 连接，Base URL 填 `http://<JETSON_IP>:8083/v1` 进行**文生图**；但因 `sd-server` 的 `/v1/images/edits` 存在 img2img 语义限制且单图推理耗时较长，**指令编辑/多图融合仍建议直接使用 `sd-server` 自带 Web UI（`http://<JETSON_IP>:8083/`）或 `/sdcpp/v1/img_gen`**。

---

## 8. 参考资源

- [Qwen/Qwen-Image-2.1 官方模型页（Hugging Face）](https://huggingface.co/Qwen/Qwen-Image-2.1) / [GitHub](https://github.com/QwenLM/Qwen-Image-2.1)
- [unsloth/Qwen-Image-2.1-GGUF（ModelScope）](https://www.modelscope.cn/models/unsloth/Qwen-Image-2.1-GGUF) / [Hugging Face](https://huggingface.co/unsloth/Qwen-Image-2.1-GGUF)
- [Unsloth Qwen-Image-2.1 本地运行指南](https://unsloth.ai/docs/models/qwen-image-2.1)
- [`stable-diffusion.cpp` Qwen-Image-2.1 文档](../stable-diffusion.cpp/docs/models/qwen_image_2.1.md) 与 [Server API 规范](../stable-diffusion.cpp/examples/server/api.md)
- 本仓库其他视觉/多模态指南：[Ideogram 4.6 dev 指南](ideogram-4.6-guide.md) | [Idol 单图转 3DGS 指南](idol-guide.md)
