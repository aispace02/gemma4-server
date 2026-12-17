# Ideogram 4.6 dev (`ideogram-ai/Ideogram-4.6-dev`) 模型介绍、使用与部署指南

> 本文档为 `ideogram-ai/Ideogram-4.6-dev` 的技术梳理、使用参考与部署预案（**当前暂未部署上线，亦未写入 `docker-compose.yml`**），面向本仓库 **NVIDIA Jetson AGX Orin 64GB（JetPack 7.2 / CUDA 13.2.1 / Ubuntu 24.04）** 及通用 CUDA / ROCm 环境整理。

---

## 1. 模型简介与核心特性

**Ideogram 4.6 dev** 是由 Ideogram AI 开源的 **9.3B** 参数图像编辑与文生图模型，主打**高精度局部编辑、多轮连续迭代编辑、多参考图融合**以及**结构化可控文生图**。截至 2026 年 12 月 9 日，其在 Rapidata Multi-step Image Edit（多轮图像编辑）榜单中排名第一。

### 1.1 架构与采样特点

- **单流 34 层 DiT 架构（Flow-Matching）**：文本 token、参考图潜变量 token 与输出图像 token 拼接在同一条序列中，共同经过 34 层单流 Diffusion Transformer 处理，在每一层实现深层跨模态交互。
- **视觉-语言文本编码器（`Qwen3-VL-8B-Instruct`）**：未使用传统的 CLIP 或 T5，而是采用完整的 VLM 作为文本编码器，并提取其中 **13 个中间层**的隐状态拼接，同时保留浅层字面信息与深层组合语义。
- **参考图条件注入**：参考图通过与输出相同的 VAE 编码为潜变量 token（`8×` VAE 下采样 × `4×4` 潜空间分块，每 token 对应原图 `32×32` 像素、512 通道），经独立输入投影后插入文本 token 与输出图像 token 之间。
- **无 CFG 高效采样**：推理时不使用 Classifier-Free Guidance（每步仅需 1 次 Transformer 前向），默认仅需 **12 步**，官方唯一采样预设为 `V4_6_TURBO_12`（`num_steps=12`、`mu=1.25`、`std=2.25`、`alpha=0.25`，采用 `logit_normal` 调度并随分辨率自动偏移）。

### 1.2 Model Zoo 与可用权重版本

官方仓库提供以下三种精度（下载体积均已包含文本编码器、VAE 与 2.9 GB 的 Magic Prompt LoRA）：

| 模型仓库 | 参数量 | 量化精度 | 下载大小 | 支持硬件 | Diffusers 支持 | 显存参考与说明 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `ideogram-ai/Ideogram-4.6-dev` | 9.3B | `bf16`（全精度） | 38 GB | 全部 | 支持 | 需高显存 GPU 或启用 CPU Offload |
| `ideogram-ai/Ideogram-4.6-dev-fp8` | 9.3B | `fp8` | 21 GB | 全部 | 不支持 | 单张 24 GB GPU 可完整装下 |
| `ideogram-ai/Ideogram-4.6-dev-nf4` | 9.3B | `nf4` | 14 GB | CUDA / ROCm | 不支持 | 单张 24 GB GPU 显存余量更充足 |

除上述三个官方仓库外，用于 `stable-diffusion.cpp` 或 ComfyUI 的衍生/量化权重还包括：

- **GGUF 量化权重**：[`leejet/Ideogram-4.6-dev-GGUF`](https://huggingface.co/leejet/Ideogram-4.6-dev-GGUF)（适配 `stable-diffusion.cpp`）。
- **INT8 ConvRot 单文件权重**：[`ideogram-ai/Ideogram-4.6-dev-Comfy`](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy)（`ideogram_4.6_int8_convrot.safetensors`）。

### 1.3 许可协议

- **代码（`ideogram-oss/ideogram4.6`，含 Magic Prompt 系统提示词）**：`Apache-2.0` 协议。
- **模型权重（Model Zoo 三个仓库）**：`Ideogram 4.6 Non-Commercial` 协议。允许非商业研究/个人使用，以及年总营收（含关联方）低于 **100 万美元** 的企业商用；**不得在未经 Ideogram 单独授权的情况下对外提供 API 或托管服务**（超范围商用或 API 合作需联系 `sales@ideogram.ai`）。

---

## 2. 部署前准备（门控权限与认证）

官方权重在 Hugging Face 上为 **Gated（受控）仓库**，未授权直接下载会返回 `404 / GatedRepoError`：

1. 打开所需权重页面（`ideogram-ai/Ideogram-4.6-dev`、`-fp8` 或 `-nf4`），点击 **Agree and access repository** 接受许可协议。
2. 在 [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) 生成 Access Token，然后在终端登录或导出环境变量：

```bash
hf auth login
# 或直接导出 Token：
export HF_TOKEN="hf_..."
```

---

## 3. 部署方法

根据运行环境与需求，共有三种部署路线：

### 3.1 路线 A：基于本仓库 `stable-diffusion.cpp` (`sd-server`) 部署（Jetson Orin 推荐）

`leejet/stable-diffusion.cpp` 已原生支持 Ideogram 4.6 dev，非常适合本机 **Jetson Orin AGX（aarch64 / CUDA 13.2 / 64GB UMA）**，并且能够**直接复用本仓库 `qwen-image` 已有的 `Qwen3-VL-8B-Instruct` GGUF 文本编码器**。

#### 第一步：更新并安装最新版 `stable-diffusion.cpp`

参照仓库 [`README.md` §4.2](../README.md#42-更新-stable-diffusioncppoptsdcpp)，将子模块更新至最新 `master` 并编译安装到独立前缀 `/opt/sdcpp`（静态链接内部 `ggml`，避免与 `/usr/local/lib` 下 `llama.cpp` 的 `ggml` 冲突）。

#### 第二步：准备组件权重

| 组件 | 下载来源 | CLI 参数 | 说明 |
| :--- | :--- | :--- | :--- |
| Ideogram 4.6 dev 主模型 | [GGUF](https://huggingface.co/leejet/Ideogram-4.6-dev-GGUF)、[INT8 ConvRot](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy)、[BF16](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) 或 [FP8](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8) | `--diffusion-model` | 若为分片 Safetensors，传入 `.safetensors.index.json` 并保持分片在同一目录；**不支持官方 NF4** |
| VAE | [FLUX.2 VAE](https://huggingface.co/black-forest-labs/FLUX.2-dev/tree/main)（`flux2_ae.safetensors`）或 4.6 仓库 `vae/diffusion_pytorch_model.safetensors` | `--vae` | Ideogram 4 与 4.6 共用同款 VAE |
| 文本编码器 | [Qwen3-VL-8B-Instruct GGUF](https://huggingface.co/unsloth/Qwen3-VL-8B-Instruct-GGUF/tree/main) | `--llm` | 可直接复用 `/mnt/ssd/huggingface/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf` |

#### 第三步：通过 `sd-cli` 运行或未来接入 `docker-compose.yml`

`sd-cli` 本地命令行验证示例（默认 `12` 步、`CFG=1`）：

```bash
/opt/sdcpp/bin/sd-cli \
  --diffusion-model /mnt/ssd/huggingface/ideogram_4.6_int8_convrot.safetensors \
  --llm /mnt/ssd/huggingface/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf \
  --vae /mnt/ssd/huggingface/vae/flux2_ae.safetensors \
  -p "A ginger cat in a tiny wizard hat reading a spellbook" \
  --steps 12 \
  -W 1024 -H 1024 \
  --offload-to-cpu \
  -s 42 -o ideogram4-6.png
```

如后续决定在本仓库正式常驻 `sd-server` HTTP 服务，可在 `docker-compose.yml` 中沿用 `x-sd-common` 模板新增如下参考服务（**以下仅作预案参考，当前未写入 `docker-compose.yml`**）：

```yaml
  # 参考配置（当前暂未部署）：
  ideogram-4-6:
    <<: *sd-common
    container_name: ideogram-4-6
    command: >
      sd-server
      --diffusion-model /root/.cache/huggingface/<ideogram-4.6-权重文件>
      --vae /root/.cache/huggingface/vae/flux2_ae.safetensors
      --llm /root/.cache/huggingface/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf
      --listen-ip 0.0.0.0
      --listen-port 8084
      --steps 12
      --cfg-scale 1.0
      --offload-to-cpu
      --sage-attn
```

`sd-server` 的 Web UI 也内置了 `Ideogram 4.6 dev (ideogram4-6)` Recipe（包含 `diffusion_model`、`llm`、`vae` 三个槽位），可在界面上传参考图进行编辑。

> **Jetson 部署注意点**：
>
> - **64GB UMA 内存共存**：`qwen4-35b-a3b` 常驻约 31 GiB，若需与生图服务同时运行，建议选用 GGUF 量化权重并开启 `--offload-to-cpu`，或按需启停容器避免 OOM。
> - **与官方 PyTorch 差异**：`stable-diffusion.cpp` 不支持官方 NF4 权重，也不内置官方的 **Magic Prompt** 与 **Snapback**（未编辑区域像素精确还原）功能；接入 Agent 时可由 Agent 主 LLM 直接生成结构化 JSON Prompt 来弥补 Magic Prompt。

---

### 3.2 路线 B：官方 PyTorch 仓库 (`ideogram-oss/ideogram4.6`) 部署

适合需要**完整保留官方 Magic Prompt 与多轮编辑 Snapback** 的 GPU 服务器环境。

#### 1. 安装基础环境与官方包

先按官方指南 [pytorch.org/get-started](https://pytorch.org/get-started) 安装与当前硬件（CUDA / ROCm / Apple Silicon / CPU）匹配的 `PyTorch` 和 `torchvision`，再安装 `ideogram4.6`：

```bash
git clone https://github.com/ideogram-oss/ideogram4.6
cd ideogram4.6
pip install .
# 如需二次开发 src/ideogram4/，改用可编辑安装：
# pip install -e .
```

#### 2. Magic Prompt 服务端部署（三种运行模式）

Ideogram 4.6 dev 在使用结构化 JSON Caption 时效果最好。官方 CLI 默认启用 **Magic Prompt**，将自然语言自动扩写为结构化 JSON 或编辑指令（传 `--no-magic-prompt` 可关闭）：

1. **本地复用模式（默认，省显存但较慢）**
   - 参数：`--magic-prompt-model qwen3-vl-lora`（默认）。
   - 将仓库 `magic_prompt_lora/`（约 2.9 GB）动态挂载到流水线已加载的 Qwen3-VL 文本编码器上，仅在扩写提示词阶段开启 LoRA。**无需 API Key、数据不出本机、不占第二份 LLM 显存**，但 `transformers` 逐 token 生成较慢。

2. **独立 vLLM 服务模式（官方推荐，高吞吐）**
   - 适用于多人/多 Worker 并发或希望把 Magic Prompt 拆到单独 GPU 的场景（官方在 `vLLM 0.34` 上测试通过）：

   ```bash
   # 1) 仅下载 magic_prompt_lora 目录
   hf download ideogram-ai/Ideogram-4.6-dev \
     --include "magic_prompt_lora/*" \
     --local-dir ./Ideogram-4.6-dev

   # 2) 使用 vLLM 启动 Qwen3-VL-8B-Instruct + LoRA（AMD GPU 可用 vllm/vllm-openai-rocm 镜像配合相同参数）
   pip install vllm
   vllm serve Qwen/Qwen3-VL-8B-Instruct \
     --enable-lora --max-lora-rank 128 --enable-tower-connector-lora \
     --lora-modules magic-prompt-llm=./Ideogram-4.6-dev/magic_prompt_lora \
     --dtype bfloat16 \
     --max-model-len 16384 \
     --limit-mm-per-prompt '{"image": 8, "video": 0}' \
     --port 8000
   ```

   - **关键参数说明**：
     - `--lora-modules` 的适配器名称必须为 **`magic-prompt-llm`**，客户端固定按此名称请求。
     - **必须开启 `--enable-tower-connector-lora`**：该 LoRA 同时覆盖视觉编码器，缺失会导致对编辑参考图的理解下降。
     - 若与图像生成模型共用同一张 GPU，需通过 `--gpu-memory-utilization` 限制 vLLM 预留显存比例。
     - 若 vLLM 配置了 `--api-key`，客户端调用时需附带 `--magic-prompt-url-key`。

3. **OpenRouter 托管 LLM 模式**
   - 注册 OpenRouter 并设置 `export MAGIC_PROMPT_API_KEY="..."`，在 CLI 中指定 `--magic-prompt-model claude-opus-v1`（Claude Opus 5.5）或 `--magic-prompt-model gemini-flash-v1`（Gemini 3.8 Flash，更快更省）。注意该模式下提示词和参考图会发送给第三方服务。

#### 3. 可选安全审核（Hive Moderation）

官方 `run_inference.py` 默认尝试通过 Hive 对提示词、参考图和生成图做审核；如未配置密钥则打印警告并跳过：

```bash
export HIVE_TEXT_MODERATION_KEY="..."
export HIVE_VISUAL_MODERATION_KEY="..."
# 或通过参数传递：--hive-text-key / --hive-visual-key
```

---

### 3.3 路线 C：Hugging Face `diffusers` 部署（仅支持 BF16）

需要从源码安装最新 `diffusers` 主分支及新版 `transformers`：

```bash
pip install git+https://github.com/huggingface/diffusers
pip install -U "transformers>=5.18.0" accelerate opencv-python
```

---

## 4. 使用方法

### 4.1 官方 CLI（`run_inference.py`）

- **文生图**（不传 `--reference-image`，**必须**指定 `--width` 与 `--height`）：

```bash
python run_inference.py \
  --prompt "a ginger cat wearing a tiny wizard hat reading a spellbook" \
  --width 1024 --height 1024 \
  --output out.png
```

- **单图编辑**（传入 `--reference-image`，省略宽高时输出尺寸与输入图一致）：

```bash
python run_inference.py \
  --prompt "change the coat to deep green, keep everything else the same" \
  --reference-image portrait.png \
  --output edited.png
```

- **多轮迭代编辑与多参考图融合**：
  - 多轮编辑：将上一次输出 `edited.png` 作为下一轮的 `--reference-image` 即可；默认开启 `--snapback` 保持未修改区域像素不变，避免漂移（整图风格微调可传 `--no-snapback`）。
  - 多图融合：重复传入 `--reference-image`，并在 `--prompt` 中按传入顺序使用 `"image 1"`, `"image 2"` 指代：

```bash
python run_inference.py \
  --prompt "put the jacket from image 1 on the model from image 2" \
  --reference-image jacket.png \
  --reference-image model.png \
  --output out.png
```

- **指定量化权重或独立 vLLM Magic Prompt 服务**：

```bash
python run_inference.py \
  --weights-repo ideogram-ai/Ideogram-4.6-dev-nf4 \
  --prompt "put the jacket from image 2 on the model from image 1" \
  --reference-image model.png \
  --reference-image jacket.png \
  --magic-prompt-model qwen3-vl-lora \
  --magic-prompt-url http://localhost:8000/v1 \
  --seed 42 \
  --output out.png
```

常用 CLI 参数补充：

- `--weights-repo`：默认 `ideogram-ai/Ideogram-4.6-dev`，可填 `-fp8` / `-nf4` 或同结构本地目录。
- `--device`：自动检测 `cuda` -> `mps` -> `cpu`。
- `--no-magic-prompt`：跳过 LLM 扩写，直接把 `--prompt` 文本或 JSON 发给扩散模型。
- `--warn-on-caption-issues`：JSON Caption 校验失败时仅警告而不中断生成。

### 4.2 官方 Python API（`ideogram4`）

适合在 Python 中直接驱动 `Ideogram4_6Pipeline` 与本地/远程 Magic Prompt：

```python
from PIL import Image
from ideogram4 import (
    PRESETS_4_6,
    Ideogram4_6Pipeline,
    Ideogram4_6PipelineConfig,
    Qwen3VlLoraMagicPrompt,
    # 若使用独立 vLLM 服务，改用：
    # Qwen3VlLoraServerMagicPrompt, resolve_lora_dir,
)

pipe = Ideogram4_6Pipeline.from_pretrained(config=Ideogram4_6PipelineConfig())
preset = PRESETS_4_6["V4_6_TURBO_12"]

# 1) 本地复用文本编码器的 Magic Prompt
magic = Qwen3VlLoraMagicPrompt.from_pipeline(pipe, "ideogram-ai/Ideogram-4.6-dev", seed=0)

# 若改用 vLLM 服务：
# magic = Qwen3VlLoraServerMagicPrompt(
#     "http://localhost:8000/v1",
#     resolve_lora_dir("ideogram-ai/Ideogram-4.6-dev", weights=False),
#     seed=0,
# )

# 文生图
caption = magic.expand("a golden retriever on a skateboard", aspect_ratio="1:1")
t2i_images = pipe(
    caption,
    height=1024,
    width=1024,
    num_steps=preset.num_steps,
    mu=preset.mu,
    std=preset.std,
    alpha=preset.alpha,
)

# 图像编辑（reference_images 为二维列表：每个 prompt 对应一个参考图列表）
references = [Image.open("character.png"), Image.open("style.png")]
edit_caption = magic.expand(
    "the character from image 1 as a bronze statue, in the style of image 2",
    reference_images=references,
)
edited_images = pipe(
    edit_caption,
    reference_images=[references],
    num_steps=preset.num_steps,
    mu=preset.mu,
    std=preset.std,
    alpha=preset.alpha,
)
```

### 4.3 Diffusers Python API（`Ideogram46Pipeline`）

```python
import torch
from diffusers import Ideogram46Pipeline
from diffusers.utils import load_image

pipe = Ideogram46Pipeline.from_pretrained(
    "ideogram-ai/Ideogram-4.6-dev",
    dtype=torch.bfloat16,
)
pipe.to("cuda")  # 显存不足时改用：pipe.enable_model_cpu_offload()

# 文生图（默认即 12 步、无 CFG）
image = pipe(
    "a ginger cat wearing a tiny wizard hat reading a spellbook",
    height=1024,
    width=1024,
    generator=torch.Generator("cuda").manual_seed(0),
).images[0]
image.save("ideogram4_6.png")

# 图像编辑（省略 height/width 时沿用第一张参考图尺寸）
reference = load_image(
    "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/astronaut.jpg"
)
edited = pipe(
    "Make the astronaut's suit bright red, keep everything else the same",
    reference_images=[[reference]],
    generator=torch.Generator("cuda").manual_seed(0),
).images[0]
edited.save("ideogram4_6_edit.png")
```

### 4.4 `stable-diffusion.cpp` CLI 与 `sd-server` API 调用要点

- **CLI 图像编辑**：在 `sd-cli` 命令中添加一个或多个 `--ref-image <路径>`，并指定新输出路径 `-o`。
- **HTTP API 图像编辑注意**：若使用 `sd-server`，参照本仓库 [`qwen-image-2.1-guide.md` §4](qwen-image-2.1-guide.md#4-http-api-调用示例) 对 `qwen-image` 的实测经验，文生图可直接调用 OpenAI 兼容端点 `/v1/images/generations`；涉及参考图编辑时建议优先走原生异步端点 `/sdcpp/v1/*`（避免 `/v1/images/edits` 将首图视为 img2img init 图）。

---

## 5. Agent 接入方式

**Ideogram 4.6 dev 不能直接作为对话/推理主模型接入 Agent**（无文本对话、多步规划或 Function Calling 能力），而应作为**图像生成与编辑工具**挂载给主 LLM（如本仓库的 `qwen4-35b-a3b` / `qwen38-27b` 或外部模型）调用：

1. **封装为 MCP Server（通用推荐）**
   - 编写轻量 Python/Node MCP Server，对外暴露 `ideogram_generate` 和 `ideogram_edit` 两个工具，底层转发给本机 `sd-server`（`/v1/images/generations`、`/sdcpp/v1/*`）或官方 Python 推理脚本，可统一接入 Antigravity、Pi / Prime Agent、Claude Code 等客户端。
2. **编写 Agent Skill + CLI 脚本（零常驻封装进程）**
   - 在 Skill 中约定 `sd-cli` 或 `curl` 调用模板与 JSON Prompt 规范，由 Agent 在需要画图或改图时通过 shell 工具执行并返回图像路径。
3. **Pi / Prime Agent 自定义 Tool 扩展**
   - 若配合本仓库 `README.md` §7 的 Pi / Prime Agent 使用，可在 Agent 扩展层注册图像工具直连 `http://<JETSON_IP>:8084`。

> **与 Agent 结合的优势**：当底层采用 `stable-diffusion.cpp` 运行时，虽然没有官方 Magic Prompt，但可直接由 Agent 主模型按第 6 节的 JSON Caption Schema 生成高质量结构化提示词，省去额外部署 Qwen3-VL LoRA 的开销。

---

## 6. 关键限制与提示词指南

### 6.1 分辨率与输入预算限制

- **输出分辨率**：宽高必须为 **16 的倍数**，单边范围 **256 ~ 8192** 像素，总像素面积不超过 **4K（`4096 × 4096`）**，宽高比不超过 **6:1**（或 1:6）。
- **参考图限制**：
  - 系统自动将参考图调整为 **32 像素的倍数**，单张面积不超过 `4096 × 4096`（每边 256 ~ 8192，宽高比不超过 `6:1`，过小或过细长会直接报错）。
  - 单次请求的所有参考图合计不超过 **20,480 个 reference tokens**（每 token 对应 `32 × 32` 像素块）。
- **文本提示词上限**：最多 **2,048 text tokens**。

常用官方支持分辨率速查：

| 场景 | 分辨率 | 宽高比 |
| :--- | :---: | :---: |
| 方形 | `1024 × 1024` | `1:1` |
| 横版摄影 | `1536 × 1024` | `3:2` |
| 竖版人像 | `1024 × 1536` | `2:3` |
| 宽屏 | `1920 × 1088` | `~16:9` |
| 超宽屏 | `2048 × 768` | `~21:9` |
| 4K UHD | `3840 × 2160` | `16:9` |
| 4K 方形 | `4096 × 4096` | `1:1` |
| 手机壁纸 | `1024 × 1792` | `~9:16` |
| 社交横幅 | `1600 × 400` | `4:1` |

### 6.2 提示词编写最佳实践

- **图像编辑**：
  - 每次只描述**一个聚焦的修改**，完成后拿结果继续下一轮。
  - 同时明确写出**哪些部分保持不变**（例如 `keep everything else the same`）。
  - 描述尽量具体：写明新增物体的颜色与材质、用引号精确写出文字内容、风格/材质替换写清起点与终点（例如 `"from brushed steel to pale oak"`）。
  - 多张参考图按传入顺序用 `"image 1"`、`"image 2"` 指代各自用途。
- **文生图**：
  - 直接用自然语言配合 Magic Prompt，或直接编写结构化 JSON Caption（包含 `high_level_description`、`style_description` 与 `compositional_deconstruction`）：
    - 在 `style_description.color_palette` 中传入十六进制色号数组控制配色。
    - 在 `compositional_deconstruction.elements` 中使用 `bbox` 边界框与逐元素描述精确摆放主体、背景和文字位置。

---

## 7. 参考资源

- [Ideogram 4.6 dev 模型主页（Hugging Face）](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev)
- [Ideogram 4.6 dev FP8（Hugging Face）](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8) / [NF4（Hugging Face）](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-nf4) / [Comfy INT8 ConvRot](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy)
- [官方开源推理仓库 `ideogram-oss/ideogram4.6`（GitHub）](https://github.com/ideogram-oss/ideogram4.6)（含 `docs/inference.md`、`docs/prompting.md`、`docs/model_architecture.md`、`docs/pipeline.md`）
- [`leejet/stable-diffusion.cpp` Ideogram 4 / 4.6 文档（GitHub）](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/models/ideogram4.md)
- [`leejet/Ideogram-4.6-dev-GGUF`（Hugging Face）](https://huggingface.co/leejet/Ideogram-4.6-dev-GGUF)
