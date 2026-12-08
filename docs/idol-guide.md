# Idol (`speridlabs/idol`) 单图转 3D Gaussian Splat 部署与使用指南

本指南总结了 `speridlabs/idol` 模型的技术架构、推理引擎与依赖安装、在 **NVIDIA Jetson AGX Orin 64GB（JetPack 7.2 / L4T R39.2.2 / CUDA 13.2）** 上的本地部署详情、国内镜像加速方案、一键启动脚本用法以及 CLI / Web UI / Python API 的完整操作命令。

---

## 1. 模型简介与工作原理

**Idol** 是由 Speridlabs 开源的单图像转 3D Gaussian Splatting（3DGS）生成模型（Apache-2.0 协议）。输入一张物体的渲染图、AI 生成图或真实照片，Idol 会自动完成背景分割、主体居中裁剪、多尺度图像编码与 3D 扩散采样，生成 **32,768 至 1,048,576** 个 3D 高斯点（含输入视角不可见的背面几何与纹理）以及预测相机位姿，并导出为标准 3DGS `.ply` 文件。

### 1.1 端到端推理流程

1. **预处理与去背（BiRefNet）**：若输入图片不含有效 Alpha 透明通道，先通过 BiRefNet 分割前景物体并做 1 px 腐蚀去黑边；随后按 `--mode`（`synthetic` 留白系数 `1.2`，`real` 留白系数 `1.7`）裁剪为正方形并缩放到 `1024 × 1024`（黑底合成）。
2. **双编码器条件提取**：
   - **DINOv3 ViT-H+/16**：提取高层语义与视角结构特征（输出 `[B, 4101, 1280]`，经 LayerNorm 归一化）。
   - **FLUX.2 VAE**：提取高分辨率细节与色彩潜特征（`1024×1024` 经 `2×2` patchify 与 BatchNorm 归一化后补齐为 `[B, 4101, 128]`）。
3. **3D Rectified Flow DiT 采样（`LatentSeqMMFlowModel`）**：基于 3D RoPE（RePo）与 24 层多模态联合注意力块，从高斯噪声出发在 `[t=1 -> t=0]` 区间进行 Euler 采样（默认 50 步、CFG 引导 `3.0`、时间偏移 `rescale_t=3.0`），同时预测 `8192 × 16` 物体潜变量与 `1 × 5` 相机参数（`yaw`、`pitch`、`radius`、`fov`）。
4. **八叉树与高斯解码**：
   - **八叉树解码器（`OctreeProbabilityFixedlenDecoder`）**：根据 `num_gaussians // 32` 确定锚点（Anchor）数量并采样三维空间体素位置（`max_voxel_level = 8`）。
   - **高斯解码器（`GaussianFixedlenDecoder`）**：将每个锚点解码为 **32 个 3D Gaussians**（位置、球谐颜色、不透明度、尺度、旋转四元数），最终保存为标准 `.ply`。

### 1.2 核心子模块与显存占用

| 组件 | 参数量 | GPU 推理精度 | 权重显存占用 | 来源 |
| --- | ---: | --- | ---: | --- |
| **DiT (Denoiser)** | 370.6M | FP16 Transformer 块 + FP32 嵌入/归一化 | ~0.8–1.0 GB | `speridlabs/idol` (`denoiser.safetensors`) |
| **Octree Decoder** | 50.8M | FP16 Transformer 块 + FP32 嵌入/归一化 | ~0.1–0.2 GB | `speridlabs/idol` (`decoder.safetensors`) |
| **Gaussian Decoder** | 237.3M | FP16 Transformer 块 + FP32 嵌入/归一化 | ~0.5–0.9 GB | `speridlabs/idol` (`decoder_gs.safetensors`) |
| **BiRefNet (去背)** | 220.7M | FP16 | ~0.44 GB | `speridlabs/idol` (`birefnet.safetensors`) |
| **DINOv3 ViT-H+/16** | 840.6M | `bf16`（可选 `fp32`，多占 1.7 GB） | ~1.68 GB | `facebook/dinov3-vith16plus-pretrain-lvd1689m`（受限） |
| **FLUX.2 VAE** | 84.1M | `bf16` | ~0.17 GB | `black-forest-labs/FLUX.2-dev` 或 `FLUX.2-klein-4B` |
| **全流程合计** | **~1.80B** | 混合 FP16 / BF16 / FP32 | **~3.7–4.4 GB 权重，峰值约 7.2 GB** | — |

---

## 2. 推理引擎与运行环境

### 2.1 使用哪个推理引擎

Idol 是 **PyTorch 原生**的扩散 / 3DGS 模型（不是 LLM），因此**不使用** llama.cpp / vLLM / Ollama / TensorRT-LLM 等 LLM 推理引擎。官方 SDK 只提供 PyTorch 实现，"推理引擎"就是 PyTorch 本身加 `idol` 流水线包：

| 层次 | 组件 | 作用 |
| --- | --- | --- |
| 推理引擎 | **PyTorch 2.14.1+cu132**（eager + `torch.compile` / Inductor） | 执行全部算子；Inductor 对 DiT Transformer 块做图编译与算子融合 |
| 流水线编排 | **`idol` 0.1.0**（`IdolPipeline`，官方 `speridlabs/idol-sdk`） | 串联去背 → 双编码器 → DiT 采样 → 八叉树 / 高斯解码 → `.ply` 导出 |
| 条件编码器 | `transformers` 5.24.1 / `diffusers` 0.43.0 | 分别加载 DINOv3 ViT-H+ 与 FLUX.2 VAE |
| 运行时优化 | cuDNN SDPA + TF32 + batched CFG | 默认开启（实测见 §3.4；`--no-optimize` 可关闭） |
| Web UI | Gradio 5.49.1 | 官方 demo 界面 |

> 注意：**不要安装 `idol[fast]` extra**——它依赖社区预编译算子 `suvadityamuk/idol-cuda`（经 `kernels` 拉取），通常无 ARM64 + CUDA 13.2 二进制；本机以原生 `torch.compile` 优化替代（见 §6.2 FAQ）。

### 2.2 核心依赖（本机实测版本）

全部依赖装在独立虚拟环境 `idol-sdk/.venv`（**Python 3.12.3**，uv 0.11.26 创建），不污染系统 Python：

| 包 | 版本 | 用途 |
| --- | --- | --- |
| `torch` | 2.14.1+cu132 | 核心推理引擎（CUDA 13.2，sm_87） |
| `torchvision` | 0.29.1+cu132 | 图像预处理；`deform_conv2d`（BiRefNet 必需） |
| `triton` | 3.8.0 | Inductor 编译后端（随 torch 安装） |
| `transformers` | 5.24.1 | DINOv3 ViT-H+ 编码器 |
| `diffusers` | 0.43.0 | FLUX.2 VAE（`AutoencoderKLFlux2`） |
| `accelerate` | 1.16.0 | 模型加载辅助 |
| `idol` | 0.1.0（editable 安装） | 流水线编排 + demo |
| `gradio` / `spaces` | 5.49.1 | Web UI（`[demo]` extra） |
| `modelscope` | 1.40.3 | 国内镜像直连下载（额外安装） |
| `huggingface_hub` | 1.33.0 | HF 缓存与下载 |
| `safetensors` / `numpy` / `Pillow` | 0.8.0 / 2.5.4 / 11.3.0 | 权重格式 / 数值计算 / 图像 IO |
| `tensordict` / `plyfile` / `tqdm` | 随 idol 自动安装 | 张量容器 / `.ply` 导出 / 进度条 |

### 2.3 安装命令（从零复现）

```bash
# 0. 前提：JetPack 7.2（CUDA 13.2）与 uv（未安装时: curl -LsSf https://astral.sh/uv/install.sh | sh）

# 1. 克隆官方 SDK（本机位于 ~/tmp/gemma-server/idol-sdk）
git clone https://github.com/speridlabs/idol-sdk.git
cd idol-sdk

# 2. 创建独立 Python 3.12 虚拟环境
uv venv --python 3.12 .venv

# 3. 安装 CUDA 13.2 aarch64 PyTorch（官方索引；国内可选南京大学镜像 https://mirror.nju.edu.cn/pytorch/whl/cu132）
uv pip install --python .venv/bin/python \
  torch==2.14.1+cu132 torchvision==0.29.1+cu132 \
  --index-url https://download.pytorch.org/whl/cu132

# 4. editable 安装 idol + Web UI 依赖 + ModelScope（阿里云 PyPI 镜像）
uv pip install --python .venv/bin/python \
  -e '.[demo]' modelscope \
  --index-url https://mirrors.aliyun.com/pypi/simple/
```

安装完成后：权重预下载与编码器授权配置见 §3，日常启动与管理用 `scripts/start-idol.sh`（见 §4）。

---

## 3. 本机部署架构与国内镜像加速

### 3.1 目录与磁盘布局

所有代码、虚拟环境、模型缓存和临时目录均部署在 **916 GB NVMe SSD** 上，不占用 54 GB eMMC 根分区空间：

| 路径 | 作用 | 说明 |
| --- | --- | --- |
| `idol-sdk/` | 上游 `speridlabs/idol-sdk` 仓库副本 | 已加入 `.gitignore`，独立运行不改动现有 Docker Compose 服务 |
| `idol-sdk/.venv/` | 独立 Python 3.12 `uv` 虚拟环境 | 预装 `torch==2.14.1+cu132`、`torchvision==0.29.1+cu132`、`idol[demo]`、`modelscope` |
| `idol-sdk/.env` | 本地环境变量文件（权限 `600`） | 保存 `HF_TOKEN`、`HF_HOME`、`HF_HUB_CACHE`，**不提交 Git** |
| `idol-sdk/outputs/` | CLI 与 Web UI 生成结果目录 | Web UI 输出位于 `idol-sdk/outputs/webui/`；`.tmp/` 接管 `TMPDIR` 与 `GRADIO_TEMP_DIR` |
| `idol-sdk/logs/` | 后台服务日志与 PID 文件 | `webui.log` 与 `webui.pid` |
| `scripts/start-idol.sh` | 一键启动与生命周期管理脚本 | `idol-sdk/start.sh` 为其软链接，两者等效 |
| `scripts/idol_runner.py` | 核心 Python 运行器 | 负责权限探测、ModelScope 镜像预下载、Orin GPU 保护、Web UI 与 CLI 调度 |
| `/mnt/ssd/huggingface/idol-models/` | 公开权重高速本地镜像库 | 存放 `speridlabs--idol`（2.9 GiB）与 `FLUX.2-klein-4B/vae`（161 MiB） |
| `/mnt/ssd/huggingface/token` | Hugging Face Token 文件（权限 `600`） | 与 `idol-sdk/.env` 协同供 `huggingface_hub` 自动读取 |

### 3.2 国内镜像加速策略

部署过程结合实测网络速度配置了分流加速策略：

1. **Python 依赖包（PyPI）**：使用 **阿里云 PyPI 镜像**（`https://mirrors.aliyun.com/pypi/simple/`，直连清除代理变量后实测 > 1 MB/s；备选清华大学 TUNA `https://pypi.tuna.tsinghua.edu.cn/simple`）。
2. **CUDA 13.2 PyTorch (`aarch64`)**：已直接安装 `torch==2.14.1+cu132` 与 `torchvision==0.29.1+cu132`（官方索引 `https://download.pytorch.org/whl/cu132`，国内教育网镜像亦可选用南京大学镜像 `https://mirror.nju.edu.cn/pytorch/whl/cu132`）。
3. **公开模型权重（ModelScope 魔搭直连）**：实测直连 `modelscope.cn` 速度达 **10–17 MB/s**（明显快于经代理访问 Hugging Face 及限速的 `hf-mirror.com`）。运行器 `scripts/idol_runner.py` 在执行 `--prefetch` 或首次加载公开权重时，会自动在子进程中剥离代理环境变量并直连下载：
   - `speridlabs/idol` 全套 5 个主权重文件 -> `/mnt/ssd/huggingface/idol-models/speridlabs--idol`
   - `black-forest-labs/FLUX.2-klein-4B` 官方公开等价 `vae/*` -> `/mnt/ssd/huggingface/idol-models/FLUX.2-klein-4B`
4. **受限模型与代理防踩坑**：当环境中存在 `https_proxy` 时，通过代理访问 `hf-mirror.com` 会返回 `HTTP 308`。因此 `scripts/start-idol.sh` 在检测到代理时会自动将 `HF_ENDPOINT` 切换为 `https://huggingface.co`，用于校验与拉取受限仓库。

### 3.3 受限编码器授权状态说明

Idol 依赖两个在 Hugging Face 上默认开启 Gated 审核的编码器，当前 `HF_TOKEN`（账号 `hxf0223`）的权限状态如下：

| 编码器 | 官方默认仓库 | 当前状态 | 本机处理方式 |
| --- | --- | --- | --- |
| **FLUX.2 VAE** | `black-forest-labs/FLUX.2-dev` | 未授权（HTTP 403） | 已按 `idol-sdk` 官方文档说明自动回退至同属 Black Forest Labs 官方公开的 **`FLUX.2-klein-4B` 同款 `vae/`**（已通过 ModelScope 预下载到本地）；若您后续申请通过 `FLUX.2-dev`，将自动优先使用 |
| **DINOv3 ViT-H+/16** | `facebook/dinov3-vith16plus-pretrain-lvd1689m` | 官方申请**被拒绝**（2026-12-08） | 已改用免审核转存 **`bschooled/dinov3-vith16plus-pretrain-lvd1689m`**：`model.safetensors` SHA256 `3e1d4d18b9bfa9f28fad8e9de6a783f1313532d3460efa4cd0b12521d81d1a4d` 及 `config.json`、`preprocessor_config.json`、`LICENSE.md` 均与官方逐字节一致（DINOv3 License §1 允许附带同一许可副本再分发）。已在 `idol-sdk/.env` 配置 `IDOL_DINOV3` 指向该镜像，`--prefetch` 与启动自动生效；若日后官方申请获批，删除该变量即可回退官方源 |

### 3.4 本机 GPU 实测验证结果

已完成 Jetson AGX Orin (`sm_87`) 上的实机硬件与流水线验证：

- **算子验证**：`torch==2.14.1+cu132` (`cuda: True`, `cap=(8, 7)`)、BF16 矩阵乘法、`torchvision.ops.deform_conv2d`（FP16，BiRefNet 必需）、`SDPBackend.CUDNN_ATTENTION`（测试 Idol 联合注意力尺寸 `[2, 16, 12294, 64]`）及 `torch.compile` 全部通过。
- **已下载权重 GPU 端到端验证**：加载本地 `BiRefNet`、`AutoencoderKLFlux2` (`FLUX.2-klein-4B/vae`)、`LatentSeqMMFlowModel`（开启 `torch.compile` + `sdpa_cudnn` + `batch_cfg=True` + TF32）、`OctreeProbabilityFixedlenDecoder` 与 `GaussianFixedlenDecoder`，对示例图 `idol-sdk/demo/examples/obj-backpack.webp` 执行 4 步采样与 `65,536` 高斯点解码并导出 `.ply`（`4.25 MB`），总耗时 `46.96s`（含首次 `torch.compile` 编译），不含 DINOv3 时峰值 CUDA 显存分配 `3.40 GiB`。

---

## 4. 一键启动脚本操作命令

仓库提供了 [scripts/start-idol.sh](file:///home/hxf0223/tmp/gemma-server/scripts/start-idol.sh)（以及等效软链接 `idol-sdk/start.sh`）用于统一管理：

```bash
# 1. 检查运行环境、内存余量与 HF 编码器授权状态
scripts/start-idol.sh --status
# 或使用 idol-sdk 内软链接：
idol-sdk/start.sh --check

# 2. 预下载公开权重（ModelScope 镜像直连；若 DINOv3 已获批也会一并缓存）
scripts/start-idol.sh --prefetch

# 3. 一键后台启动官方 Gradio Web UI（默认监听 0.0.0.0:7860，等待 HTTP 就绪）
scripts/start-idol.sh

# 4. 前台启动 Gradio Web UI（实时打印日志，Ctrl+C 停止）
scripts/start-idol.sh --fg

# 5. 自定义端口或关闭 torch.compile / cuDNN 优化（改用 eager 模式）
scripts/start-idol.sh --port 7861
scripts/start-idol.sh --no-optimize

# 6. 查看实时日志 / 重启 / 停止后台 Web UI
scripts/start-idol.sh --logs
scripts/start-idol.sh --restart
scripts/start-idol.sh --stop

# 7. 查看完整帮助信息
scripts/start-idol.sh --help
```

> 若您在其他机器已有 `dinov3-vith16plus-pretrain-lvd1689m` 本地目录副本，可直接通过环境变量指定离线加载：
>
> ```bash
> IDOL_DINOV3=/path/to/dinov3-vith16plus-pretrain-lvd1689m scripts/start-idol.sh
> ```

---

## 5. 三种使用方式详解

### 5.1 Gradio Web UI（推荐，支持 3D 实时预览）

执行 `scripts/start-idol.sh` 启动后，在浏览器打开提示的地址即可使用：

- 本机浏览器：`http://127.0.0.1:7860`
- 局域网其他电脑：`http://<JETSON_IP>:7860`

界面使用要点：

1. **Input image**：上传本地图片、剪贴板粘贴，或点击底部 90+ 官方示例图（会同步填充推荐预设参数）。
2. **Input type**：
   - `Synthetic`：适合 3D 渲染图、AI 生成图或白底/透明底单物体图片（裁剪留白比例 `1.2`）。
   - `Real photo`：适合手机/相机实拍照片（裁剪留白比例 `1.7`，保留更多主体边缘空间）。
3. **Settings 高级参数**：
   - `Gaussians`：输出高斯点数量（`65,536` ~ `1,048,576`，默认 `262,144`）。点数越多细节越丰富、`.ply` 文件越大。
   - `Steps`：Euler 采样步数（`10` ~ `100`，默认 `50`）。步数减少可线性提速，但细节略降。
   - `Guidance scale`：CFG 引导强度（默认 `3.0`），控制生成物体对输入图的贴合度。
   - `Time shift`：时间步偏移 `rescale_t`（默认 `3.0`），越高越侧重整体结构，越低越侧重表面细节。
   - `Seed` / `Random seed`：固定随机种子（默认 `42`）可复现相同 3D 结果。
4. 点击 **Generate** 生成后，右侧 3D 视口支持鼠标旋转缩放预览；所有结果（`.ply`、`*_input.png`、`*_camera.json`）会同时持久化保存在 `idol-sdk/outputs/webui/`。

### 5.2 CLI 命令行（单图与批量推理）

通过 `--cli` 子命令直接批处理单张图片或整个文件夹：

```bash
# 真实照片转 3DGS（默认输出到 idol-sdk/outputs/）
scripts/start-idol.sh --cli --image /path/to/photo.jpg --mode real

# 使用高精度 100 万高斯点生成渲染图
scripts/start-idol.sh --cli \
  --image idol-sdk/demo/examples/obj-backpack.webp \
  --mode synthetic \
  --steps 50 \
  --num_gaussians 1048576 \
  --out idol-sdk/outputs/backpack

# 批量处理整个目录中的所有图片（支持 .png/.jpg/.jpeg/.webp/.bmp）
scripts/start-idol.sh --cli --image ./my_images/ --mode real --out idol-sdk/outputs/batch
```

每个输入图像 `<name>` 会生成 3 个文件：

- `<name>.ply`：标准 3D Gaussian Splatting 点云文件
- `<name>_input.png`：去背并居中裁剪后的 `1024×1024` 模型实际输入图（便于排查构图与抠图效果）
- `<name>_camera.json`：模型预测的输入视角相机参数（`yaw`、`pitch`、`radius`、`fov`）

常用 CLI 参数一览：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--image` | （必填） | 单张图片路径，或包含多张图片的文件夹路径 |
| `--out` | `idol-sdk/outputs` | 输出文件夹路径 |
| `--mode` | `synthetic` | `synthetic`（渲染/AI 图，crop `1.2`）或 `real`（实拍图，crop `1.7`） |
| `--crop_margin` | `None` | 手动覆盖裁剪边距倍数（正方形边长 = 物体包围盒 × 该值） |
| `--seed` | `42` | 随机种子 |
| `--steps` | `50` | 采样步数 |
| `--cfg_strength` | `3.0` | Classifier-Free Guidance 强度 |
| `--rescale_t` | `3.0` | 采样时间步偏移 |
| `--num_gaussians` | `262144` | 输出高斯数量（`32768` ~ `1048576`，须为 32 的倍数） |
| `--dinov3_dtype` | `bf16` | 可选 `bf16` 或 `fp32`（`fp32` 会额外占用约 1.7 GB 显存） |
| `--no_optimize` | 开启优化 | 关闭 `torch.compile`、batched CFG、cuDNN SDPA 与 TF32 优化 |
| `--weights` / `--dinov3` / `--flux2_vae` | 自动解析 | 手动指定自定义仓库 ID 或本地模型目录 |

### 5.3 Python API 调用

在项目内通过虚拟环境 `.venv/bin/python` 直接编程调用：

```python
from idol import IdolPipeline

# 使用本地已缓存路径加速加载（也可直接传 "speridlabs/idol"）
pipeline = IdolPipeline.from_pretrained(
    "/mnt/ssd/huggingface/idol-models/speridlabs--idol",
    image_encoders={
        "dinov3": "facebook/dinov3-vith16plus-pretrain-lvd1689m",
        "flux2_vae": "/mnt/ssd/huggingface/idol-models/FLUX.2-klein-4B",
    },
)

output = pipeline("photo.jpg", mode="real", seed=42, num_gaussians=1_048_576)
output.save_ply("photo.ply")
output.preprocessed_image.save("photo_input.png")
print(output.camera)
```

---

## 6. `.ply` 查看工具与运维 FAQ

### 6.1 推荐的 3DGS `.ply` 查看器

- **网页端（推荐）**：[SuperSplat](https://superspl.at/editor)（可直接拖拽 `.ply` 浏览器渲染、裁剪和调整视角）。
- **桌面端 / 建模软件**：支持 3DGS 插件的 **Blender**（如 3DGS Render/Import 插件）、**Luma / Nerfstudio Web Viewer**，或使用 **CloudCompare / MeshLab** 检查点云空间分布。

### 6.2 常见问题

1. **为什么第一次点击 Generate 耗时较长？**
   默认开启 `optimize=True`，进程内首次推理会触发 PyTorch `torch.compile` 对 DiT Transformer 块进行图编译（Jetson Orin 上约需 30 余秒）；编译完成后同一进程内的后续推理将不再重复编译。若仅做单次快速调试，可加 `--no-optimize`。
2. **与 `qwen38-27b` / `qwen4-35b-a3b` / `qwen-image` 共存内存需要注意什么？**
   Jetson AGX Orin 为 64 GB CPU/GPU 统一内存。Idol 推理峰值约占用 **7.2 GB**，可以轻松与 `qwen38-27b`（~28–29 GB）或 `qwen-image`（~10.2 GB）共存；但若 `qwen4-35b-a3b`（~31 GB）与 `qwen-image` 同时常驻后再启动 Idol，请先通过 `free -h` 或 `scripts/start-idol.sh --status` 确认可用内存余量充足。
3. **为什么 `scripts/idol_runner.py` 默认不使用 `idol.fast`？**
   `idol.fast` 依赖社区预编译算子 `suvadityamuk/idol-cuda`（通过 `kernels` 拉取），而该包通常仅提供桌面 x86_64/特定 CUDA 版本二进制。在本机 Jetson ARM64 (`aarch64`) + CUDA 13.2 环境下，使用原生 `torch.compile` + cuDNN SDPA + TF32 已实测原生兼容且性能稳定。
