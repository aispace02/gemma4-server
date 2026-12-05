# =============================================================================
# 针对 JetPack 7.2 (L4T 39.2 / Ubuntu 24.04 / CUDA 13.2.1) 的 llama-server 运行环境
# 目标平台: NVIDIA Jetson Orin AGX (Ampere, CUDA Compute Capability sm_87)
#
# 设计思路:
#   llama.cpp 在宿主机上编译并安装到 /usr/local，通过 docker-compose.yml 的
#   volume 挂载注入容器，容器本身只需提供运行时依赖库（libcurl 等）。
#
#   优势:
#     - Docker build 几乎瞬间完成（无编译步骤）
#     - 宿主机更新 llama.cpp 后只需 docker compose restart，无需重新 build
#     - llama.cpp 源码由 git submodule (./llama.cpp) 统一管理
#
#   宿主机更新 llama.cpp 并重新编译:
#     git submodule update --init --remote --checkout llama.cpp
#     cmake -S llama.cpp -B llama.cpp/build -G Ninja \
#         -DCMAKE_BUILD_TYPE=Release \
#         -DGGML_NATIVE=ON \
#         -DGGML_CUDA=ON \
#         -DCMAKE_CUDA_ARCHITECTURES=87-real \
#         -DGGML_CUDA_FA=ON \
#         -DGGML_CUDA_FA_QUANTS="f16-f16;bf16-bf16;q8_0-q8_0;q8_0-q4_0;q4_0-q4_0" \
#         -DGGML_CUDA_GRAPHS=ON \
#         -DGGML_CUDA_NO_VMM=ON \
#         -DGGML_CUDA_COMPRESSION_MODE=speed \
#         -DGGML_CUDA_NCCL=OFF \
#         -DGGML_CUDA_CCCL_VERSION=v3.4.3 \
#         -DLLAMA_BUILD_TESTS=OFF \
#         -DLLAMA_BUILD_EXAMPLES=OFF
#     cmake --build llama.cpp/build --parallel
#     sudo cmake --install llama.cpp/build --prefix /usr/local
#     sudo ldconfig
#     docker compose restart   # 无需 build，直接重启即可
#
#   注: GGML_CUDA_FA_ALL_QUANTS 已被上游弃用（仍可用但打印警告），
#       统一改用 GGML_CUDA_FA_QUANTS（此处只编译本机实际用到的 K/V 组合）；
#       CCCL 3.4.3 用于启用 CUB DeviceTopK 快速采样路径并修复旧版竞态
#       （详见 README 4.1 节）。
#
# 注意: 在 Jetson 上 runtime: nvidia 会自动将宿主机 CUDA 13.2.1 驱动库
#       挂载进容器，宿主机编译的 ARM aarch64 二进制在容器内可直接运行。
#
# 本镜像同时被 qwen-image 服务复用: stable-diffusion.cpp 在宿主机编译安装到
# /opt/sdcpp (独立前缀, 避免与 llama.cpp 的 ggml 库冲突), 由 docker-compose.yml
# 的 x-sd-common 锚点将 /opt/sdcpp/bin 只读挂载进容器。静态链接, 无额外运行时
# 依赖, 本 Dockerfile 无需为 sd-server 做任何改动。
# =============================================================================

# 使用与宿主机 OS 一致的 Ubuntu 24.04 基础镜像（仅运行时，无需 devel）
# runtime 镜像体积远小于 devel 镜像
FROM nvcr.io/nvidia/cuda:13.2.1-runtime-ubuntu24.04

# 安装运行时依赖
# libcurl4: 在 Ubuntu 24.04 下会自动一并安装 libssl3t64 与 ca-certificates，
#           满足新版 llama-server (LLAMA_OPENSSL=ON) 对 libssl/libcrypto 的依赖
# libgomp1: OpenMP 并行计算支持（llama.cpp 需要）
RUN apt-get update && apt-get install -y --no-install-recommends \
        libcurl4 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# /usr/local/bin 和 /usr/local/lib 由 docker-compose.yml 从宿主机挂载
# 此处无需任何编译或安装步骤

WORKDIR /

# CMD 由 docker-compose.yml 的 command 字段控制
