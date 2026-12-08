#!/usr/bin/env python3
"""Idol (speridlabs/idol) Jetson Orin runner: check, prefetch, Gradio Web UI, and CLI."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import types
import uuid
from pathlib import Path
from typing import Optional

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
IDOL_DIR = REPO_ROOT / "idol-sdk"
DEMO_DIR = IDOL_DIR / "demo"
DEFAULT_OUT_DIR = IDOL_DIR / "outputs"
DEFAULT_WEBUI_OUT_DIR = DEFAULT_OUT_DIR / "webui"
ENV_FILE = IDOL_DIR / ".env"

DEFAULT_WEIGHTS_REPO = "speridlabs/idol"
DEFAULT_DINOV3_REPO = "facebook/dinov3-vith16plus-pretrain-lvd1689m"
DEFAULT_FLUX2_DEV_REPO = "black-forest-labs/FLUX.2-dev"
DEFAULT_FLUX2_KLEIN_REPO = "black-forest-labs/FLUX.2-klein-4B"

IDOL_WEIGHT_FILES = [
    "config.json",
    "denoiser.safetensors",
    "decoder.safetensors",
    "decoder_gs.safetensors",
    "birefnet.safetensors",
]
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")

PROXY_KEYS = (
    "http_proxy",
    "https_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "all_proxy",
    "ALL_PROXY",
)


def _bootstrap_env() -> None:
    if ENV_FILE.is_file():
        for raw in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v

    os.environ.setdefault("HF_HOME", "/mnt/ssd/huggingface")
    os.environ.setdefault("HF_HUB_CACHE", str(Path(os.environ["HF_HOME"]) / "hub"))

    # Avoid HTTP 308 when hf-mirror.com is paired with an upstream HTTP(S) proxy
    has_proxy = bool(os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY"))
    if os.environ.get("IDOL_HF_ENDPOINT"):
        os.environ["HF_ENDPOINT"] = os.environ["IDOL_HF_ENDPOINT"]
    elif has_proxy and os.environ.get("HF_ENDPOINT", "").rstrip("/") == "https://hf-mirror.com":
        os.environ["HF_ENDPOINT"] = "https://huggingface.co"


_bootstrap_env()


def ms_base_dir() -> Path:
    return Path(os.environ.get("IDOL_MS_DIR", str(Path(os.environ["HF_HOME"]) / "idol-models")))


def ms_idol_dir() -> Path:
    return ms_base_dir() / "speridlabs--idol"


def ms_flux2_vae_dir() -> Path:
    return ms_base_dir() / "FLUX.2-klein-4B"


def has_all_idol_files(directory: Path) -> bool:
    return directory.is_dir() and all((directory / f).is_file() for f in IDOL_WEIGHT_FILES)


def has_flux2_vae_files(directory: Path) -> bool:
    vae_dir = directory / "vae"
    return (vae_dir / "config.json").is_file() and (vae_dir / "diffusion_pytorch_model.safetensors").is_file()


def cached_hf_snapshot_dir(repo_id: str, required_files: tuple[str, ...]) -> Optional[Path]:
    from huggingface_hub import try_to_load_from_cache

    resolved: list[Path] = []
    for filename in required_files:
        hit = try_to_load_from_cache(repo_id, filename)
        if not isinstance(hit, str) or not os.path.isfile(hit):
            return None
        resolved.append(Path(hit))
    # Snapshot directory is parent of config.json / relative file
    return resolved[0].parent


def check_hf_repo_access(repo_id: str) -> tuple[str, str]:
    """Return (status, detail). status in {'ok', 'pending_review', 'denied', 'error'}."""
    from huggingface_hub import auth_check, get_token
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    if os.environ.get("HF_HUB_OFFLINE", "0").lower() in ("1", "true", "yes"):
        return "offline", "HF_HUB_OFFLINE=1"
    try:
        auth_check(repo_id)
        return "ok", "已授权"
    except (GatedRepoError, RepositoryNotFoundError) as exc:
        msg = str(exc)
        low = msg.lower()
        if "awaiting a review" in low:
            return "pending_review", "申请审核中（awaiting a review from the repo authors）"
        if get_token() is None:
            return "denied", "未检测到 HF_TOKEN"
        return "denied", "尚未申请或尚未获批访问权限"
    except Exception as exc:
        return "error", f"在线校验异常: {exc}"


def resolve_sources(
    weights_arg: Optional[str] = None,
    dinov3_arg: Optional[str] = None,
    flux2_vae_arg: Optional[str] = None,
) -> dict:
    # 1. Idol main weights
    explicit_weights = weights_arg or os.environ.get("IDOL_WEIGHTS")
    if explicit_weights:
        weights_src = explicit_weights
        weights_ready = os.path.isdir(explicit_weights) or (
            cached_hf_snapshot_dir(explicit_weights, tuple(IDOL_WEIGHT_FILES)) is not None
        )
        weights_note = "显式指定"
    elif has_all_idol_files(ms_idol_dir()):
        weights_src = str(ms_idol_dir())
        weights_ready = True
        weights_note = f"ModelScope 本地缓存 ({weights_src})"
    elif cached_hf_snapshot_dir(DEFAULT_WEIGHTS_REPO, tuple(IDOL_WEIGHT_FILES)) is not None:
        weights_src = str(cached_hf_snapshot_dir(DEFAULT_WEIGHTS_REPO, tuple(IDOL_WEIGHT_FILES)))
        weights_ready = True
        weights_note = f"Hugging Face 本地缓存 ({weights_src})"
    else:
        weights_src = DEFAULT_WEIGHTS_REPO
        weights_ready = False
        weights_note = "尚未缓存（可通过 --prefetch 从 ModelScope 高速拉取）"

    # 2. FLUX.2 VAE
    explicit_vae = flux2_vae_arg or os.environ.get("IDOL_FLUX2_VAE")
    if explicit_vae:
        vae_src = explicit_vae
        vae_status = "ok"
        vae_note = "显式指定"
    else:
        dev_cached = cached_hf_snapshot_dir(
            DEFAULT_FLUX2_DEV_REPO, ("vae/config.json", "vae/diffusion_pytorch_model.safetensors")
        )
        if dev_cached is not None:
            vae_src = str(dev_cached.parent)
            vae_status = "ok"
            vae_note = f"FLUX.2-dev 本地缓存 ({vae_src})"
        else:
            dev_access, _ = check_hf_repo_access(DEFAULT_FLUX2_DEV_REPO)
            if dev_access == "ok":
                vae_src = DEFAULT_FLUX2_DEV_REPO
                vae_status = "ok"
                vae_note = "black-forest-labs/FLUX.2-dev (已授权)"
            elif has_flux2_vae_files(ms_flux2_vae_dir()):
                vae_src = str(ms_flux2_vae_dir())
                vae_status = "ok"
                vae_note = f"ModelScope 本地缓存 (FLUX.2-klein-4B 官方等价 VAE: {vae_src})"
            else:
                klein_cached = cached_hf_snapshot_dir(
                    DEFAULT_FLUX2_KLEIN_REPO, ("vae/config.json", "vae/diffusion_pytorch_model.safetensors")
                )
                if klein_cached is not None:
                    vae_src = str(klein_cached.parent)
                    vae_status = "ok"
                    vae_note = f"Hugging Face 本地缓存 ({vae_src})"
                else:
                    vae_src = DEFAULT_FLUX2_KLEIN_REPO
                    vae_status = "pending_download"
                    vae_note = "FLUX.2-dev 未授权，自动采用官方公开等价源 FLUX.2-klein-4B (可通过 --prefetch 下载)"

    # 3. DINOv3 ViT-H+/16
    dinov3_target = dinov3_arg or os.environ.get("IDOL_DINOV3") or DEFAULT_DINOV3_REPO
    if os.path.isdir(dinov3_target):
        dinov3_src = dinov3_target
        dinov3_status = "ok"
        dinov3_note = f"本地目录 ({dinov3_target})"
    else:
        cached_cfg = cached_hf_snapshot_dir(dinov3_target, ("config.json",))
        cached_single = cached_hf_snapshot_dir(dinov3_target, ("model.safetensors",))
        cached_sharded = cached_hf_snapshot_dir(dinov3_target, ("model.safetensors.index.json",))
        if cached_cfg is not None and (cached_single is not None or cached_sharded is not None):
            dinov3_src = str(cached_cfg)
            dinov3_status = "ok"
            dinov3_note = f"Hugging Face 本地缓存 ({dinov3_src})"
        else:
            dinov3_src = dinov3_target
            dinov3_status, dinov3_note = check_hf_repo_access(dinov3_target)

    return {
        "weights": {"source": weights_src, "ready": weights_ready, "note": weights_note},
        "flux2_vae": {"source": vae_src, "status": vae_status, "note": vae_note},
        "dinov3": {"source": dinov3_src, "status": dinov3_status, "note": dinov3_note},
    }


def download_from_modelscope(repo_id: str, local_dir: Path, allow_patterns: list[str]) -> bool:
    """Download public repository files directly from ModelScope without proxy env vars."""
    local_dir.mkdir(parents=True, exist_ok=True)
    ms_cache = ms_base_dir() / ".ms_cache"
    ms_cache.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    for key in PROXY_KEYS:
        env.pop(key, None)
    env["MODELSCOPE_CACHE"] = str(ms_cache)

    code = (
        "import json, sys; "
        "from modelscope.hub.snapshot_download import snapshot_download; "
        "repo_id, local_dir, patterns = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]); "
        "snapshot_download(model_id=repo_id, local_dir=local_dir, allow_patterns=patterns, max_workers=2)"
    )
    print(f"[ModelScope 直连下载] {repo_id} -> {local_dir}")
    res = subprocess.run(
        [sys.executable, "-c", code, repo_id, str(local_dir), json.dumps(allow_patterns)],
        env=env,
        check=False,
    )
    return res.returncode == 0


def ensure_public_weights_cached(sources: dict, source_mode: str = "auto") -> dict:
    """Prefetch public weights via ModelScope (with HF fallback) if not yet local."""
    w_src = sources["weights"]["source"]
    if w_src == DEFAULT_WEIGHTS_REPO and not has_all_idol_files(ms_idol_dir()):
        ok = False
        if source_mode in ("auto", "modelscope"):
            ok = download_from_modelscope(DEFAULT_WEIGHTS_REPO, ms_idol_dir(), IDOL_WEIGHT_FILES)
        if ok and has_all_idol_files(ms_idol_dir()):
            sources["weights"] = {
                "source": str(ms_idol_dir()),
                "ready": True,
                "note": f"ModelScope 本地缓存 ({ms_idol_dir()})",
            }
        elif source_mode in ("auto", "hf"):
            from huggingface_hub import snapshot_download

            print(f"[Hugging Face 下载] {DEFAULT_WEIGHTS_REPO} -> HF 缓存")
            path = snapshot_download(DEFAULT_WEIGHTS_REPO, allow_patterns=IDOL_WEIGHT_FILES)
            sources["weights"] = {"source": path, "ready": True, "note": f"Hugging Face 缓存 ({path})"}

    v_src = sources["flux2_vae"]["source"]
    if v_src == DEFAULT_FLUX2_KLEIN_REPO and not has_flux2_vae_files(ms_flux2_vae_dir()):
        ok = False
        if source_mode in ("auto", "modelscope"):
            ok = download_from_modelscope(DEFAULT_FLUX2_KLEIN_REPO, ms_flux2_vae_dir(), ["vae/*"])
        if ok and has_flux2_vae_files(ms_flux2_vae_dir()):
            sources["flux2_vae"] = {
                "source": str(ms_flux2_vae_dir()),
                "status": "ok",
                "note": f"ModelScope 本地缓存 (FLUX.2-klein-4B 官方等价 VAE: {ms_flux2_vae_dir()})",
            }
        elif source_mode in ("auto", "hf"):
            from huggingface_hub import snapshot_download

            print(f"[Hugging Face 下载] {DEFAULT_FLUX2_KLEIN_REPO} (vae/*) -> HF 缓存")
            path = snapshot_download(DEFAULT_FLUX2_KLEIN_REPO, allow_patterns=["vae/*"])
            sources["flux2_vae"] = {"source": path, "status": "ok", "note": f"Hugging Face 缓存 ({path})"}
    elif v_src == DEFAULT_FLUX2_DEV_REPO and source_mode in ("auto", "hf"):
        dev_cached = cached_hf_snapshot_dir(
            DEFAULT_FLUX2_DEV_REPO, ("vae/config.json", "vae/diffusion_pytorch_model.safetensors")
        )
        if dev_cached is None:
            from huggingface_hub import snapshot_download

            print(f"[Hugging Face 下载] {DEFAULT_FLUX2_DEV_REPO} (vae/*) -> HF 缓存")
            path = snapshot_download(DEFAULT_FLUX2_DEV_REPO, allow_patterns=["vae/*"])
            sources["flux2_vae"] = {"source": path, "status": "ok", "note": f"Hugging Face 缓存 ({path})"}

    return sources


def print_dinov3_blocked_help(sources: dict) -> None:
    d_info = sources["dinov3"]
    print("\n[阻塞] 无法获取受限编码器 facebook/dinov3-vith16plus-pretrain-lvd1689m：", file=sys.stderr)
    print(f"  当前状态: {d_info['note']}", file=sys.stderr)
    print("  解决步骤:", file=sys.stderr)
    print(f"    1. 登录 Hugging Face 查看/确认申请状态: https://huggingface.co/{DEFAULT_DINOV3_REPO}", file=sys.stderr)
    print("    2. Meta 审核通过后，无需修改任何配置，直接再次运行 scripts/start-idol.sh 即可自动下载并启动。", file=sys.stderr)
    print("    3. 若您在其他机器已有本地权重副本，可通过环境变量指定目录:", file=sys.stderr)
    print("       IDOL_DINOV3=/path/to/dinov3-vith16plus-pretrain-lvd1689m scripts/start-idol.sh\n", file=sys.stderr)


def apply_orin_safeguards(pipeline) -> None:
    """Probe cuDNN SDPA on Orin (sm_87) and fall back to default SDPA if unsupported."""
    if not getattr(pipeline, "cudnn_attention", False):
        return
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    try:
        q = torch.randn(2, 16, 64, 64, device=pipeline.device, dtype=torch.float16)
        with torch.no_grad(), sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            F.scaled_dot_product_attention(q, q, q)
        torch.cuda.synchronize(pipeline.device)
    except Exception as exc:
        print(f"警告: cuDNN SDPA 探测失败 ({exc})，已自动回退到 PyTorch 默认 SDPA。", file=sys.stderr)
        pipeline.cudnn_attention = False


def cmd_check(args) -> int:
    import torch
    from huggingface_hub import HfApi, get_token

    cuda_ok = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
    cap = torch.cuda.get_device_capability(0) if cuda_ok else None
    print(f"PyTorch: {torch.__version__} | CUDA 可用: {cuda_ok} | 设备: {gpu_name} | 算力: {cap}")
    print(f"HF_HOME: {os.environ['HF_HOME']} | HF_ENDPOINT: {os.environ.get('HF_ENDPOINT', '(默认)')}")

    token = get_token()
    if token:
        try:
            who = HfApi().whoami(token=token)
            print(f"Hugging Face 账号: {who.get('name')} ({who.get('fullname', '')})")
        except Exception as exc:
            print(f"Hugging Face 账号校验失败: {exc}")
    else:
        print("Hugging Face 账号: 未登录 (未设置 HF_TOKEN)")

    sources = resolve_sources(args.weights, args.dinov3, args.flux2_vae)
    print("\n模型与编码器状态:")
    print(f"  [1] Idol 主权重  : {'就绪' if sources['weights']['ready'] else '待下载'} | {sources['weights']['note']}")
    print(f"  [2] FLUX.2 VAE   : {sources['flux2_vae']['status']} | {sources['flux2_vae']['note']}")
    print(f"  [3] DINOv3 ViT-H+: {sources['dinov3']['status']} | {sources['dinov3']['note']}")

    if sources["dinov3"]["status"] not in ("ok", "offline"):
        print_dinov3_blocked_help(sources)
        return 2
    return 0


def cmd_prefetch(args) -> int:
    sources = resolve_sources(args.weights, args.dinov3, args.flux2_vae)
    sources = ensure_public_weights_cached(sources, source_mode=args.source)

    d_info = sources["dinov3"]
    if d_info["status"] == "ok":
        if os.path.isdir(d_info["source"]):
            print(f"[DINOv3] 已存在本地缓存: {d_info['source']}")
        else:
            from huggingface_hub import snapshot_download

            print(f"[Hugging Face 下载] {d_info['source']} -> HF 缓存")
            path = snapshot_download(d_info["source"])
            print(f"[DINOv3] 下载完成: {path}")
        print("\n所有模型权重均已准备就绪，可直接运行 scripts/start-idol.sh 启动服务！")
        return 0

    print("\n公开组件（Idol 主权重 + FLUX.2 VAE）预下载完成！")
    print_dinov3_blocked_help(sources)
    return 0 if args.allow_pending else 2


def load_pipeline(args):
    from idol import IdolPipeline

    sources = resolve_sources(args.weights, args.dinov3, args.flux2_vae)
    if sources["dinov3"]["status"] not in ("ok", "offline"):
        print_dinov3_blocked_help(sources)
        raise SystemExit(2)

    sources = ensure_public_weights_cached(sources, source_mode="auto")
    overrides = {
        "dinov3": sources["dinov3"]["source"],
        "flux2_vae": sources["flux2_vae"]["source"],
    }
    print(f"正在加载 IdolPipeline:")
    print(f"  weights   = {sources['weights']['source']}")
    print(f"  dinov3    = {overrides['dinov3']}")
    print(f"  flux2_vae = {overrides['flux2_vae']}")
    print(f"  optimize  = {args.optimize} | dinov3_dtype = {args.dinov3_dtype}")

    pipeline = IdolPipeline.from_pretrained(
        sources["weights"]["source"],
        device=getattr(args, "device", None),
        dinov3_dtype=args.dinov3_dtype,
        optimize=args.optimize,
        image_encoders=overrides,
    )
    apply_orin_safeguards(pipeline)
    return pipeline


def cmd_webui(args) -> int:
    output_dir = Path(args.out_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    pipeline = load_pipeline(args)

    # Inject a drop-in replacement for demo/model.py before importing demo/app.py
    model_mod = types.ModuleType("model")
    model_mod.MODES = {"Synthetic": "synthetic", "Real photo": "real"}
    model_mod.GAUSSIANS = {
        "65,536": 65536,
        "131,072": 131072,
        "262,144": 262144,
        "524,288": 524288,
        "1,048,576": 1048576,
    }
    model_mod.DEFAULTS = {
        "steps": 50,
        "cfg": 3.0,
        "rescale_t": 3.0,
        "gaussians": "262,144",
        "seed": 42,
    }
    model_mod.pipeline = pipeline
    model_mod.OUTPUT_DIR = str(output_dir)

    def generate(image, mode, steps, cfg_strength, rescale_t, seed, num_gaussians):
        output = pipeline(
            image,
            mode=mode,
            seed=seed,
            steps=steps,
            cfg_strength=cfg_strength,
            rescale_t=rescale_t,
            num_gaussians=num_gaussians,
        )
        stem = f"idol-seed{seed}-{num_gaussians}-{uuid.uuid4().hex[:8]}"
        ply_path = output_dir / f"{stem}.ply"
        input_path = output_dir / f"{stem}_input.png"
        cam_path = output_dir / f"{stem}_camera.json"
        output.save_ply(str(ply_path))
        output.preprocessed_image.save(str(input_path))
        cam_path.write_text(json.dumps(output.camera, indent=2), encoding="utf-8")
        return str(ply_path), output.preprocessed_image

    model_mod.generate = generate
    sys.modules["model"] = model_mod

    os.chdir(DEMO_DIR)
    spec = importlib.util.spec_from_file_location("idol_demo_app", DEMO_DIR / "app.py")
    app_mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(app_mod)

    app_mod.demo.queue().launch(
        server_name=args.host,
        server_port=args.port,
        allowed_paths=[str(DEMO_DIR), str(output_dir)],
    )
    return 0


def cmd_cli(args) -> int:
    if os.path.isdir(args.image):
        images = sorted(
            os.path.join(args.image, name)
            for name in os.listdir(args.image)
            if name.lower().endswith(IMAGE_EXTENSIONS)
        )
        if not images:
            raise SystemExit(f"错误: 目录 {args.image} 中未找到图片文件 ({', '.join(IMAGE_EXTENSIONS)})")
    else:
        if not os.path.isfile(args.image):
            raise SystemExit(f"错误: 输入图片不存在: {args.image}")
        images = [args.image]

    os.makedirs(args.out, exist_ok=True)
    pipeline = load_pipeline(args)

    for path in images:
        name = os.path.splitext(os.path.basename(path))[0]
        output = pipeline(
            path,
            mode=args.mode,
            crop_margin=args.crop_margin,
            seed=args.seed,
            steps=args.steps,
            cfg_strength=args.cfg_strength,
            rescale_t=args.rescale_t,
            num_gaussians=args.num_gaussians,
            verbose=True,
        )
        ply_out = os.path.join(args.out, f"{name}.ply")
        png_out = os.path.join(args.out, f"{name}_input.png")
        cam_out = os.path.join(args.out, f"{name}_camera.json")
        output.gaussian.save_ply(ply_out)
        output.preprocessed_image.save(png_out)
        with open(cam_out, "w", encoding="utf-8") as f:
            json.dump(output.camera, f, indent=2)
        print(f"已生成: {ply_out} (同时保存 {png_out}, {cam_out})")
    return 0


def add_common_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--weights", default=None, help="Idol 主权重 Hugging Face 仓库或本地目录")
    parser.add_argument("--dinov3", default=None, help="DINOv3 仓库名或本地目录")
    parser.add_argument("--flux2_vae", default=None, help="FLUX.2 VAE 仓库名或含 vae/ 的本地目录")


def main() -> int:
    parser = argparse.ArgumentParser(description="Idol Jetson AGX Orin 运行器")
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="检查 GPU 环境、Cache 状态与 HF 权限")
    add_common_model_args(p_check)

    p_prefetch = sub.add_parser("prefetch", help="预下载 Idol 公开权重与编码器")
    add_common_model_args(p_prefetch)
    p_prefetch.add_argument("--source", choices=["auto", "modelscope", "hf"], default="auto")
    p_prefetch.add_argument("--allow-pending", action="store_true", help="即使 DINOv3 仍在审核中也返回 0")

    p_webui = sub.add_parser("webui", help="启动官方 Gradio Web UI")
    add_common_model_args(p_webui)
    p_webui.add_argument("--host", default="0.0.0.0")
    p_webui.add_argument("--port", type=int, default=7860)
    p_webui.add_argument("--out-dir", default=str(DEFAULT_WEBUI_OUT_DIR))
    p_webui.add_argument("--dinov3_dtype", choices=["bf16", "fp32"], default="bf16")
    p_webui.add_argument("--no_optimize", dest="optimize", action="store_false")
    p_webui.set_defaults(optimize=True)

    p_cli = sub.add_parser("cli", help="CLI 单图或批量推理生成 .ply")
    add_common_model_args(p_cli)
    p_cli.add_argument("--image", required=True, help="输入图片或图片目录")
    p_cli.add_argument("--out", default=str(DEFAULT_OUT_DIR), help="输出目录")
    p_cli.add_argument("--mode", choices=["synthetic", "real"], default="synthetic")
    p_cli.add_argument("--crop_margin", type=float, default=None)
    p_cli.add_argument("--seed", type=int, default=42)
    p_cli.add_argument("--steps", type=int, default=50)
    p_cli.add_argument("--cfg_strength", type=float, default=3.0)
    p_cli.add_argument("--rescale_t", type=float, default=3.0)
    p_cli.add_argument("--num_gaussians", type=int, default=262144)
    p_cli.add_argument("--device", default=None, choices=["cuda", "mps", "cpu"])
    p_cli.add_argument("--dinov3_dtype", choices=["bf16", "fp32"], default="bf16")
    p_cli.add_argument("--no_optimize", dest="optimize", action="store_false")
    p_cli.set_defaults(optimize=True)

    args = parser.parse_args()
    if args.command == "check":
        return cmd_check(args)
    if args.command == "prefetch":
        return cmd_prefetch(args)
    if args.command == "webui":
        return cmd_webui(args)
    if args.command == "cli":
        return cmd_cli(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
