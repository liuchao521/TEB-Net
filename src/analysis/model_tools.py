"""Strict checkpoint loading, real forward timing, and static TEB inspection."""

from __future__ import annotations

import importlib.metadata
import inspect
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .results import file_sha256

ROOT = Path(__file__).resolve().parents[2]
TEB_SOURCE = ROOT / "src/models/TEB_Net/teb_net.py"
SS2D_SOURCE = ROOT / "src/models/ss2d.py"


def software_info() -> dict:
    packages = {}
    for name in ("numpy", "scipy", "scikit-learn", "matplotlib", "albumentations", "timm", "einops", "fvcore", "mamba-ssm"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": platform.python_version(), "torch": str(torch.__version__),
            "cuda": torch.version.cuda, "platform": platform.platform(), "packages": packages}


def checked_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Use cpu or cuda; no automatic device substitution")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; run TEB forward analysis on the CUDA server")
    return device


def load_checkpoint(model: nn.Module, path: str | Path, model_name: str) -> dict:
    """Load exact factory state or its Lightning model. namespace, safely."""
    from src.models.segmentation_factory import normalize_segmentation_model_name

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("Expected a state_dict or Lightning checkpoint mapping")
    metadata = checkpoint.get("hyper_parameters", {})
    declared = metadata.get("model_name") if isinstance(metadata, dict) else None
    if declared and normalize_segmentation_model_name(declared) != normalize_segmentation_model_name(model_name):
        raise ValueError("Checkpoint model_name does not match requested model")
    saved_config = metadata.get("config") if isinstance(metadata, dict) else None
    core = getattr(model, 'model', model)
    saved_model = saved_config.get('model', {}) if isinstance(saved_config, dict) else {}
    saved_id = saved_model.get('reconstruction_id') if isinstance(saved_model, dict) else None
    if saved_id and hasattr(core, 'reconstruction_id') and saved_id != core.reconstruction_id:
        raise ValueError('Checkpoint reconstruction_id does not match the current article model')
    if hasattr(core, "ablation_variant") and isinstance(saved_model, dict):
        saved_variant = saved_model.get("ablation_variant", "B0")
        if saved_config is not None and saved_variant != core.ablation_variant:
            raise ValueError("Checkpoint TEB ablation variant does not match the evaluation config")
    state = checkpoint.get("state_dict", checkpoint)
    expected = set(model.state_dict())
    if not isinstance(state, dict):
        raise ValueError("Invalid state_dict")
    if set(state) != expected and any(k.startswith("model.") for k in state):
        stripped = {k[len("model."):]: v for k, v in state.items() if k.startswith("model.")}
        if set(stripped) == expected:
            state = stripped
    model.load_state_dict(state, strict=True)
    result = {"checkpoint_sha256": file_sha256(path), "checkpoint_load": "strict_weights_only"}
    if isinstance(saved_config, dict) and isinstance(saved_config.get("preprocessing"), dict):
        # Export only the supported preprocessing settings, never arbitrary
        # checkpoint metadata, local paths, or patient information.
        result["checkpoint_preprocessing"] = canonical_preprocessing(saved_config["preprocessing"])
    return result


def canonical_preprocessing(settings: dict) -> dict:
    """The settings actually read by the current 2D validation pipeline."""
    return {"image_size": list(settings.get("image_size", [512, 512])),
            "crop_size": list(settings["crop_size"]) if settings.get("crop_size") else None,
            "normalize": bool(settings.get("normalize", False)),
            "clip_range": list(settings["clip_range"]) if settings.get("clip_range") else None}


def check_preprocessing(provenance: dict, settings: dict) -> None:
    saved = provenance.get("checkpoint_preprocessing")
    if saved is not None and saved != canonical_preprocessing(settings):
        raise ValueError("Evaluation preprocessing differs from checkpoint training config; use the original matching config")


def build_model(name: str, checkpoint: str | None = None, internal_size: int | None = None,
                *, teb_variant: str = "B0"):
    from src.models.segmentation_factory import create_segmentation_model, ResizeAdapter

    model = (create_segmentation_model(name, teb_variant=teb_variant)
             if teb_variant != "B0" else create_segmentation_model(name))
    if internal_size is not None:
        if internal_size < 4 or not isinstance(model, ResizeAdapter):
            raise ValueError("internal-size requires a ResizeAdapter and size >= 4")
        model.input_size = (internal_size, internal_size)
    provenance = load_checkpoint(model, checkpoint, name) if checkpoint else {"weights": "random_initialization"}
    sources = [ROOT / "src/models/segmentation_factory.py"]
    for module in model.modules():
        try:
            source = inspect.getsourcefile(type(module))
        except (TypeError, OSError):
            continue
        if source:
            path = Path(source).resolve()
            if path.is_relative_to(ROOT) and not path.is_relative_to(ROOT / ".venv") and path.is_file():
                sources.append(path)
    if name.startswith("teb_net"):
        sources += [TEB_SOURCE, SS2D_SOURCE]
    provenance.update({"model_name": name, "internal_size": getattr(model, "input_size", None),
                       "source_sha256": {str(p.relative_to(ROOT)): file_sha256(p) for p in sorted(set(sources))},
                       "software": software_info()})
    core = getattr(model, "model", model)
    if hasattr(core, "reconstruction_id"):
        provenance["reconstruction_id"] = core.reconstruction_id
    if hasattr(core, "ablation_variant"):
        provenance["ablation_variant"] = core.ablation_variant
    provenance["parameters"] = sum(p.numel() for p in model.parameters())
    return model, provenance


def benchmark_forward(model: nn.Module, *, device: str, size: int, batch_size: int = 1,
                      warmup: int = 30, iterations: int = 200, precision: str = "fp32",
                      flops: bool = False) -> dict:
    if min(size, batch_size, iterations) <= 0 or warmup < 0:
        raise ValueError("Positive size/batch/iterations and nonnegative warmup required")
    target = checked_device(device)
    if precision not in ("fp32", "fp16") or (precision == "fp16" and target.type != "cuda"):
        raise ValueError("fp16 requires CUDA")
    model = model.to(target).eval()
    dtype = torch.float16 if precision == "fp16" else torch.float32
    inputs = torch.zeros(batch_size, 1, size, size, device=target)

    def sync():
        if target.type == "cuda":
            torch.cuda.synchronize(target)

    def forward():
        with torch.autocast(device_type=target.type, dtype=dtype, enabled=precision == "fp16"):
            return model(inputs)

    latencies = []
    with torch.inference_mode():
        for _ in range(warmup):
            forward()
        sync()
        if target.type == "cuda":
            torch.cuda.reset_peak_memory_stats(target)
        for _ in range(iterations):
            sync()
            start = time.perf_counter()
            forward()
            sync()
            latencies.append((time.perf_counter() - start) * 1000)
    result = {
        "device": str(target), "device_name": torch.cuda.get_device_name(target) if target.type == "cuda" else platform.processor(),
        "precision": precision, "batch_size": batch_size, "input_shape": list(inputs.shape),
        "internal_size": getattr(model, "input_size", None), "warmup": warmup, "iterations": iterations,
        "parameters": sum(p.numel() for p in model.parameters()),
        "latency_ms_mean": float(np.mean(latencies)),
        "latency_ms_median": float(np.median(latencies)), "latency_ms_p05": float(np.percentile(latencies, 5)),
        "latency_ms_p95": float(np.percentile(latencies, 95)),
        "fps": batch_size * 1000 / float(np.mean(latencies)),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(target) if target.type == "cuda" else None,
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(target) if target.type == "cuda" else None,
        "timing_scope": "tensor forward including adapter; excludes I/O, preprocessing, H2D and postprocessing",
        "software": software_info(), "cpu_threads": torch.get_num_threads(),
        "flops": {"status": "not_requested", "total": None},
    }
    if flops:
        try:
            from fvcore.nn import FlopCountAnalysis
            with torch.inference_mode():
                analysis = FlopCountAnalysis(model, inputs)
                partial = analysis.total()
                unsupported = dict(analysis.unsupported_ops())
            result["flops"] = {
                "status": "incomplete" if unsupported else "fvcore_supported_ops",
                "total": None if unsupported else int(partial),
                "supported_ops_only": int(partial), "unsupported_ops": unsupported,
                "convention": "fvcore: fused multiply-add counted as one; trace at fp32",
            }
        except Exception as exc:
            result["flops"] = {"status": "unavailable", "total": None, "reason": str(exc)}
    return result


def static_teb_model(model_name: str = "teb_net") -> nn.Module:
    from src.models.segmentation_factory import create_segmentation_model

    with torch.random.fork_rng():
        torch.manual_seed(0)
        return create_segmentation_model(model_name).model


def architecture_report(size: int | None = None, model_name: str = "teb_net") -> dict:
    size = size if size is not None else (224 if model_name == 'teb_net_legacy' else 512)
    if size < 4:
        raise ValueError("Internal size must be >= 4")
    model = static_teb_model(model_name)
    reconstructed = model_name != "teb_net_legacy"
    spatial = size // model.patch_embed.proj.stride[0]
    stages = []
    for i, blocks in enumerate(model.stages):
        block = blocks[0]
        stages.append({"stage": i + 1, "shape_bhwc": ["B", spatial, spatial, block.ss2d.d_model],
                       "depth": len(blocks), "heads": block.win_attn.attn.num_heads,
                       "window": block.win_attn.window_size, "state": block.ss2d.d_state,
                       "ss2d_inner": block.ss2d.d_inner, "dt_rank": block.ss2d.dt_rank,
                       "mssa_heads": getattr(model.mssa_modules[i], "num_heads", None) if not reconstructed else None,
                       "skip_refinement": 'URM' if reconstructed and i < 3 else None})
        if type(model.downsamples[i]).__name__ == "PatchMerging2D":
            spatial = (spatial + 1) // 2
    return {
        "mode": "static_no_forward", "model_name": model_name,
        "implementation": "manuscript_pcf_urm_v2" if reconstructed else "legacy_two_branch_internal_only",
        "reconstruction_id": getattr(model, "reconstruction_id", None),
        "internal_size": size, "factory_internal_size": 512 if reconstructed else 224,
        "parameters": sum(p.numel() for p in model.parameters()),
        "parameters_by_module": {name: sum(p.numel() for p in module.parameters()) for name, module in model.named_children()},
        "unused_mssa4_parameters": 0 if reconstructed else sum(p.numel() for p in model.mssa_modules[3].parameters()),
        "urm_dilations": list(model.urm_modules[0].dilation_rates) if reconstructed else None,
        "stages": stages, "decoder_shapes_bchw": [["B", s["shape_bhwc"][3], *s["shape_bhwc"][1:3]] for s in stages[2::-1]],
        "source_sha256": {str(p.relative_to(ROOT)): file_sha256(p) for p in
                          (TEB_SOURCE, SS2D_SOURCE, ROOT / "src/models/TEB_Net/teb_net_reconstructed.py")},
        "method": "Instantiate release SS2D and TEBNet; no CUDA import or forward; static module-derived shapes",
        "limitations": ["The report describes the published reconstruction" if reconstructed else "No TBM in current block",
                        "No measured FLOPs or latency in static inspection",
                        "URM response slots are not calibrated or identified uncertainty estimates" if reconstructed else "Fourth MSSA output is computed but not connected to segmentation output"],
    }


def architecture_markdown(report: dict) -> str:
    if report["implementation"] == "manuscript_pcf_urm_v2":
        return reconstructed_architecture_markdown(report)
    rows = ["# 当前 TEB-Net 实现结构（静态核查）", "",
            "本表列出两分支网络的结构和参数量。",
            "", f"方法：{report['method']}。总参数：**{report['parameters']:,}**。", "",
            "| Stage | 输出 BHWC | 深度 | 窗口注意力头 | 窗口 | d_state | SS2D inner | dt_rank |",
            "|---|---|---|---|---|---|---|---|"]
    for s in report["stages"]:
        rows.append(f"| {s['stage']} | {' × '.join(map(str, s['shape_bhwc']))} | {s['depth']} | {s['heads']} | {s['window']} | {s['state']} | {s['ss2d_inner']} | {s['dt_rank']} |")
    rows += ["", "工厂将单通道复制为三通道，双线性缩放至 224×224；PatchEmbed 的 4×4/stride4 卷积产生 56×56×96。",
             "前两次 PatchMerging 将空间尺寸向上取半、通道加倍；Stage3→4 使用 Linear+LayerNorm，空间尺寸维持 14×14。",
             "", "当前块的实际公式（最后一维拼接）：", "",
             "```text", "M = SS2D(LN_M(X)); A = WindowAttention(LN_A(X))",
             "G = sigmoid(Linear_2C_to_C(concat(M,A)))",
             "Z = X + DropPath(G*M + (1-G)*A)",
             "Y = Z + DropPath(FFN(LN(Z)))", "```", "",
             "G 的形状为 B×H×W×C，每个位置、通道各一个权重。SS2D 的四向扫描是空间扫描，不能据此称为时间建模。",
             "MSSA 跳连模块结合全局注意力、1×1/DW3×3/1×1 局部分支、线性融合、残差与 SE。",
             "解码器在对应跳连尺寸上双线性插值、拼接、双卷积及 SE；三个输出依次为 14²×384、28²×192、56²×96（默认224输入）。",
             "最后插值到内部输入大小、1×1卷积，再由适配器恢复外部输入大小。", "",
             f"注意：第4个 MSSA 的输出未被解码器使用，其 {report['unused_mssa4_parameters']:,} 个参数计入总数，但不影响最终输出。",
             "512×512 外部输入经默认适配器仍在224×224运行；分辨率实验必须记录并显式改变内部尺寸。",
             "", "机器可读阶段尺寸、分模块参数与源码哈希见同次生成的 JSON。",
             ""]
    return "\n".join(rows)


def reconstructed_architecture_markdown(report: dict) -> str:
    rows = ["# 文章 TEB-Net（三分支，静态结构）", "",
            "规范模型名：`teb_net`；配置：`configs/base_config.yaml`。", "",
            "本实现按论文中的结构图和公式重建。", "",
            f"版本：`{report['reconstruction_id']}`。总参数：**{report['parameters']:,}**。",
            "使用实际SS2D初始化定义静态计数，未执行CUDA扫描或速度/FLOPs测量。", "",
            "| Stage | 输出 BHWC | 深度 | 注意力头 | 窗口 | d_state | dt_rank |",
            "|---|---|---|---|---|---|---|"]
    for s in report["stages"]:
        rows.append(f"| {s['stage']} | {' × '.join(map(str, s['shape_bhwc']))} | {s['depth']} | {s['heads']} | {s['window']} | {s['state']} | {s['dt_rank']} |")
    rows += ["", "```text", "M = SS2D(LN_M(X)); A = WindowAttention(LN_A(X))",
             "Z = LN_T(X); T = Z + CentralDifference(Z) * RadialDifference(Z)",
             "U = concat(M,A,T)                        # B,H,W,3C",
             "g = softmax(Linear_C_to_3(GELU(Linear_3C_to_C(U))), dim=-1)",
             "F = g_M*M + g_A*A + g_T*T                # B,H,W,C",
             "Y = X + DropPath(F)                     # manuscript Eq. (6)", "```", "",
             "门控权重B×H×W×3，沿通道广播；三个分支分别进行LayerNorm。没有额外块后FFN。",
             "图2四阶段通道96/192/384/768、三级PatchMerging；前三路跳连使用URM，未使用MSSA。",
             "默认推理配置将单通道图像复制为三通道，内部尺寸为 512×512。",
             "URM采用式(7)–(12)，空洞率1/3/5/7；其三个响应槽不等于已校准的不确定性或经监督确认的前景/背景概率。", "",
             "| 模块 | 参数 |", "|---|---:|"]
    rows += [f"| {name} | {count:,} |" for name, count in report["parameters_by_module"].items()]
    rows += ["", "配套 JSON 记录各阶段尺寸、参数量和源码哈希。", ""]
    return "\n".join(rows)
