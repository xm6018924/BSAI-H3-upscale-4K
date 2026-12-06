# -*- coding: utf-8 -*-
"""RelayVSR 分段解码 —— 真实权重小尺寸对照（GPU）。

用真实的 relayvsr_flash_vae_x2_fp32.safetensors，在 192x320 / 46 帧的小尺寸上跑两遍：
  A) 原来的整段 vae.decode
  B) 新的 _relayvsr_decode_flash（seg_windows=1，即每个窗口一段）
要求逐元素完全相等（分段应该和整段一模一样，接缝帧不许有差异）。

只占几百 MB 显存，可以和别的任务共存。
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PLUGIN = os.path.dirname(HERE)
COMFY = os.path.abspath(os.path.join(PLUGIN, "..", ".."))
if COMFY not in sys.path:
    sys.path.insert(0, COMFY)

import torch  # noqa: E402
import folder_paths  # noqa: E402
import comfy.sd  # noqa: E402
import comfy.model_management as model_management  # noqa: E402
import comfy.utils  # noqa: E402
from comfy.ldm.wan.model_vsr import relay_keyframes, relay_latent_size  # noqa: E402


def load_plugin():
    path = os.path.join(PLUGIN, "bsai_h3_upscale_4k.py")
    spec = importlib.util.spec_from_file_location("bsai_h3_upscale_4k_real", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def find_flash():
    rel = os.path.join("relayvsr VAE", "relayvsr_flash_vae_x2_fp32.safetensors")
    p = folder_paths.get_full_path("vae", rel)
    if p and os.path.isfile(p):
        return p
    for root in (r"G:\BSAI-ComfyUI-intel-XPU-GPU-NPU-aki\ComfyUI\models\vae",
                 r"G:\BSAI-Workspace\Comfyui_BSAI\ComfyUI\models\vae"):
        cand = os.path.join(root, rel)
        if os.path.isfile(cand):
            return cand
    return None


def main():
    print(f"device = {model_management.get_torch_device()} | free = "
          f"{model_management.get_free_memory() / 1024 ** 3:.1f} GB")

    path = find_flash()
    if not path:
        print("FAIL: 找不到 relayvsr_flash_vae_x2_fp32.safetensors")
        return 1
    print(f"flash vae: {path}")

    sd, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
    vae = comfy.sd.VAE(sd=sd, metadata=metadata)
    vae.throw_exception_if_invalid()
    fsm = vae.first_stage_model
    print(f"vae: latent_channels={vae.latent_channels} upscale={getattr(fsm, 'upscale_factor', '?')} "
          f"stride={getattr(fsm, 'latent_stride', '?')} out_dtype={vae.vae_output_dtype()}")

    frames_n, h, w = 46, 192, 320
    kf = relay_keyframes(frames_n)
    lh, lw = relay_latent_size(h, w, fsm.latent_stride)
    print(f"case: {frames_n}f {w}x{h} | 关键帧 {len(kf)} 个 @ {kf} | latent {lh}x{lw}")

    torch.manual_seed(0)
    latent = torch.randn(1, vae.latent_channels, len(kf), lh, lw, dtype=torch.float32,
                         device=model_management.get_torch_device())
    lq = torch.rand(frames_n, h, w, 3, dtype=torch.float32)

    model_management.load_models_gpu([vae.patcher])

    # A) 原路径：整段解码
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        full = vae.decode(latent, vae_options={"lq_images": lq, "detail": 1.0})
        full = full.reshape(-1, *full.shape[-3:])
    peak_full = torch.cuda.max_memory_allocated() / 1024 ** 2
    print(f"A 整段: shape={tuple(full.shape)} 峰值显存 {peak_full:.0f} MB")

    # B) 新路径：每个窗口一段
    plugin = load_plugin()
    torch.cuda.reset_peak_memory_stats()
    seg = plugin._relayvsr_decode_flash(vae, latent, lq, 1.0, seg_windows=1)
    peak_seg = torch.cuda.max_memory_allocated() / 1024 ** 2
    print(f"B 分段: shape={tuple(seg.shape)} 峰值显存 {peak_seg:.0f} MB")

    ok = tuple(full.shape) == tuple(seg.shape)
    if ok:
        diff = (full - seg).abs()
        maxdiff = float(diff.max())
        nonzero = int((diff > 0).sum())
        per_frame = diff.reshape(diff.shape[0], -1).max(dim=1).values
        bad_frames = [i for i, v in enumerate(per_frame.tolist()) if v > 0]
        print(f"对比: max|Δ|={maxdiff:.3e} 不同元素={nonzero} 不同帧={bad_frames[:12]}"
              f"{' ...' if len(bad_frames) > 12 else ''}")
        ok = torch.equal(full, seg) or maxdiff == 0.0
    else:
        print(f"对比: 形状不一致 {tuple(full.shape)} vs {tuple(seg.shape)}")

    # 顺带确认接缝帧单独对齐（第 15/30/45 帧 = 各段首关键帧）
    if ok:
        print("接缝帧: " + " ".join(
            f"#{i}={'同' if torch.equal(full[i], seg[i]) else '异'}" for i in (0, 15, 30, 45)))

    del full, seg, latent, lq
    model_management.soft_empty_cache()
    print("\n结果:", "PASS 分段与整段逐元素一致" if ok else "FAIL 分段结果与整段不同")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())