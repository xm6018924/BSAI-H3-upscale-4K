"""Steppe 内置引擎 GPU 冒烟测试：真实跑一遍 VAE 编码 -> Steppe 放大 -> 解码。

用法：
  python tools/self_test_steppe_gpu.py
输出：单图 2x、视频片段 2x、视频片段 2x+补帧 的形状/耗时/数值健康度。
"""
import importlib.util
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.realpath(__file__))
PLUGIN_DIR = os.path.dirname(HERE)
COMFY_ROOT = os.path.abspath(os.path.join(PLUGIN_DIR, "..", ".."))
if COMFY_ROOT not in sys.path:
    sys.path.insert(0, COMFY_ROOT)

PACKAGE = "bsai_h3_upscale_4k_pkg"


def load_plugin():
    spec = importlib.util.spec_from_file_location(
        PACKAGE, os.path.join(PLUGIN_DIR, "__init__.py"),
        submodule_search_locations=[PLUGIN_DIR])
    module = importlib.util.module_from_spec(spec)
    sys.modules[PACKAGE] = module
    spec.loader.exec_module(module)
    return module


def make_frames(count, height, width):
    y = torch.linspace(0, 1, height).view(1, height, 1, 1)
    x = torch.linspace(0, 1, width).view(1, 1, width, 1)
    base = (0.25 + 0.5 * x) * (0.3 + 0.6 * y)
    frames = []
    for i in range(count):
        phase = 0.15 * i
        rgb = torch.cat([
            (base + 0.10 * torch.sin(6.0 * x + phase)).clamp(0, 1),
            (base + 0.10 * torch.sin(6.0 * y + phase)).clamp(0, 1),
            (base + 0.10 * torch.cos(6.0 * (x + y) + phase)).clamp(0, 1),
        ], dim=-1)
        frames.append(rgb)
    return torch.cat(frames, dim=0).float()


def check(name, out, expect_frames, expect_scale, in_shape):
    assert out.dim() == 4 and out.shape[-1] == 3, f"{name}: bad shape {tuple(out.shape)}"
    assert out.shape[0] == expect_frames, f"{name}: frames {out.shape[0]} != {expect_frames}"
    assert abs(out.shape[1] - in_shape[1] * expect_scale) <= 2, f"{name}: height {out.shape[1]}"
    assert abs(out.shape[2] - in_shape[2] * expect_scale) <= 2, f"{name}: width {out.shape[2]}"
    assert torch.isfinite(out).all(), f"{name}: non-finite values"
    print(f"  {name}: {tuple(in_shape)} -> {tuple(out.shape)} "
          f"min={out.min():.3f} max={out.max():.3f} mean={out.mean():.3f}")


def main() -> int:
    print("cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(f"vram free {free / 2**30:.1f} / {total / 2**30:.1f} GB")

    load_plugin()
    up = sys.modules[PACKAGE + ".bsai_h3_upscale_4k"]
    nodes = sys.modules[PACKAGE + ".steppe_nodes"]

    image = make_frames(1, 256, 256)
    t0 = time.time()
    out = up._steppe_upscale(image, 2.0)
    print(f"image 2x done in {time.time() - t0:.1f}s")
    check("image 2x", out, 1, 2, image.shape)

    clip = make_frames(5, 192, 256)
    t0 = time.time()
    out = up._steppe_upscale(clip, 2.0)
    print(f"clip 2x done in {time.time() - t0:.1f}s")
    check("clip 2x", out, 5, 2, clip.shape)

    t0 = time.time()
    out = up._steppe_upscale(clip, 2.0, temporal=True)
    print(f"clip 2x + 2x 补帧 done in {time.time() - t0:.1f}s")
    check("clip 2x + temporal", out, 9, 2, clip.shape)

    t0 = time.time()
    out = up._steppe_upscale(image, 4.0)
    print(f"image 4x (two passes) done in {time.time() - t0:.1f}s")
    check("image 4x", out, 1, 4, image.shape)

    # 长片段：121 帧要跨 81 帧编码分段 + 21 潜帧解码分段（验证接缝拼法）
    long_clip = make_frames(121, 96, 96)
    t0 = time.time()
    out = up._steppe_upscale(long_clip, 2.0)
    print(f"long clip 121f 2x (chunked) done in {time.time() - t0:.1f}s")
    check("long clip chunked", out, 121, 2, long_clip.shape)

    print("OK: steppe engine runs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
