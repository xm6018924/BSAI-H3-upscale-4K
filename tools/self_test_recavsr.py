r"""Self-test for the ReCaVSR engine inside the BSAI-H3-upscale-4K node (no ComfyUI server needed).

Run from the plugin folder with the ComfyUI runtime:

    G:\BSAI-ComfyUI-intel-XPU-GPU-NPU-aki\python_embeded_cuda\python.exe -s tools\self_test_recavsr.py

It builds a small synthetic clip (default 8 frames 256x144), runs the engine the node uses
(recavsr_vendor/engine.py, int8 ConvRot transformer, fast kernels) and writes one preview PNG
per frame into ComfyUI/output/recavsr_selftest/. Nothing else is touched; the weights in
ComfyUI/models/recavsr/ are only read.

Exit codes: 0 pass, 2 not enough free VRAM, 1 any failure.
"""
import argparse
import importlib.util
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PLUGIN = os.path.dirname(HERE)
COMFY = os.path.dirname(os.path.dirname(PLUGIN))  # custom_nodes/<plugin> -> ComfyUI root


def load_engine():
    sys.path.insert(0, COMFY)
    os.chdir(COMFY)
    spec = importlib.util.spec_from_file_location(
        "bsai_upscale_selftest", os.path.join(PLUGIN, "__init__.py"), submodule_search_locations=[PLUGIN])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["bsai_upscale_selftest"] = pkg
    spec.loader.exec_module(pkg)
    mod = sys.modules["bsai_upscale_selftest.bsai_h3_upscale_4k"]
    return mod._recavsr_engine()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=8, help="frames in the synthetic clip (8 = one block)")
    ap.add_argument("--height", type=int, default=144)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--scale", type=float, default=4.0)
    ap.add_argument("--model", default="", help="file name in models/recavsr; empty = int8 ConvRot")
    ap.add_argument("--kernels", default="fast", choices=["fast", "exact"])
    ap.add_argument("--color-fix", default="none", choices=["none", "adain", "wavelet"])
    ap.add_argument("--save", action="store_true", help="write preview PNGs into ComfyUI/output/recavsr_selftest/")
    args = ap.parse_args()

    import torch
    eng = load_engine()
    print(f"[selftest] models/recavsr -> {eng.model_files()} (default {eng.default_model()})")

    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(f"[selftest] VRAM free {free / 2**30:.1f} / {total / 2**30:.1f} GiB")
        if free < 9 * 2**30:
            print("[selftest] not enough free VRAM for the int8 transformer + activations: close ComfyUI "
                  "(or any process holding the GPU) and run again", file=sys.stderr)
            return 2

    t, h, w = args.frames, args.height, args.width
    ramp = torch.linspace(0, 1, w).view(1, 1, w, 1)
    rows = torch.linspace(0, 1, h).view(1, h, 1, 1)
    frames = (0.5 + 0.5 * torch.sin(6.0 * (ramp * 2 + rows * 3 - torch.arange(t).view(t, 1, 1, 1) / max(t, 1))
                                   )).repeat(1, 1, 1, 3).float().clamp(0, 1)
    print(f"[selftest] input IMAGE {tuple(frames.shape)}")

    t0 = time.time()
    out = eng.upscale_images(frames, scale=args.scale, model_file=args.model,
                             color_fix=args.color_fix, seed=42, kernels=args.kernels, kv_offload=False)
    elapsed = time.time() - t0
    print(f"[selftest] output IMAGE {tuple(out.shape)} dtype {out.dtype} "
          f"range {float(out.min()):.3f}..{float(out.max()):.3f} in {elapsed:.1f}s "
          f"({out.shape[0] / elapsed:.2f} fps)")

    expect = (t, int(h * args.scale + 0.5), int(w * args.scale + 0.5), 3)
    problems = []
    if tuple(out.shape) != expect:
        problems.append(f"shape {tuple(out.shape)} != expected {expect}")
    if not torch.isfinite(out).all():
        problems.append("non-finite values")
    if float(out.std()) < 1e-4:
        problems.append("flat output (all frames identical)")
    frame_delta = float((out[0] - out[min(1, out.shape[0] - 1)].to(out.dtype)).abs().mean()) if out.shape[0] > 1 else 0.0
    print(f"[selftest] frame-0 vs frame-1 mean abs diff {frame_delta:.4f} (temporal content is preserved if > 0)")

    if args.save:
        from PIL import Image
        folder = os.path.join(COMFY, "output", "recavsr_selftest")
        os.makedirs(folder, exist_ok=True)
        for i in range(out.shape[0]):
            Image.fromarray((out[i].clamp(0, 1) * 255).byte().numpy()).save(os.path.join(folder, f"frame_{i:03d}.png"))
        print(f"[selftest] previews -> {folder}")

    if problems:
        print("[selftest] FAIL: " + "; ".join(problems), file=sys.stderr)
        return 1
    print("[selftest] PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
