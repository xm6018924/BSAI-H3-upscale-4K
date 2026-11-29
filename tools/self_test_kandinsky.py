r"""Self-test for the KandinskySR 2.0 engine inside the BSAI-H3-upscale-4K node.

Run from the plugin folder with the ComfyUI runtime (no ComfyUI server needed):

    C:\BSAI\ComfyUI-BSAI_pro_v43\python\python.exe -s tools\self_test_kandinsky.py --frames 9 --scale 2 --save

It builds a small synthetic clip (default 9 frames 144x256), runs the engine the node
uses through the third-party ComfyUI-KandinskySR runtime:

    image route  : 1 frame  -> ImageSR 2.0 + FLUX VAE (models/vae/ae.safetensors)
    video route  : N frames -> VideoSR 2.0 (2-step distilled) + KVAE + x2/x4 latent upscaler

Weights (read-only) live under models/{diffusion_models,vae,latent_upscale_models}/kandinsky-sr/.
Preview PNGs go to ComfyUI/output/kandinsky_selftest/.

Exit codes: 0 pass, 2 missing weights / not enough free VRAM, 1 any failure.
"""
import argparse
import importlib.util
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PLUGIN = os.path.dirname(HERE)
COMFY = os.path.dirname(os.path.dirname(PLUGIN))  # custom_nodes/<plugin> -> ComfyUI root


def load_plugin():
    """The node only needs the ComfyUI runtime; ComfyUI-KandinskySR is imported lazily."""
    sys.path.insert(0, COMFY)
    os.chdir(COMFY)
    import folder_paths  # noqa: F401 - plugin requirement

    spec = importlib.util.spec_from_file_location(
        "bsai_upscale_selftest", os.path.join(PLUGIN, "__init__.py"), submodule_search_locations=[PLUGIN])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["bsai_upscale_selftest"] = pkg
    spec.loader.exec_module(pkg)
    return sys.modules["bsai_upscale_selftest.bsai_h3_upscale_4k"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=9, help="1 = image route, >1 = video route")
    ap.add_argument("--height", type=int, default=144)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--mode", default="Auto", choices=["Auto", "图像", "视频"])
    ap.add_argument("--native", default="Auto", choices=["Auto", "x2", "x2.25", "x4"])
    ap.add_argument("--creativity", type=int, default=4, help="image route detail strength 0-8")
    ap.add_argument("--kernels", default="fast", choices=["fast", "exact"])
    ap.add_argument("--stitch", default="pixels", choices=["pixels", "latent"])
    ap.add_argument("--window", type=int, default=361)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()

    import torch
    mod = load_plugin()

    pack_dir = os.path.join(COMFY, "custom_nodes", "ComfyUI-KandinskySR")
    if not os.path.isdir(pack_dir):
        print("[selftest] ComfyUI-KandinskySR is not installed:\n"
              "  git clone --depth 1 https://github.com/PedroMarinhoDev/ComfyUI-KandinskySR", file=sys.stderr)
        return 2

    missing = []
    for folder, name in (("diffusion_models", mod._KAND_IMAGE_FILE),
                         ("diffusion_models", mod._KAND_VIDEO_FILE),
                         ("vae", mod._KAND_KVAE_FILE),
                         ("latent_upscale_models", mod._KAND_LU2_FILE),
                         ("latent_upscale_models", mod._KAND_LU4_FILE),
                         ("vae", "ae.safetensors")):
        full = os.path.join(COMFY, "models", folder, name.replace("/", os.sep))
        if not os.path.isfile(full):
            missing.append(full)
    if missing:
        print("[selftest] missing weights (HF: PedroMarinhoDev/Kandinsky-SR-ComfyUI):\n  "
              + "\n  ".join(missing), file=sys.stderr)
        return 2

    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(f"[selftest] VRAM free {free / 2**30:.1f} / {total / 2**30:.1f} GiB")
        need = 12 if args.frames == 1 else 16
        if free < need * 2**30:
            print(f"[selftest] need >= {need} GiB free (image route ~9 GiB, video route ~13 GiB); "
                  "close the other ComfyUI instance and run again", file=sys.stderr)
            return 2

    t, h, w = args.frames, args.height, args.width
    ramp = torch.linspace(0, 1, w).view(1, 1, w, 1)
    rows = torch.linspace(0, 1, h).view(1, h, 1, 1)
    ts = torch.linspace(0, 1, t).view(t, 1, 1, 1)
    frames = (0.5 + 0.4 * torch.sin(6.0 * (ramp * 2 + rows * 3 + ts * 2))).repeat(1, 1, 1, 3).float().clamp(0, 1)
    route = "image" if (args.mode == "Auto" and t == 1) or args.mode == "图像" else "video"
    print(f"[selftest] input IMAGE {tuple(frames.shape)} -> {route} route")

    t0 = time.time()
    out = mod._kandinsky_upscale(
        frames, float(args.scale), native=args.native, mode=args.mode,
        creativity=int(args.creativity), kernels=args.kernels, stitch=args.stitch,
        window_frames=int(args.window), fps=24.0, seed=42,
    )
    elapsed = time.time() - t0
    print(f"[selftest] output IMAGE {tuple(out.shape)} dtype {out.dtype} "
          f"range {float(out.min()):.3f}..{float(out.max()):.3f} in {elapsed:.1f}s")

    expect = (t, int(round(h * args.scale / 2)) * 2, int(round(w * args.scale / 2)) * 2, 3)
    problems = []
    if tuple(out.shape) != expect:
        problems.append(f"shape {tuple(out.shape)} != expected {expect}")
    if not torch.isfinite(out).all():
        problems.append("non-finite values")
    if float(out.std()) < 1e-4:
        problems.append("flat output (all frames identical)")

    if args.save:
        from PIL import Image
        folder = os.path.join(COMFY, "output", "kandinsky_selftest")
        os.makedirs(folder, exist_ok=True)
        for i in range(out.shape[0]):
            Image.fromarray((out[i].clamp(0, 1) * 255).byte().numpy()).save(
                os.path.join(folder, f"frame_{i:03d}.png"))
        print(f"[selftest] previews -> {folder}")

    if problems:
        print("[selftest] FAIL: " + "; ".join(problems), file=sys.stderr)
        return 1
    print("[selftest] PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
