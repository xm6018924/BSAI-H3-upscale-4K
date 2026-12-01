"""走真实节点分发：BSAI_H3_Upscale4K 选 Steppe 引擎，IMAGES -> IMAGES。"""
import importlib.util
import os
import sys

import torch

HERE = os.path.dirname(os.path.realpath(__file__))
PLUGIN_DIR = os.path.dirname(HERE)
COMFY_ROOT = os.path.abspath(os.path.join(PLUGIN_DIR, "..", ".."))
if COMFY_ROOT not in sys.path:
    sys.path.insert(0, COMFY_ROOT)

PACKAGE = "bsai_h3_upscale_4k_pkg"
spec = importlib.util.spec_from_file_location(
    PACKAGE, os.path.join(PLUGIN_DIR, "__init__.py"),
    submodule_search_locations=[PLUGIN_DIR])
plugin = importlib.util.module_from_spec(spec)
sys.modules[PACKAGE] = plugin
spec.loader.exec_module(plugin)

up = sys.modules[PACKAGE + ".bsai_h3_upscale_4k"]
node = up.BSAI_H3_Upscale4K()

h, w = 192, 256
y = torch.linspace(0, 1, h).view(1, h, 1, 1)
x = torch.linspace(0, 1, w).view(1, 1, w, 1)
img = ((0.25 + 0.6 * x) * (0.3 + 0.6 * y)).expand(1, h, w, 1).repeat(1, 1, 1, 3).float()

out, ow, oh, used, info = node.upscale(
    images=img,
    model_name="Steppe 2x (Wan2.1 latent generative SR)",
    scale=4.0,
    detail_amount=0.0,
    softness=0.0,
    face_restore="Off",
)
print("out:", tuple(out.shape), "size:", ow, oh, "scale:", used)
print("info:", info)
assert tuple(out.shape) == (1, h * 4, w * 4, 3), tuple(out.shape)
assert torch.isfinite(out).all()

scan = up._scan_latent_models()
print("latent node models:", scan)
assert not any(n.lower().startswith("steppe") for n in scan), "steppe weights leaked into latent node list"
print("OK: node dispatch works")
