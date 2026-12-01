"""Steppe 内置集成自检：导入插件、检查节点注册与权重可见性（不跑 GPU 推理）。

用法（插件自带 python）：
  python tools/self_test_steppe.py
需要 ComfyUI 根目录可 import（脚本会按本文件位置推断）。
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
PLUGIN_DIR = os.path.dirname(HERE)                       # .../custom_nodes/BSAI-H3-upscale-4K
COMFY_ROOT = os.path.abspath(os.path.join(PLUGIN_DIR, "..", ".."))  # .../ComfyUI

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


def main() -> int:
    import folder_paths
    print("ComfyUI root :", COMFY_ROOT)
    print("models dir   :", folder_paths.models_dir)

    plugin = load_plugin()
    classes = plugin.NODE_CLASS_MAPPINGS
    steppe_keys = [k for k in classes if k.startswith("Steppe")]
    print("nodes total  :", len(classes))
    print("steppe nodes :", steppe_keys)
    assert "BSAI_H3_Upscale4K" in classes, "main node missing"
    assert "SteppeLoadUpscaler" in classes and "SteppeUpscaleLatent" in classes, "steppe nodes missing"

    nodes = sys.modules[PACKAGE + ".steppe_nodes"]
    models = nodes.list_models()
    print("steppe models:", models)
    assert any(m == "steppe_wan_2_1_200M_1step.safetensors" for m in models), "weight not listed"
    path = nodes.resolve_model_path("steppe_wan_2_1_200M_1step.safetensors")
    print("resolved     :", path, os.path.getsize(path), "bytes")
    assert os.path.isfile(path)
    assert "G:\\Steppe" not in path, "still resolving to the removed package"

    main_node = classes["BSAI_H3_Upscale4K"]
    required = main_node.INPUT_TYPES()["required"]
    assert "steppe_model" in required, "steppe inputs missing on main node"
    assert "Steppe 2x (Wan2.1 latent generative SR)" in main_node.ENGINE_OPTIONS
    print("steppe inputs:", [k for k in required if k.startswith("steppe")])
    print("engine option:", [k for k, v in main_node.ENGINE_OPTIONS.items() if v == "steppe"])

    print("OK: steppe integration looks healthy")
    return 0


if __name__ == "__main__":
    sys.exit(main())
