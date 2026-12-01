"""导出主节点 INPUT_TYPES 的 widget 名单，供前端面板规则做覆盖率自检。

用法：python tools/dump_panel_widgets.py
输出：tools/_panel_widgets.json（{"widgets": [...], "engines": {...}}）
"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
PLUGIN_DIR = os.path.dirname(HERE)
COMFY_ROOT = os.path.abspath(os.path.join(PLUGIN_DIR, "..", ".."))
if COMFY_ROOT not in sys.path:
    sys.path.insert(0, COMFY_ROOT)

PACKAGE = "bsai_h3_upscale_4k_pkg"


def main() -> int:
    spec = importlib.util.spec_from_file_location(
        PACKAGE, os.path.join(PLUGIN_DIR, "__init__.py"),
        submodule_search_locations=[PLUGIN_DIR])
    module = importlib.util.module_from_spec(spec)
    sys.modules[PACKAGE] = module
    spec.loader.exec_module(module)

    node = module.NODE_CLASS_MAPPINGS["BSAI_H3_Upscale4K"]
    required = node.INPUT_TYPES()["required"]
    widgets = [name for name, spec_ in required.items() if isinstance(spec_, tuple) and spec_[0] != "IMAGE"]
    payload = {
        "widgets": widgets,
        "engines": dict(node.ENGINE_OPTIONS),
        "topaz": dict(node.TOPAZ_OPTIONS),
        "steppe_models": list(required["steppe_model"][0]),
    }
    out = os.path.join(HERE, "_panel_widgets.json")
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    print(f"widgets: {len(widgets)} -> {out}")
    print(", ".join(widgets))
    return 0


if __name__ == "__main__":
    sys.exit(main())
