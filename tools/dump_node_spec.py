"""导出主节点 INPUT_TYPES 的完整规格（类型 / 默认值 / 可选项），供生成示例工作流。

用法：python tools/dump_node_spec.py
输出：tools/_node_spec.json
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

PACKAGE = "bsai_h3_upscale_4k_spec"


def main() -> int:
    spec = importlib.util.spec_from_file_location(
        PACKAGE, os.path.join(PLUGIN_DIR, "__init__.py"),
        submodule_search_locations=[PLUGIN_DIR])
    module = importlib.util.module_from_spec(spec)
    sys.modules[PACKAGE] = module
    spec.loader.exec_module(module)

    node = module.NODE_CLASS_MAPPINGS["BSAI_H3_Upscale4K"]
    required = node.INPUT_TYPES()["required"]

    order, fields = [], {}
    for name, entry in required.items():
        if not isinstance(entry, tuple) or entry[0] == "IMAGE":
            continue
        kind, opts = entry[0], (entry[1] if len(entry) > 1 else {})
        item = {"type": kind if isinstance(kind, str) else "COMBO"}
        if isinstance(kind, (list, tuple)):
            item["type"] = "COMBO"
            item["options"] = list(kind)
            item["default"] = kind[0]
        elif isinstance(kind, str) and kind in ("INT", "FLOAT", "STRING", "BOOLEAN"):
            item["default"] = opts.get("default")
            if isinstance(kind, str) and kind != "BOOLEAN":
                item["min"] = opts.get("min")
                item["max"] = opts.get("max")
        else:
            item["default"] = None
        order.append(name)
        fields[name] = item

    out = {"order": order, "fields": fields}
    path = os.path.join(HERE, "_node_spec.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(out, handle, ensure_ascii=False, indent=2)
    print(f"widgets: {len(order)} -> {path}")
    for name in order:
        f = fields[name]
        hint = f.get("default")
        if f["type"] == "COMBO":
            hint = f"{hint!r} ({len(f['options'])} options)"
        print(f"  {name:20s} {f['type']:8s} {hint}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
