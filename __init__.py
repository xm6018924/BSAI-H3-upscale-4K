# -*- coding: utf-8 -*-
"""
BSAI H3 UPSCAL 4K — ComfyUI custom node package entry.
视频超分放大插件入口（MiniMax H3 专属）。
"""
import os

import folder_paths

from .bsai_h3_upscale_4k import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from .relayvsr_batch_node import (
    NODE_CLASS_MAPPINGS as _BATCH_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS as _BATCH_DISPLAY_MAPPINGS,
)

NODE_CLASS_MAPPINGS.update(_BATCH_CLASS_MAPPINGS)
NODE_DISPLAY_NAME_MAPPINGS.update(_BATCH_DISPLAY_MAPPINGS)

# Steppe 生成式潜空间超分/补帧（内置：上游 ComfyUI-Steppe，MIT，见 steppe/LICENSE-upstream）。
# 作为本插件的一部分注册，不再需要独立的 custom_nodes 包；失败时只丢 Steppe 节点，不影响主节点。
try:
    from .steppe_nodes import (
        NODE_CLASS_MAPPINGS as _STEPPE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS as _STEPPE_DISPLAY_MAPPINGS,
    )
    NODE_CLASS_MAPPINGS.update(_STEPPE_CLASS_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(_STEPPE_DISPLAY_MAPPINGS)
except Exception as _steppe_error:  # pragma: no cover - 显卡/依赖异常时不拖垮整包
    print(f"[BSAI-H3-upscale-4K] Steppe nodes unavailable: {_steppe_error}")

# 前端扩展: web/bsai_upscale_legacy_migrate.js (旧工作流 widget 顺序迁移)
#           web/bsai_engine_panel.js (按引擎显隐参数)
#           web/bsai_folder_picker.js (input_folder / output_folder 目录选择按钮)
WEB_DIRECTORY = "./web"

# 目录选择按钮的后端路由: POST /bsai/folder-picker -> 本机资源管理器文件夹对话框
# 说明: 路由既支持「插件在 PromptServer 构造之后加载」的常规时序, 也能在实例尚未
# 创建时登记延迟回调, 由包裹后的 PromptServer.__init__ 回补挂载(见 folder_picker_api)。
try:
    from .folder_picker_api import (
        register_routes as _register_folder_picker_routes,
        ensure_late_routes as _ensure_late_routes,
    )

    _FOLDER_PICKER_ROUTES = _register_folder_picker_routes()
    # 兜底: 若宿主在插件导入之后才构造 PromptServer, 这里把延迟路由一并回补。
    try:
        _ensure_late_routes()
    except Exception:
        pass
except Exception as _picker_error:  # pragma: no cover - 路由挂载失败不影响出图
    _FOLDER_PICKER_ROUTES = False
    print(f"[BSAI-H3-upscale-4K] folder picker API unavailable: {_picker_error}")

# Register bundled example workflows into ComfyUI's Workflow menu.
_WORKFLOWS_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "workflows")
try:
    if os.path.isdir(_WORKFLOWS_DIR):
        folder_paths.add_model_folder_path("workflows", _WORKFLOWS_DIR)
except Exception:
    pass

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]


