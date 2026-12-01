// BSAI H3 upscale 4K — 引擎参数面板（按 model_name 显隐）
//
// 选哪个放大引擎，就只显示那个引擎真正读取的参数；其余引擎的专属参数自动
// 隐藏（一个引擎一个坑，互斥），节点高度同步收回。通用参数（scale / 细节 /
// 柔化 / 自适应 / 人脸修复）始终保留；face_restore != Off 时再展开人脸细节组，
// detail_amount > 0 时才出现 detail_radius。
//
// 实现方式：只改 widget.hidden + widget.options.hidden（前端 1.59 原生支持，
// 不删除 widget、不改 type），所以 widgets_values 的位置与数量不变，
// 旧工作流保存/读取都不受影响。加载老工作流后由 loadedGraphNode 再收敛一次。

import { app } from "../../../scripts/app.js";
import {
    NODE_CLASS,
    KNOWN_WIDGETS,
    engineOf,
    isFaceOn,
    visibleWidgets,
} from "./bsai_engine_panel_core.js";

// 这些 widget 变化会立刻触发重排（其余细节在 onDrawForeground 里兜底）
const TRIGGERS = ["model_name", "face_restore", "detail_amount"];

function classOf(node) {
    return node?.comfyClass ?? node?.constructor?.comfyClass ?? node?.type;
}

function widgetMap(node) {
    const map = new Map();
    for (const widget of node?.widgets ?? []) {
        if (widget?.name) map.set(widget.name, widget);
    }
    return map;
}

function setVisible(widget, visible) {
    if (!widget) return;
    widget.hidden = !visible;
    widget.options ??= {};
    widget.options.hidden = !visible;
    // 双保险：1.59 原生按 hidden 跳过绘制；computeSize 再兜一层，保证节点高度收回。
    // 不改 widget.type、不删 widget，widgets_values 的位置与数量保持不变。
    if (visible) {
        if (widget.__bsaiOrigComputeSize) {
            widget.computeSize = widget.__bsaiOrigComputeSize;
            delete widget.__bsaiOrigComputeSize;
        } else if (widget.__bsaiNoComputeSize) {
            delete widget.computeSize;
            delete widget.__bsaiNoComputeSize;
        }
    } else {
        if (!widget.__bsaiOrigComputeSize && !widget.__bsaiNoComputeSize) {
            if (typeof widget.computeSize === "function") {
                widget.__bsaiOrigComputeSize = widget.computeSize;
            } else {
                widget.__bsaiNoComputeSize = true;
            }
        }
        widget.computeSize = () => [0, -4];
    }
}

function relayout(node) {
    if (typeof node?.computeSize !== "function" || typeof node?.setSize !== "function") return;
    const size = node.computeSize();
    if (!size) return;
    const width = Math.max(node.size?.[0] ?? size[0], size[0]);
    const height = Math.max(size[1], 60);
    const current = node.size ?? [width, height];
    if (Math.abs(current[0] - width) > 0.5 || Math.abs(current[1] - height) > 0.5) {
        node.setSize([width, height]);
    }
    node.setDirtyCanvas?.(true, true);
}

/**
 * 把当前引擎对应的参数显示出来，其它引擎参数隐藏。
 * @returns {boolean} 是否有可见性变化
 */
function applyPanel(node, force = false) {
    const widgets = node?.widgets;
    if (!widgets?.length) return false;

    const map = widgetMap(node);
    const engine = engineOf(map.get("model_name")?.value);
    const face = isFaceOn(map.get("face_restore")?.value);
    const detail = Number(map.get("detail_amount")?.value ?? 0) > 0;
    const visible = visibleWidgets(engine, { face, detail });

    let changed = false;
    for (const widget of widgets) {
        if (!widget?.name || !KNOWN_WIDGETS.has(widget.name)) continue;
        const shouldShow = visible.has(widget.name);
        const isHidden = Boolean(widget.hidden) || Boolean(widget.options?.hidden);
        if (shouldShow === !isHidden) continue;
        setVisible(widget, shouldShow);
        changed = true;
    }

    if (node.__bsaiPanelEngine !== engine) {
        node.__bsaiPanelEngine = engine;
        changed = true;
    }
    if (changed || force) relayout(node);
    return changed;
}

function install(node) {
    if (!node?.widgets?.length) return;
    if (!node.__bsaiPanelInstalled) {
        node.__bsaiPanelInstalled = true;

        for (const name of TRIGGERS) {
            const widget = node.widgets.find((item) => item.name === name);
            if (!widget) continue;
            const previous = widget.callback;
            widget.callback = function (...args) {
                const result = previous?.apply(this, args);
                try {
                    applyPanel(node);
                } catch (error) {
                    console.warn("[BSAI-H3-upscale-4K] engine panel update failed", error);
                }
                return result;
            };
        }

        // 兜底：有些路径（预设、脚本改值、粘贴节点）不会触发 callback
        const previousDraw = node.onDrawForeground;
        node.onDrawForeground = function (ctx, ...rest) {
            try {
                applyPanel(this);
            } catch (error) {
                /* 绘制期不打断画布 */
            }
            return previousDraw?.apply(this, [ctx, ...rest]);
        };
    }
    applyPanel(node, true);
}

app.registerExtension({
    name: "BSAI.H3Upscale4K.EnginePanel",

    nodeCreated(node) {
        if (classOf(node) !== NODE_CLASS) return;
        install(node);
    },

    loadedGraphNode(node) {
        if (classOf(node) !== NODE_CLASS) return;
        // 旧工作流 widget 顺序迁移脚本也在 loadedGraphNode 里改值，
        // 下一拍再收敛，避免按迁移前的值排过一次。
        setTimeout(() => {
            try {
                install(node);
            } catch (error) {
                console.warn("[BSAI-H3-upscale-4K] engine panel install failed", error);
            }
        }, 0);
    },
});
