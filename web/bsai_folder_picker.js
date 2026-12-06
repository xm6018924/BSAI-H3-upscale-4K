// BSAI H3 upscale 4K — 目录选择按钮（input_folder / output_folder）
//
// 给批量超分类节点的「导入目录 / 输出目录」各加一个按钮, 点一下由后端调起
// Windows 资源管理器原生文件夹对话框, 选完把绝对路径回填到原来的字符串
// widget 里, 不用再手敲/粘贴路径。
//
// 实现要点:
//  - 按钮是 node.addWidget("button", ...) 生成的 widget, 但立刻标记
//    serialize = false —— 前端序列化与反序列化都会跳过它（serialiseWidgetValues
//    与 configure 里都有 serialize !== false 判断），所以 widgets_values 的
//    数量与顺序完全不变, 老工作流读进来不会错位。
//  - 按钮用 splice 插到对应路径 widget 的下一行, 位置跟着它走。
//  - 后端接口 POST /bsai/folder-picker（见 folder_picker_api.py）。
//  - 只在 ComfyUI 跑在本机时可用: 后端对非 127.0.0.1 的请求直接 403。

import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const API_ROOT = "/bsai/folder-picker";

// 需要加目录按钮的节点: 节点类型 -> 每个路径 widget 的按钮配置
const PICKER_TARGETS = {
    BSAI_RelayVSR_BatchUpscale: [
        {
            widget: "input_folder",
            label: "📁 选择导入目录",
            kind: "input",
            title: "选择要批量超分的视频文件夹",
        },
        {
            widget: "output_folder",
            label: "📁 选择输出目录",
            kind: "output",
            title: "选择成品输出文件夹",
        },
    ],
};

function classOf(node) {
    return node?.comfyClass ?? node?.constructor?.comfyClass ?? node?.type;
}

function findWidget(node, name) {
    return (node?.widgets ?? []).find((w) => w?.name === name) ?? null;
}

function notify(detail, severity = "info") {
    console[severity === "error" ? "error" : "log"]("[BSAI folder picker]", detail);
    try {
        const toast = app?.extensionManager?.toast;
        if (!toast?.add) return;
        const life = severity === "error" ? 8000 : 3000;
        toast.add({ severity, summary: "BSAI 目录选择", detail: String(detail), life });
    } catch {
        /* toast 接口换了也不影响主流程 */
    }
}

function relayout(node) {
    try {
        const size = node.computeSize();
        const cur = node.size ?? [size[0], size[1]];
        node.setSize?.([Math.max(cur[0] ?? 0, size[0]), Math.max(cur[1] ?? 0, size[1])]);
    } catch {
        /* 尺寸算不出来就算了, 不影响功能 */
    }
    node.setDirtyCanvas?.(true, true);
    app.graph?.setDirtyCanvas?.(true, true);
}

function applyPath(node, widget, path) {
    if (!widget) return;
    widget.value = path;
    try {
        widget.callback?.(path, app.canvas, node, app.canvas?.graph_mouse, null);
    } catch {
        /* 字符串 widget 不一定有回调 */
    }
    node.setDirtyCanvas?.(true, true);
    app.graph?.setDirtyCanvas?.(true, true);
    // 让画布把新值立刻画出来（避免有些情况下要等下一次重绘）
    app.canvas?.draw?.(true, true);
}

async function pickFolder(node, widget, spec, button) {
    if (button.__bsaiBusy) return;
    button.__bsaiBusy = true;
    const before = String(widget?.value ?? "");
    try {
        const resp = await api.fetchApi(API_ROOT, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                initial: before,
                kind: spec.kind,
                title: spec.title,
            }),
        });
        let data = null;
        try {
            data = await resp.json();
        } catch {
            data = null;
        }
        if (!resp.ok) {
            throw new Error(data?.error || `接口返回 HTTP ${resp.status}`);
        }
        if (!data) throw new Error("接口返回内容为空");
        if (data.cancelled) return; // 用户点了取消, 什么都不做
        if (!data.ok || !data.path) {
            throw new Error(data.error || "未取得目录路径");
        }
        applyPath(node, widget, data.path);
        notify(`已选择 ${spec.label}：${data.path}`, "success");
    } catch (err) {
        notify(`目录选择失败：${err?.message || err}`, "error");
    } finally {
        button.__bsaiBusy = false;
    }
}

function ensurePickerButtons(node) {
    const specs = PICKER_TARGETS[classOf(node)];
    if (!specs) return;
    if (!Array.isArray(node.widgets)) return;

    let changed = false;
    for (const spec of specs) {
        const anchorIdx = node.widgets.findIndex((w) => w?.name === spec.widget);
        if (anchorIdx < 0) continue;
        if (node.widgets.some((w) => w?.name === spec.label)) continue; // 已经加过

        const anchor = node.widgets[anchorIdx];
        let made = null;
        try {
            made = node.addWidget("button", spec.label, null, () => {
                pickFolder(node, anchor, spec, made);
            });
        } catch (err) {
            console.warn("[BSAI folder picker] addWidget 失败:", err);
            continue;
        }
        // addWidget 会追加到末尾, 挪到锚点 widget 的下一行
        const tail = node.widgets.pop();
        const button = tail ?? made;
        button.serialize = false; // 关键: 不进 widgets_values, 不破坏老工作流
        button.options = button.options ?? {};
        node.widgets.splice(anchorIdx + 1, 0, button);
        changed = true;
    }
    if (changed) relayout(node);
}

app.registerExtension({
    name: "BSAI.FolderPicker",
    async nodeCreated(node) {
        ensurePickerButtons(node);
    },
    async loadedGraphNode(node) {
        ensurePickerButtons(node);
    },
});