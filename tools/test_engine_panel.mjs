// 引擎参数面板规则单测（Node 22，无需浏览器）
//
// 用法：node --experimental-default-type=module tools/test_engine_panel.mjs
// 覆盖：widget 名覆盖率、19 个档位 + 经典权重的引擎映射、各引擎参数互斥性。

import fs from "node:fs";
import {
    ALWAYS_VISIBLE,
    DETAIL_GROUP,
    ENGINE_WIDGETS,
    FACE_GROUP,
    KNOWN_WIDGETS,
    engineOf,
    isFaceOn,
    visibleWidgets,
} from "../web/bsai_engine_panel_core.js";

const meta = JSON.parse(fs.readFileSync(new URL("./_panel_widgets.json", import.meta.url)));
const widgets = meta.widgets;

let failures = 0;
function check(condition, message) {
    if (condition) return;
    failures += 1;
    console.error(`FAIL: ${message}`);
}

// 1. 覆盖率：INPUT_TYPES 的每个 widget 都必须被某条规则接管，且规则里不能有幽灵名
for (const name of widgets) {
    check(KNOWN_WIDGETS.has(name), `widget ${name} 没有被面板规则覆盖`);
}
const all = new Set(widgets);
for (const name of KNOWN_WIDGETS) {
    check(all.has(name), `规则里的 ${name} 不在 INPUT_TYPES 中`);
}
const declaredGroups = new Set([...ALWAYS_VISIBLE, ...FACE_GROUP, ...DETAIL_GROUP, ...Object.values(ENGINE_WIDGETS).flat()]);
for (const name of declaredGroups) {
    check(all.has(name), `分组里出现未知 widget ${name}`);
}
check(declaredGroups.size === all.size, `规则覆盖 ${declaredGroups.size} 个，实际 ${all.size} 个`);

// 2. 引擎映射：真实下拉项 + 旧中文标签 + 经典权重
const EXPECT = {
    "Auto Route (content-based)": "auto",
    "FlashVSR-v1.1 (diffusion video SR)": "flashvsr",
    "RelayVSR (one-step Wan VSR)": "relayvsr",
    "ReCaVSR 2.0 (streaming Wan2.2 VSR)": "recavsr",
    "Steppe 2x (Wan2.1 latent generative SR)": "steppe",
    "KandinskySR 2.0 (auto image/video)": "kandinsky",
    "KandinskySR 2.0 (2-step video SR)": "kandinsky",
    "SeedVR2 7B (diffusion video SR)": "seedvr2",
    "SeedVR2 7B INT8 (native ComfyUI)": "seedvr2_int8",
    "NVIDIA RTX Video Super Res": "rtx",
    "NVIDIA RTX VSR - Denoise/Deblur (VFX)": "rtx_vfx",
    "DLSS 5 (NVIDIA neural SR)": "dlss5",
    "VOSR 2.0 (CVPR2026 generative SR)": "vosr2",
    "VOSR 2.0 + DLSS 5 (dual-engine)": "vosr_dlss",
    "VOSR 2.0 + RTX (recommended 2-stage)": "vosr_rtx",
    "Topaz Starlight 2.6 (generative)": "topaz",
    "Topaz Astra (generative)": "topaz",
    "Topaz Wonder 3.5 (generative)": "topaz",
    "realesr-general-x4v3.pth": "classic",
    "RealESRGAN_x4plus_anime_6B.pth": "classic",
    "自动路由 (按内容/输入推荐)": "auto",
    "FlashVSR-v1.1 (扩散视频超分)": "flashvsr",
    "RelayVSR 4倍 (Wan一步超分)": "relayvsr",
    "KandinskySR 2.0 (2步视频超分)": "kandinsky",
    "SeedVR2 7B INT8 (ComfyUI原生)": "seedvr2_int8",
    "DLSS 5 (NVIDIA 神经渲染超分)": "dlss5",
    "VOSR 2.0 + DLSS 5 (双引擎完美档)": "vosr_dlss",
    "VOSR 2.0 + RTX (视频推荐两级放大)": "vosr_rtx",
    "NVIDIA RTX VSR - 去噪/去模糊 (VFX)": "rtx_vfx",
    "Topaz 星光 2.6 (生成式完美档)": "topaz",
};
for (const [label, expected] of Object.entries(EXPECT)) {
    check(engineOf(label) === expected, `engineOf(${label}) = ${engineOf(label)}，期望 ${expected}`);
}
for (const label of [...Object.keys(meta.engines), ...Object.keys(meta.topaz)]) {
    check(engineOf(label) === EXPECT[label], `下拉项映射缺失：${label} -> ${engineOf(label)}`);
}

// 3. 互斥性：任一引擎可见集里不能混进别的引擎的专属参数
const engines = Object.keys(ENGINE_WIDGETS);
for (const engine of engines) {
    const visible = visibleWidgets(engine, { face: false, detail: false });
    for (const other of engines) {
        if (other === engine) continue;
        for (const name of ENGINE_WIDGETS[other]) {
            // dlss_* 在 dlss5 / vosr_dlss 间共享，允许
            const shared = ENGINE_WIDGETS[engine].includes(name);
            check(shared || !visible.has(name), `${engine} 露出了 ${other} 的 ${name}`);
        }
    }
}

// 4. 打印每个档位实际会看到的参数，便于肉眼核对
console.log("\n每个引擎可见参数（face=off, detail=on）：");
for (const engine of engines) {
    const visible = visibleWidgets(engine, { face: false, detail: true });
    const names = widgets.filter((name) => visible.has(name));
    console.log(`  ${engine.padEnd(12)} ${String(names.length).padStart(2)} 项: ${names.join(", ")}`);
}

// 5. 人脸/细节联动
const faceOn = visibleWidgets("classic", { face: true, detail: false });
for (const name of FACE_GROUP) check(faceOn.has(name), `face=on 时缺少 ${name}`);
const detailOff = visibleWidgets("classic", { face: false, detail: false });
check(!detailOff.has("detail_radius"), "detail=0 时 detail_radius 应隐藏");
check(isFaceOn("Small-Face (CodeFormer)") && !isFaceOn("Off") && !isFaceOn("关闭"), "isFaceOn 判定错误");

if (failures) {
    console.error(`\n${failures} 项检查失败`);
    process.exit(1);
}
console.log("\nOK: 引擎面板规则自检通过");
